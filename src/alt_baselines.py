"""Alternative Merkmale im Vergleich: eGeMAPS und wav2vec 2.0 (jeweils + LogReg).

Aufruf (im Projektordner):
    python -m src.alt_baselines --method egemaps
    python -m src.alt_baselines --method wav2vec
    python -m src.alt_baselines --method egemaps --limit 200    # kurzer Testlauf

Idee: Genau derselbe Aufbau wie src/baseline.py (MFCC + LogReg). Nur WOHER die
Merkmale kommen, ist anders:
  - egemaps: 88 klassische Stimm-Merkmale aus openSMILE (Tonhoehe, Jitter,
             Shimmer, Formanten, Lautheit ...). Von Phonetikern entworfen,
             gut erklaerbar.
  - wav2vec: Ein eingefrorenes, selbstueberwacht vortrainiertes Sprachmodell
             (XLS-R, 128 Sprachen inkl. Deutsch). Wir nehmen den Mittelwert
             seiner versteckten Zustaende ueber die Zeit als Merkmalsvektor.
             Es wird NICHT feinjustiert, nur als Merkmals-Extraktor genutzt.

Fairness: gleicher Sprecher-Split, gleiche Clips (dieselbe 'valid'-Maske wie
bei den Log-Mel-Features), gleiche Klassifikation (StandardScaler + LogReg mit
class_weight=balanced), gleiche Metriken (full_report).

Einziger Unterschied in der Vorverarbeitung: Das Auffuellen mit Nullen auf 4 s
wird wieder entfernt. Das CNN braucht eine feste Laenge, diese Verfahren nicht,
und Stille wuerde Mittelwerte (z. B. Lautheit) verfaelschen.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from . import config as C
from .audio import load_audio, to_mono_16k, trim_and_fix_length
from .metrics import full_report

MIN_SAMPLES = C.SAMPLE_RATE // 2          # mindestens 0,5 s Signal


# --------------------------------------------------------------- Audio
def prepare_wave(path: str) -> np.ndarray:
    """Gleiche Kette wie beim CNN (Mono, 16 kHz, Stille weg, max. 4 s),
    aber ohne die angehaengten Nullen."""
    wave, sr = load_audio(path)
    w = trim_and_fix_length(to_mono_16k(wave, sr))
    w = np.trim_zeros(w, "b")
    if len(w) < MIN_SAMPLES:
        w = np.pad(w, (0, MIN_SAMPLES - len(w)))
    return w.astype(np.float32)


def split_rows(split: str, limit: int | None):
    """Pfade + Labels genau der Clips, die auch Baseline und CNN benutzen."""
    df = pd.read_csv(C.SPLIT_DIR / f"{split}.csv")
    lab = np.load(C.FEATURE_DIR / f"{split}_labels.npz")
    assert len(df) == len(lab["age"]), "Split-CSV passt nicht zu den Features"
    idx = np.flatnonzero(lab["valid"])
    if limit:  # Zufallsstichprobe, damit alle Klassen vorkommen
        idx = np.sort(np.random.default_rng(0).choice(idx, min(limit, len(idx)), replace=False))
    return df.path.to_numpy()[idx], lab["age"][idx], lab["gender"][idx]


# --------------------------------------------------------------- eGeMAPS
_smile = None


def _init_egemaps():
    global _smile
    import opensmile
    torch.set_num_threads(1)
    _smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                             feature_level=opensmile.FeatureLevel.Functionals)


def _egemaps_one(path: str):
    try:
        w = prepare_wave(path)
        f = _smile.process_signal(w, C.SAMPLE_RATE).to_numpy().ravel()
        return f.astype(np.float32), True
    except Exception as e:  # kaputte Datei -> ueberspringen
        print(f"[WARN] {path}: {e}")
        return np.zeros(88, np.float32), False


def extract_egemaps(paths, workers: int) -> np.ndarray:
    import multiprocessing as mp
    out = np.zeros((len(paths), 88), np.float32)
    with mp.get_context("spawn").Pool(workers, initializer=_init_egemaps) as pool:
        it = pool.imap(_egemaps_one, list(paths), chunksize=16)
        for i, (f, ok) in enumerate(tqdm(it, total=len(paths), desc="eGeMAPS")):
            out[i] = f
    return out


# --------------------------------------------------------------- wav2vec 2.0
class _WaveDS(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return prepare_wave(self.paths[i])
        except Exception as e:
            print(f"[WARN] {self.paths[i]}: {e}")
            return np.zeros(MIN_SAMPLES, np.float32)


def _worker_init(_):
    torch.set_num_threads(1)


def extract_wav2vec(paths, model_name: str, workers: int) -> np.ndarray:
    """Liefert (N, 4, H): mittlerer Zustand von 4 Schichten (1/4, 1/2, 3/4, letzte).

    Warum mehrere Schichten? Fruehe/mittlere Schichten enthalten mehr
    Klang-/Sprecherinformation, spaete mehr Wortinhalt. Welche am besten
    passt, entscheiden wir spaeter auf dem Validierungsset.
    """
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = Wav2Vec2FeatureExtractor(sampling_rate=C.SAMPLE_RATE, do_normalize=True)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    n = model.config.num_hidden_layers
    layers = [n // 4, n // 2, 3 * n // 4, n]
    H = model.config.hidden_size
    print(f"Modell {model_name} | Geraet {dev} | Schichten {layers}")

    loader = torch.utils.data.DataLoader(_WaveDS(paths), batch_size=None,
                                         num_workers=workers, worker_init_fn=_worker_init)
    out = np.zeros((len(paths), len(layers), H), np.float16)
    with torch.no_grad():
        for i, w in enumerate(tqdm(loader, total=len(paths), desc="wav2vec")):
            x = fe(w.numpy(), sampling_rate=C.SAMPLE_RATE, return_tensors="pt").input_values.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                hs = model(x, output_hidden_states=True).hidden_states
            out[i] = torch.stack([hs[l][0].mean(0) for l in layers]).float().cpu().numpy()
    return out, layers


# --------------------------------------------------------------- Klassifikation
def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def cached(name: str, fn):
    """Merkmale nur einmal berechnen, danach von der Platte laden."""
    path = C.FEATURE_DIR / f"{name}.npy"
    if path.exists():
        print(f"Lade {path.name}")
        return np.load(path)
    t = time.time()
    X = fn()
    np.save(path, X)
    print(f"{path.name}: {X.shape} in {(time.time() - t) / 60:.1f} min")
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["egemaps", "wav2vec"], required=True)
    ap.add_argument("--model", default="facebook/wav2vec2-xls-r-300m",
                    help="z. B. facebook/wav2vec2-base (kleiner, nur Englisch)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="nur N Clips pro Split (Test)")
    args = ap.parse_args()
    sfx = f"_n{args.limit}" if args.limit else ""
    info = {"method": args.method}

    if args.method == "egemaps":
        ptr, atr, gtr = split_rows("train", args.limit)
        pte, ate, gte = split_rows("test", args.limit)
        Xtr = cached(f"egemaps_train{sfx}", lambda: extract_egemaps(ptr, args.workers))
        Xte = cached(f"egemaps_test{sfx}", lambda: extract_egemaps(pte, args.workers))
        Xtr, Xte = np.nan_to_num(Xtr), np.nan_to_num(Xte)
        out_name = "egemaps_logreg"
    else:
        tag = args.model.split("/")[-1]
        info["model"] = args.model
        data, layers = {}, None
        for split in ["train", "val", "test"]:
            p, a, g = split_rows(split, args.limit)
            def run(p=p):
                nonlocal layers
                X, layers = extract_wav2vec(p, args.model, args.workers)
                return X
            data[split] = (cached(f"w2v_{tag}_{split}{sfx}", run).astype(np.float32), a, g)
        # Schicht auf dem Validierungsset waehlen (Alters-UAR), Testset bleibt unberuehrt.
        Xtr_all, atr, gtr = data["train"]
        Xva_all, ava, _ = data["val"]
        scores = []
        for k in range(Xtr_all.shape[1]):
            clf = logreg().fit(Xtr_all[:, k], atr)
            scores.append(balanced_accuracy_score(ava, clf.predict(Xva_all[:, k])))
            print(f"Schicht-Index {k}: Val-UAR Alter {scores[-1]:.3f}")
        best = int(np.argmax(scores))
        info.update(layer_index=best, val_uar_age_per_layer=[round(s, 4) for s in scores])
        print(f"Beste Schicht-Index: {best}")
        Xtr = Xtr_all[:, best]
        Xte, ate, gte = data["test"][0][:, best], data["test"][1], data["test"][2]
        out_name = f"wav2vec_{tag}_logreg"

    print(f"Merkmale: {Xtr.shape[1]} pro Clip | Train {len(Xtr):,} | Test {len(Xte):,}")
    age_clf, gender_clf = logreg().fit(Xtr, atr), logreg().fit(Xtr, gtr)
    rep = full_report(ate, age_clf.predict(Xte), gte, gender_clf.predict(Xte))
    rep["info"] = info
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / f"{out_name}{sfx}_test_metrics.json"
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"=== {out_name} (Test) -> {out.name} ===")
    for k, v in rep.items():
        if k != "info":
            print(f"{k:12s} UAR {v['uar']:.3f} | Acc {v['accuracy']:.3f} | Macro-F1 {v['macro_f1']:.3f}")


if __name__ == "__main__":   # unter Windows fuer multiprocessing zwingend noetig
    main()
