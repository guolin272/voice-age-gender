"""Baseline: MFCC-Statistiken + Logistische Regression.

Aufruf:
    python -m src.baseline

Zweck: Zeigen, ob sich das CNN ueberhaupt lohnt. Das ist der "klassische"
Ansatz aus der Sprachverarbeitung:
    Log-Mel -> DCT -> 40 MFCCs pro Frame -> Mittelwert + Std ueber die Zeit
    = 80 Zahlen pro Clip -> lineares Modell

Die MFCCs werden direkt aus denselben vorberechneten Log-Mel-Spektrogrammen
gerechnet (MFCC = DCT des Log-Mel-Spektrums). So bekommen CNN und Baseline
exakt dieselben Daten und der Vergleich ist fair.
"""
from __future__ import annotations

import json

import numpy as np
import torchaudio.functional as AF
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .metrics import full_report

N_MFCC = 40


def mfcc_stats(split: str, batch: int = 2048):
    data = np.load(C.FEATURE_DIR / f"{split}.npy", mmap_mode="r")
    lab = np.load(C.FEATURE_DIR / f"{split}_labels.npz")
    idx = np.flatnonzero(lab["valid"])
    dct = AF.create_dct(N_MFCC, C.N_MELS, norm="ortho").numpy()   # (N_MELS, N_MFCC)
    feats = []
    for s in range(0, len(idx), batch):
        x = data[idx[s:s + batch]].astype(np.float32)               # (B, F, T)
        mfcc = np.einsum("bft,fk->bkt", x, dct)                     # (B, N_MFCC, T)
        feats.append(np.concatenate([mfcc.mean(2), mfcc.std(2)], axis=1))
    return np.concatenate(feats), lab["age"][idx], lab["gender"][idx]


def main() -> None:
    Xtr, atr, gtr = mfcc_stats("train")
    Xte, ate, gte = mfcc_stats("test")
    print(f"Merkmale: {Xtr.shape[1]} pro Clip | Train {len(Xtr):,} | Test {len(Xte):,}")

    def fit(y):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced"))
        return clf.fit(Xtr, y)

    age_clf, gender_clf = fit(atr), fit(gtr)
    rep = full_report(ate, age_clf.predict(Xte), gte, gender_clf.predict(Xte))
    C.RESULTS_DIR.mkdir(exist_ok=True)
    with open(C.RESULTS_DIR / "baseline_mfcc_logreg_test_metrics.json", "w") as f:
        json.dump(rep, f, indent=2)
    print("=== Baseline MFCC + LogReg (Test) ===")
    for k, v in rep.items():
        print(f"{k:12s} UAR {v['uar']:.3f} | Acc {v['accuracy']:.3f} | Macro-F1 {v['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
