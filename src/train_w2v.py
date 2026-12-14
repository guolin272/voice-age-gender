"""Hauptmodell: wav2vec 2.0 (eingefroren) + LogReg trainieren, speichern, testen.

Aufruf (nach `python -m src.alt_baselines --method wav2vec`, das die Merkmale
in data/features/w2v_*.npy zwischengespeichert hat):

    python -m src.train_w2v

Ergebnis:
    checkpoints/wav2vec_logreg.joblib        die zwei LogReg-Modelle fuer die Demo
    results/wav2vec_test_metrics.json        UAR, Acc, F1, getrennt nach Geschlecht, 95-%-KI
    results/wav2vec_test_cm_age.png          Konfusionsmatrix Alter
    results/wav2vec_test_cm_gender.png       Konfusionsmatrix Geschlecht
    results/wav2vec_test_predictions.csv     Vorhersagen pro Clip

Das Testset wird nur einmal am Ende benutzt; die Schicht wurde auf Val gewaehlt.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .alt_baselines import logreg
from .evaluate import plot_cm
from .metrics import bootstrap_uar, full_report
from .w2v import LAYER, LAYERS_CACHED, MODEL_NAME

TAG = MODEL_NAME.split("/")[-1]


def load_split(split: str):
    """Merkmale der gewaehlten Schicht + Labels + Sprecher-IDs (gleiche Clips wie ueberall)."""
    df = pd.read_csv(C.SPLIT_DIR / f"{split}.csv")
    lab = np.load(C.FEATURE_DIR / f"{split}_labels.npz")
    idx = np.flatnonzero(lab["valid"])
    X = np.load(C.FEATURE_DIR / f"w2v_{TAG}_{split}.npy")[:, LAYERS_CACHED.index(LAYER)].astype(np.float32)
    assert len(X) == len(idx), f"{split}: Merkmale passen nicht zu den Labels, alt_baselines neu laufen lassen"
    return X, lab["age"][idx], lab["gender"][idx], df.client_id.to_numpy()[idx], df.path.to_numpy()[idx]


def main() -> None:
    Xtr, atr, gtr, _, _ = load_split("train")
    Xva, ava, gva, _, _ = load_split("val")
    Xte, ate, gte, spk, paths = load_split("test")
    print(f"Schicht {LAYER} | Train {len(Xtr):,} | Val {len(Xva):,} | Test {len(Xte):,}")

    age_clf = logreg().fit(Xtr, atr)
    gender_clf = logreg().fit(Xtr, gtr)
    C.CHECKPOINT_DIR.mkdir(exist_ok=True)
    joblib.dump({"age": age_clf, "gender": gender_clf, "model_name": MODEL_NAME, "layer": LAYER,
                 "age_classes": C.AGE_CLASSES, "gender_classes": C.GENDER_CLASSES},
                C.CHECKPOINT_DIR / "wav2vec_logreg.joblib")

    val = full_report(ava, age_clf.predict(Xva), gva, gender_clf.predict(Xva))
    pa_prob, pg_prob = age_clf.predict_proba(Xte), gender_clf.predict_proba(Xte)
    pa, pg = pa_prob.argmax(1), pg_prob.argmax(1)
    rep = full_report(ate, pa, gte, pg)
    rep["age"]["uar_ci95"] = bootstrap_uar(ate, pa, spk)
    rep["gender"]["uar_ci95"] = bootstrap_uar(gte, pg, spk)
    # Ueberkonfidenz-Check: mittlere Sicherheit vs. tatsaechliche Trefferquote
    rep["age"]["mean_confidence"] = float(pa_prob.max(1).mean())
    rep["info"] = {"model": MODEL_NAME, "layer": LAYER, "val_uar_age": val["age"]["uar"],
                   "val_uar_gender": val["gender"]["uar"]}

    out = C.RESULTS_DIR / "wav2vec_test"
    with open(f"{out}_metrics.json", "w") as f:
        json.dump(rep, f, indent=2)
    plot_cm(ate, pa, C.AGE_CLASSES, "Altersklasse (wav2vec 2.0)", f"{out}_cm_age.png")
    plot_cm(gte, pg, C.GENDER_CLASSES, "Geschlecht (wav2vec 2.0)", f"{out}_cm_gender.png")
    pd.DataFrame({"client_id": spk, "path": paths, "age_true": ate, "age_pred": pa,
                  "gender_true": gte, "gender_pred": pg,
                  **{f"p_age_{c}": pa_prob[:, i] for i, c in enumerate(C.AGE_CLASSES)}}
                 ).to_csv(f"{out}_predictions.csv", index=False)

    print(f"Val:  Alter {val['age']['uar']:.3f} | Geschlecht {val['gender']['uar']:.3f}")
    print("=== wav2vec 2.0 + LogReg (Test) ===")
    for k, v in rep.items():
        if k == "info":
            continue
        ci = f" | 95-%-KI [{v['uar_ci95'][0]:.3f}, {v['uar_ci95'][1]:.3f}]" if "uar_ci95" in v else ""
        print(f"{k:12s} UAR {v['uar']:.3f} | Acc {v['accuracy']:.3f}{ci}")
    print(f"Mittlere Sicherheit Alter: {rep['age']['mean_confidence']:.2f} vs. Trefferquote {rep['age']['accuracy']:.2f}")
    print(f"Gespeichert: checkpoints/wav2vec_logreg.joblib, {out}_*")


if __name__ == "__main__":
    main()
