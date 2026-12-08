"""Schritt 4: Bestes Modell auf dem TEST-Split auswerten.

Aufruf:
    python -m src.evaluate --run-name resnet18_pretrained

Der Test-Split wird erst ganz am Ende angefasst. Alle Entscheidungen
(Hyperparameter, Modellwahl) passieren auf dem Validierungs-Split,
sonst ist die Testzahl nicht mehr ehrlich.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from . import config as C
from .dataset import SpectrogramDataset
from .metrics import full_report
from .model import load_model


def plot_cm(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", values_format=".2f",
                                                           colorbar=False)
    ax.set_title(title); ax.set_xlabel("Vorhersage"); ax.set_ylabel("Wahr")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="resnet18_pretrained")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(C.CHECKPOINT_DIR / f"{args.run_name}.pt", device)
    ds = SpectrogramDataset(args.split)
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)

    pa, pg = [], []
    with torch.no_grad():
        for x, _, _ in dl:
            la, lg = model(x.to(device))
            pa.append(la.argmax(1).cpu()); pg.append(lg.argmax(1).cpu())
    pa, pg = torch.cat(pa).numpy(), torch.cat(pg).numpy()

    rep = full_report(ds.age, pa, ds.gender, pg)
    out = C.RESULTS_DIR / f"{args.run_name}_{args.split}"
    with open(f"{out}_metrics.json", "w") as f:
        json.dump(rep, f, indent=2)
    plot_cm(ds.age, pa, C.AGE_CLASSES, "Altersklasse", f"{out}_cm_age.png")
    plot_cm(ds.gender, pg, C.GENDER_CLASSES, "Geschlecht", f"{out}_cm_gender.png")

    print(f"=== {args.run_name} auf {args.split} ({len(ds):,} Clips) ===")
    for k, v in rep.items():
        print(f"{k:12s} UAR {v['uar']:.3f} | Acc {v['accuracy']:.3f} | Macro-F1 {v['macro_f1']:.3f} | n={v['n']}")
    print(f"Gespeichert: {out}_metrics.json, *_cm_age.png, *_cm_gender.png")


if __name__ == "__main__":
    main()
