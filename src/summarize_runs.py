"""Fasst mehrere Trainingslaeufe zusammen (Mittelwert +- Standardabweichung ueber Seeds).

Aufruf:
    python -m src.summarize_runs

Erwartet Laufnamen der Form <variante>_s<seed>, z. B. pretrained_s1, pretrained_s2.
Pro Lauf wird die Epoche genommen, die auch als bestes Modell gespeichert wurde
(hoechster "score" in results/<lauf>_history.csv). Es werden nur VALIDIERUNGS-
Werte verwendet: Die Varianten werden verglichen, ohne den Test-Split anzufassen.
"""
from __future__ import annotations

import re

import pandas as pd

from . import config as C


def main() -> None:
    rows = []
    for f in sorted(C.RESULTS_DIR.glob("*_history.csv")):
        run = f.name.removesuffix("_history.csv")
        m = re.fullmatch(r"(.+)_s(\d+)", run)
        if not m:
            continue
        h = pd.read_csv(f)
        if "score" not in h.columns:     # alte Laeufe ohne score-Spalte ueberspringen
            continue
        best = h.loc[h.score.idxmax()]
        rows.append({"variante": m.group(1), "seed": int(m.group(2)),
                     "epoche": int(best.epoch), "alter_uar": best.val_age_uar,
                     "geschlecht_uar": best.val_gender_uar})
    if not rows:
        print("Keine Laeufe der Form <variante>_s<seed> gefunden.")
        return

    df = pd.DataFrame(rows)
    print("Einzelne Laeufe (Validierung):")
    print(df.sort_values(["variante", "seed"]).to_string(index=False, float_format="%.3f"))

    agg = df.groupby("variante").agg(
        n=("seed", "count"),
        alter_mean=("alter_uar", "mean"), alter_std=("alter_uar", "std"),
        geschl_mean=("geschlecht_uar", "mean"), geschl_std=("geschlecht_uar", "std"))
    print("\nZusammenfassung (Mittelwert +- Std ueber Seeds):")
    for v, r in agg.iterrows():
        print(f"{v:15s} n={int(r.n)} | Alter UAR {r.alter_mean:.3f} +- {r.alter_std:.3f} | "
              f"Geschlecht UAR {r.geschl_mean:.3f} +- {r.geschl_std:.3f}")
    agg.to_csv(C.RESULTS_DIR / "ablation_summary.csv")
    print(f"\nGespeichert: {C.RESULTS_DIR / 'ablation_summary.csv'}")


if __name__ == "__main__":
    main()
