"""Schritt 1: Common-Voice-Metadaten filtern und nach SPRECHERN aufteilen.

Aufruf:
    python -m src.prepare_data --cv-dir "D:/cv-corpus-27.0-.../de"

Ergebnis:
    data/splits/{train,val,test}.csv
    results/data_stats.md, results/data_distribution.png

Wichtigster Punkt: Die Aufteilung passiert nach client_id (= Sprecher), nicht
nach einzelnen Clips. Sonst landet dieselbe Stimme in Training und Test, und
das Modell erkennt die Person wieder statt ihr Alter zu schaetzen
(Data Leakage -> zu optimistische Ergebnisse).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_metadata(cv_dir: Path) -> pd.DataFrame:
    tsv = cv_dir / "validated.tsv"
    df = pd.read_csv(tsv, sep="\t", quoting=3, low_memory=False, dtype=str)
    gender_col = "gender" if "gender" in df.columns else "sex"
    df = df.rename(columns={gender_col: "gender_raw", "age": "age_raw"})
    print(f"validated.tsv: {len(df):,} Clips, {df.client_id.nunique():,} Sprecher")
    print("\nRohwerte Alter:\n", df.age_raw.value_counts(dropna=False).to_string())
    print("\nRohwerte Geschlecht:\n", df.gender_raw.value_counts(dropna=False).to_string())
    return df[["client_id", "path", "age_raw", "gender_raw"]]


def filter_and_label(df: pd.DataFrame, cv_dir: Path) -> pd.DataFrame:
    df = df.copy()
    df["age_label"] = df.age_raw.map(C.AGE_MAP)
    df["gender_label"] = df.gender_raw.map(C.GENDER_MAP)
    df = df.dropna(subset=["age_label", "gender_label"])
    df[["age_label", "gender_label"]] = df[["age_label", "gender_label"]].astype(int)
    print(f"\nMit gueltigem Alter + Geschlecht: {len(df):,} Clips, {df.client_id.nunique():,} Sprecher")

    # Sprecher mit widerspruechlichem Geschlecht verwerfen (sehr selten, aber unsauber).
    n_gender = df.groupby("client_id").gender_label.nunique()
    df = df[df.client_id.isin(n_gender[n_gender == 1].index)]

    df["path"] = df.path.map(lambda p: str(cv_dir / "clips" / p))
    return df


def cap_clips(df: pd.DataFrame) -> pd.DataFrame:
    """Max. N Clips pro Sprecher, dann max. M Clips pro Altersklasse."""
    # Erst zufaellig mischen, dann pro Gruppe die ersten N nehmen = Zufallsstichprobe.
    df = df.sample(frac=1, random_state=C.SEED)
    df = df.groupby("client_id").head(C.MAX_CLIPS_PER_SPEAKER)
    df = df.groupby("age_label").head(C.MAX_CLIPS_PER_AGE_CLASS)
    return df.reset_index(drop=True)


def speaker_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Sprecher stratifiziert (nach Alter x Geschlecht) in train/val/test aufteilen."""
    spk = (df.groupby("client_id")
             .agg(age=("age_label", lambda s: s.mode().iloc[0]),
                  gender=("gender_label", "first"))
             .reset_index())
    spk["strata"] = spk.age.astype(str) + "_" + spk.gender.astype(str)
    # Seltene Kombinationen (z. B. wenige Teens) zusammenfassen, sonst kann
    # train_test_split nicht stratifizieren.
    counts = spk.strata.value_counts()
    rare = counts[counts < 6].index
    spk.loc[spk.strata.isin(rare), "strata"] = "rare"

    test_size = C.TEST_FRACTION
    val_size = C.VAL_FRACTION / (1 - C.TEST_FRACTION)
    strat = spk.strata if spk.strata.value_counts().min() >= 2 else None
    trainval, test = train_test_split(spk, test_size=test_size, stratify=strat, random_state=C.SEED)
    strat = trainval.strata if trainval.strata.value_counts().min() >= 2 else None
    train, val = train_test_split(trainval, test_size=val_size, stratify=strat, random_state=C.SEED)

    splits = {name: df[df.client_id.isin(s.client_id)].reset_index(drop=True)
              for name, s in [("train", train), ("val", val), ("test", test)]}

    # Sicherheitscheck: kein Sprecher in zwei Splits.
    ids = {k: set(v.client_id) for k, v in splits.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) \
        and not (ids["val"] & ids["test"]), "Sprecher-Leakage zwischen Splits!"
    return splits


def report(splits: dict[str, pd.DataFrame]) -> None:
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Datenstatistik\n"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=False)
    for ax, (name, d) in zip(axes, splits.items()):
        tab = pd.crosstab(d.age_label.map(dict(enumerate(C.AGE_CLASSES))),
                          d.gender_label.map(dict(enumerate(C.GENDER_CLASSES))))
        tab = tab.reindex(C.AGE_CLASSES, fill_value=0)
        spk = d.groupby("age_label").client_id.nunique().reindex(range(4), fill_value=0)
        tab["Sprecher"] = spk.values
        lines += [f"## {name}: {len(d):,} Clips, {d.client_id.nunique():,} Sprecher\n",
                  "```", tab.to_string(), "```", ""]
        tab[C.GENDER_CLASSES].plot.bar(ax=ax, stacked=True, rot=0, title=name)
        ax.set_xlabel("Altersklasse"); ax.set_ylabel("Clips")
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "data_distribution.png", dpi=150)
    text = "\n".join(lines)
    (C.RESULTS_DIR / "data_stats.md").write_text(text, encoding="utf-8")
    print("\n" + text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", required=True, type=Path,
                    help="Ordner mit validated.tsv und clips/ (z. B. .../cv-corpus-27.0-xxx/de)")
    args = ap.parse_args()

    df = load_metadata(args.cv_dir)
    df = filter_and_label(df, args.cv_dir)
    df = cap_clips(df)
    splits = speaker_split(df)

    C.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(C.SPLIT_DIR / f"{name}.csv", index=False)
    report(splits)
    print(f"\nSplits gespeichert in {C.SPLIT_DIR}")


if __name__ == "__main__":
    main()
