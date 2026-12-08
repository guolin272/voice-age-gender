"""Schritt 2: Log-Mel-Spektrogramme einmal vorberechnen und speichern.

Aufruf:
    python -m src.precompute                # alle Splits
    python -m src.precompute --workers 8    # mehr CPU-Kerne

Warum vorberechnen? MP3 dekodieren + Resampling + Mel kostet pro Clip ein
paar Millisekunden CPU. Bei 20 Epochen wuerde das 20-mal passieren und die
GPU wartet auf die CPU. Einmal vorberechnet, liest das Training nur noch
fertige Arrays von der Platte.

Speicherformat: ein grosses .npy pro Split, Form (N, N_MELS, NUM_FRAMES),
float16 (halbiert den Speicher, Genauigkeit reicht fuer dB-Werte locker).
Wird im Training per Memory-Mapping gelesen -> passt nicht komplett in den RAM?
Egal, es wird nur geladen, was gebraucht wird.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config as C
from .audio import file_to_logmel


def _init_worker():
    # Jeder Prozess nur 1 Thread, sonst kaempfen N Prozesse x M Threads um die CPU.
    import torch
    torch.set_num_threads(1)


def _work(path: str):
    try:
        return file_to_logmel(path).astype(np.float16), True
    except Exception as e:  # kaputte/leere Datei -> ueberspringen
        print(f"[WARN] {path}: {e}")
        return np.zeros((C.N_MELS, C.NUM_FRAMES), np.float16), False


def process_split(name: str, workers: int) -> None:
    csv = C.SPLIT_DIR / f"{name}.csv"
    df = pd.read_csv(csv)
    C.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        C.FEATURE_DIR / f"{name}.npy", mode="w+", dtype=np.float16,
        shape=(len(df), C.N_MELS, C.NUM_FRAMES))
    valid = np.zeros(len(df), dtype=bool)

    # "spawn" statt "fork": startet saubere Prozesse (Standard unter Windows).
    # Mit "fork" kann der bereits initialisierte Thread-Pool von PyTorch haengen bleiben.
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        it = pool.imap(_work, df.path.tolist(), chunksize=32)
        for i, (spec, ok) in enumerate(tqdm(it, total=len(df), desc=name)):
            out[i] = spec
            valid[i] = ok
    out.flush()
    np.savez(C.FEATURE_DIR / f"{name}_labels.npz",
             age=df.age_label.to_numpy(), gender=df.gender_label.to_numpy(), valid=valid)
    print(f"{name}: {valid.sum():,}/{len(df):,} Clips ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    for name in args.splits:
        process_split(name, args.workers)


if __name__ == "__main__":   # unter Windows fuer multiprocessing zwingend noetig
    main()
