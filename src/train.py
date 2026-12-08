"""Schritt 3: Training des Multi-Task-ResNet18.

Aufruf:
    python -m src.train                          # Standard: vortrainiertes ResNet18
    python -m src.train --no-pretrained --run-name scratch   # Vergleich ohne Transfer Learning
    python -m src.train --gender-weight 0 --run-name age_only  # Vergleich: nur Alter

Ergebnis:
    checkpoints/<run>.pt                 bestes Modell (nach Validierungs-UAR)
    results/<run>_history.csv / .png     Lernkurven
"""
from __future__ import annotations

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config as C
from .dataset import SpectrogramDataset
from .metrics import summarize
from .model import AgeGenderNet


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse Klassenhaeufigkeit: seltene Klassen (z. B. <20) zaehlen im Verlust mehr.

    Ohne das wuerde das Modell die seltenen Klassen einfach ignorieren,
    weil es damit den Gesamtfehler am billigsten senkt.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ages, genders, pa, pg = [], [], [], []
    for x, a, g in loader:
        la, lg = model(x.to(device, non_blocking=True))
        pa.append(la.argmax(1).cpu()); pg.append(lg.argmax(1).cpu())
        ages.append(a); genders.append(g)
    ages, genders = torch.cat(ages).numpy(), torch.cat(genders).numpy()
    pa, pg = torch.cat(pa).numpy(), torch.cat(pg).numpy()
    return summarize(ages, pa), summarize(genders, pg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="resnet18_pretrained")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    ap.add_argument("--gender-weight", type=float, default=C.GENDER_LOSS_WEIGHT)
    ap.add_argument("--workers", type=int, default=C.NUM_WORKERS)
    ap.add_argument("--seed", type=int, default=C.SEED,
                    help="Zufallsstartwert; mehrere Seeds -> Mittelwert +- Streuung")
    args = ap.parse_args()

    # Seed fixiert Gewichts-Initialisierung (Koepfe, bzw. alles bei --no-pretrained),
    # Batch-Reihenfolge und Dropout -> Lauf ist reproduzierbar.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"Geraet: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))

    train_ds = SpectrogramDataset("train", augment=True)
    val_ds = SpectrogramDataset("val")
    print(f"Train: {len(train_ds):,}  Val: {len(val_ds):,}")
    kw = dict(batch_size=args.batch_size, num_workers=args.workers,
              pin_memory=use_amp, persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = AgeGenderNet(pretrained=not args.no_pretrained).to(device)
    age_loss = nn.CrossEntropyLoss(weight=class_weights(train_ds.age, 4).to(device))
    gender_loss = nn.CrossEntropyLoss(weight=class_weights(train_ds.gender, 2).to(device))

    # AdamW: Adam + entkoppelter Weight Decay (Regularisierung).
    # Cosine-Schedule: Lernrate sinkt sanft gegen 0 -> stabile Endphase.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # Mixed Precision: rechnet wo moeglich in float16 -> auf RTX-Karten ca. 2x schneller.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    C.CHECKPOINT_DIR.mkdir(exist_ok=True); C.RESULTS_DIR.mkdir(exist_ok=True)
    ckpt_path = C.CHECKPOINT_DIR / f"{args.run_name}.pt"
    history, best, bad_epochs = [], -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, a, g in train_dl:
            x, a, g = x.to(device, non_blocking=True), a.to(device), g.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                la, lg = model(x)
                loss = age_loss(la, a) + args.gender_weight * gender_loss(lg, g)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x); n += len(x)
        sched.step()

        va, vg = evaluate(model, val_dl, device)
        # Auswahlkriterium: Alter ist die schwierige Hauptaufgabe -> staerker gewichtet.
        # Wird das Geschlecht nicht trainiert (gender_weight = 0), ist sein UAR nur
        # Zufall und darf die Modellauswahl nicht beeinflussen.
        if args.gender_weight > 0:
            score = 0.75 * va["uar"] + 0.25 * vg["uar"]
        else:
            score = va["uar"]
        history.append({"epoch": epoch, "train_loss": total / n, "val_age_uar": va["uar"],
                        "val_age_acc": va["accuracy"], "val_gender_uar": vg["uar"],
                        "val_gender_acc": vg["accuracy"], "score": score,
                        "lr": sched.get_last_lr()[0]})
        print(f"Epoche {epoch:2d} | Loss {total / n:.4f} | Alter UAR {va['uar']:.3f} | "
              f"Geschlecht UAR {vg['uar']:.3f} | {time.time() - t0:.0f}s")

        if score > best:
            best, bad_epochs = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_age": va,
                        "val_gender": vg, "args": vars(args),
                        "age_classes": C.AGE_CLASSES, "gender_classes": C.GENDER_CLASSES},
                       ckpt_path)
            print("  -> neues bestes Modell gespeichert")
        else:
            bad_epochs += 1
            if bad_epochs >= C.EARLY_STOPPING_PATIENCE:
                print(f"Early Stopping: {bad_epochs} Epochen ohne Verbesserung.")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(C.RESULTS_DIR / f"{args.run_name}_history.csv", index=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1.plot(hist.epoch, hist.train_loss); ax1.set_title("Trainings-Loss"); ax1.set_xlabel("Epoche")
    ax2.plot(hist.epoch, hist.val_age_uar, label="Alter")
    ax2.plot(hist.epoch, hist.val_gender_uar, label="Geschlecht")
    ax2.axhline(0.25, ls=":", c="gray", label="Zufall Alter")
    ax2.set_title("Validierungs-UAR"); ax2.set_xlabel("Epoche"); ax2.legend()
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / f"{args.run_name}_history.png", dpi=150)
    print(f"Fertig. Bestes Modell: {ckpt_path}")


if __name__ == "__main__":
    main()
