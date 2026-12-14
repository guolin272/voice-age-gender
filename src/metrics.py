"""Gemeinsame Metriken fuer CNN und Baseline.

Accuracy allein ist bei unausgeglichenen Klassen irrefuehrend (ein Modell,
das immer "20-39" sagt, haette schon eine hohe Accuracy). Deshalb ist die
Hauptmetrik der UAR (Unweighted Average Recall = Balanced Accuracy):
Mittelwert der Trefferquote pro Klasse. Zufallsniveau = 1 / Anzahl Klassen.
Das ist auch die Standardmetrik der Interspeech Paralinguistic Challenges.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def summarize(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "n": int(len(y_true)),
    }


def full_report(age_true, age_pred, g_true, g_pred) -> dict:
    """Alter, Geschlecht und Alter getrennt nach Geschlecht (Fairness-Check)."""
    age_true, age_pred = np.asarray(age_true), np.asarray(age_pred)
    g_true = np.asarray(g_true)
    out = {"age": summarize(age_true, age_pred), "gender": summarize(g_true, g_pred)}
    for g, name in [(0, "age_male"), (1, "age_female")]:
        m = g_true == g
        if m.any():
            out[name] = summarize(age_true[m], age_pred[m])
    return out


def bootstrap_uar(y_true, y_pred, groups, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95-%-Konfidenzintervall der UAR per Bootstrap ueber SPRECHER.

    Clips derselben Person sind nicht unabhaengig, deshalb werden ganze
    Sprecher gezogen (mit Zuruecklegen), nicht einzelne Clips.
    """
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    spk, inv = np.unique(groups, return_inverse=True)
    idx_by_spk = [np.flatnonzero(inv == i) for i in range(len(spk))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(spk), len(spk))
        idx = np.concatenate([idx_by_spk[i] for i in pick])
        vals.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
