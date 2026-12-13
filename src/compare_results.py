"""Vergleichstabelle aller Ansaetze auf dem Testset.

Aufruf:
    python -m src.compare_results

Liest results/*_test_metrics.json und schreibt results/comparison.md.
"""
from __future__ import annotations

import json

from . import config as C

ROWS = [  # (Dateiname ohne _test_metrics.json, Anzeigename)
    ("baseline_mfcc_logreg", "MFCC + LogReg (Baseline)"),
    ("egemaps_logreg", "eGeMAPS + LogReg"),
    ("wav2vec_wav2vec2-xls-r-300m_logreg", "wav2vec 2.0 XLS-R (eingefroren) + LogReg"),
    ("wav2vec_wav2vec2-base_logreg", "wav2vec 2.0 Base (eingefroren) + LogReg"),
    ("resnet18_pretrained", "ResNet18 auf Log-Mel (unser Modell)"),
]


def main() -> None:
    lines = ["| Ansatz | UAR Alter | UAR Geschlecht | UAR Alter (m) | UAR Alter (w) |",
             "|---|---|---|---|---|",
             "| Zufall | 0.250 | 0.500 | 0.250 | 0.250 |"]
    for key, label in ROWS:
        p = C.RESULTS_DIR / f"{key}_test_metrics.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        g = lambda k: f"{r[k]['uar']:.3f}" if k in r else "-"
        lines.append(f"| {label} | {g('age')} | {g('gender')} | {g('age_male')} | {g('age_female')} |")
    text = "# Vergleich auf dem Testset (639 Sprecher, 6.063 Clips)\n\n" + "\n".join(lines) + "\n"
    (C.RESULTS_DIR / "comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
