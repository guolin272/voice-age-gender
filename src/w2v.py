"""wav2vec 2.0 als eingefrorener Merkmals-Lieferant (Hauptmodell).

Wird vom Training (src/train_w2v.py) UND von der Demo (app.py) benutzt,
damit beide exakt dieselbe Kette verwenden:

    Rohsignal -> Mono, 16 kHz -> Stille weg, max. 4 s (ohne Auffuellen)
              -> wav2vec 2.0 XLS-R (eingefroren)
              -> Schicht 6, Mittelwert ueber die Zeit -> 1024 Zahlen
              -> StandardScaler + LogReg (Alter / Geschlecht)

Warum Schicht 6? Auf dem Validierungsset war sie die beste der getesteten
Schichten 6/12/18/24 (frueh = mehr Klang und Sprecher-Eigenschaften,
spaet = mehr Wortinhalt). Siehe src/alt_baselines.py.
"""
from __future__ import annotations

import numpy as np
import torch

from . import config as C
from .audio import to_mono_16k, trim_and_fix_length

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
LAYERS_CACHED = [6, 12, 18, 24]   # Schichten, die alt_baselines.py gespeichert hat
LAYER = 6                         # auf Val gewaehlt
MIN_SAMPLES = C.SAMPLE_RATE // 2  # mindestens 0,5 s Signal


def clean_wave(wave: np.ndarray, sr: int) -> np.ndarray:
    """Gleiche Vorverarbeitung wie alt_baselines.prepare_wave, nur fuer ein Signal im Speicher."""
    w = trim_and_fix_length(to_mono_16k(wave, sr))
    w = np.trim_zeros(w, "b")                  # angehaengte Stille wieder weg
    if len(w) < MIN_SAMPLES:
        w = np.pad(w, (0, MIN_SAMPLES - len(w)))
    return w.astype(np.float32)


class W2VFeaturizer:
    """Laedt XLS-R einmal und liefert pro Aufnahme einen 1024er-Vektor."""

    def __init__(self, device: str | None = None, model_name: str = MODEL_NAME, layer: int = LAYER):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fe = Wav2Vec2FeatureExtractor(sampling_rate=C.SAMPLE_RATE, do_normalize=True)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.layer = layer

    @torch.no_grad()
    def __call__(self, wave16k: np.ndarray) -> np.ndarray:
        x = self.fe(wave16k, sampling_rate=C.SAMPLE_RATE, return_tensors="pt").input_values.to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
            hs = self.model(x, output_hidden_states=True).hidden_states
        return hs[self.layer][0].mean(0).float().cpu().numpy()
