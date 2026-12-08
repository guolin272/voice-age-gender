"""Audio-Vorverarbeitung: Datei/Mikrofon -> Log-Mel-Spektrogramm.

Diese Funktionen werden von der Vorberechnung (precompute.py) UND von der
Demo (app.py) benutzt. Dadurch ist garantiert, dass das Modell in der Demo
exakt dieselbe Art von Eingabe bekommt wie im Training.

Ablauf:
    Rohsignal -> Mono -> 16 kHz -> Stille abschneiden -> auf 4 s bringen
             -> Mel-Spektrogramm -> Dezibel (log) -> [spaeter] Normalisierung
"""
from __future__ import annotations

import numpy as np
import librosa
import soundfile as sf
import torch
import torchaudio

from . import config as C

# Die Transformationen einmal anlegen und wiederverwenden.
_mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=C.SAMPLE_RATE,
    n_fft=C.N_FFT,
    hop_length=C.HOP_LENGTH,
    n_mels=C.N_MELS,
    f_min=C.F_MIN,
    f_max=C.F_MAX,
    power=2.0,                 # Leistungsspektrum
)
_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Liest eine Audiodatei (MP3/WAV/FLAC) als float32-Array + Abtastrate.

    soundfile (libsndfile >= 1.1) kann MP3 direkt lesen und ist deutlich
    schneller als librosa.load. Falls das scheitert, nehmen wir librosa.
    """
    try:
        wave, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        wave, sr = librosa.load(path, sr=None, mono=False)
    return wave, sr


def to_mono_16k(wave: np.ndarray, sr: int) -> np.ndarray:
    """Stereo -> Mono (Mittelwert der Kanaele) und Resampling auf 16 kHz."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:
        # soundfile liefert (samples, channels), librosa (channels, samples)
        axis = 1 if wave.shape[1] <= 8 else 0
        wave = wave.mean(axis=axis)
    if sr != C.SAMPLE_RATE:
        wave = librosa.resample(wave, orig_sr=sr, target_sr=C.SAMPLE_RATE)
    return wave


def trim_and_fix_length(wave: np.ndarray) -> np.ndarray:
    """Stille entfernen und auf genau NUM_SAMPLES bringen.

    - Zu lang: mittleren Ausschnitt nehmen (Anfang/Ende enthalten oft Klicks
      oder Atmen).
    - Zu kurz: hinten mit Nullen auffuellen.
    """
    if len(wave) > 0:
        trimmed, _ = librosa.effects.trim(wave, top_db=C.TRIM_TOP_DB)
        if len(trimmed) > C.SAMPLE_RATE * 0.3:      # nur, wenn genug Sprache uebrig bleibt
            wave = trimmed
    n = C.NUM_SAMPLES
    if len(wave) >= n:
        start = (len(wave) - n) // 2
        return wave[start:start + n]
    return np.pad(wave, (0, n - len(wave)))


def log_mel(wave: np.ndarray) -> np.ndarray:
    """4-s-Signal -> Log-Mel-Spektrogramm in dB, Form (N_MELS, NUM_FRAMES)."""
    with torch.no_grad():
        spec = _to_db(_mel(torch.from_numpy(wave).float().unsqueeze(0)))
    return spec.squeeze(0).numpy()


def waveform_to_logmel(wave: np.ndarray, sr: int) -> np.ndarray:
    """Komplette Kette fuer ein beliebiges Signal (Datei oder Mikrofon)."""
    return log_mel(trim_and_fix_length(to_mono_16k(wave, sr)))


def file_to_logmel(path: str) -> np.ndarray:
    wave, sr = load_audio(path)
    return waveform_to_logmel(wave, sr)


def normalize(spec: torch.Tensor) -> torch.Tensor:
    """Pro Aufnahme standardisieren (Mittelwert 0, Std 1).

    Warum: Lautstaerke und Mikrofon-Verstaerkung unterscheiden sich stark
    (Laptop vs. Handy vs. Headset). Die Standardisierung entfernt diesen
    globalen Pegel, das Modell soll auf die FORM des Spektrums achten.
    Funktioniert fuer (F, T) und (B, 1, F, T).
    """
    dims = tuple(range(-2, 0))
    mean = spec.mean(dim=dims, keepdim=True)
    std = spec.std(dim=dims, keepdim=True)
    return (spec - mean) / (std + 1e-5)
