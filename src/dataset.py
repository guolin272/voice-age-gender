"""PyTorch-Dataset ueber die vorberechneten Spektrogramme."""
from __future__ import annotations

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

from . import config as C
from .audio import normalize


class SpectrogramDataset(Dataset):
    """Liefert (Spektrogramm [1, F, T], Alters-Label, Geschlechts-Label).

    augment=True aktiviert SpecAugment (Park et al., 2019): zufaellige
    Frequenz- und Zeitbereiche werden auf 0 gesetzt. Das Modell kann sich
    dadurch nicht auf einzelne Baender/Momente verlassen -> weniger Overfitting.
    Nur im Training, nie bei Validierung/Test.
    """

    def __init__(self, split: str, augment: bool = False):
        self.path = C.FEATURE_DIR / f"{split}.npy"
        labels = np.load(C.FEATURE_DIR / f"{split}_labels.npz")
        self.idx = np.flatnonzero(labels["valid"])          # kaputte Clips auslassen
        self.age = labels["age"][self.idx]
        self.gender = labels["gender"][self.idx]
        self.augment = augment
        self._data = None   # wird erst im Worker-Prozess geoeffnet (Windows-sicher)
        if augment:
            self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=8)
            self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=40)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        if self._data is None:
            self._data = np.load(self.path, mmap_mode="r")   # Memory-Mapping
        spec = torch.from_numpy(self._data[self.idx[i]].astype(np.float32))
        spec = normalize(spec).unsqueeze(0)                   # (1, F, T)
        if self.augment:
            spec = self.time_mask(self.freq_mask(spec))
        return spec, int(self.age[i]), int(self.gender[i])
