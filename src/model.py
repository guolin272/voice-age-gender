"""ResNet18 mit zwei Ausgaengen (Multi-Task: Alter + Geschlecht).

Aufbau:
    Spektrogramm (1 x 64 x 401)
        -> ResNet18-Rumpf (auf ImageNet vortrainiert)  -> 512-dim Merkmalsvektor
        -> Dropout
        -> Kopf 1: Linear(512 -> 4)  Altersklasse
        -> Kopf 2: Linear(512 -> 2)  Geschlecht

Warum ein gemeinsamer Rumpf? Beide Aufgaben brauchen aehnliche akustische
Merkmale (Grundfrequenz, Formanten, Stimmqualitaet). Ein geteilter Rumpf ist
halb so gross wie zwei getrennte Modelle, und das Geschlecht kann beim Alter
helfen (Stimmen altern bei Maennern und Frauen unterschiedlich).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from . import config as C


class AgeGenderNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # ImageNet-Modelle erwarten 3 Farbkanaele, Spektrogramme haben 1.
        # Statt das Bild 3x zu kopieren, summieren wir die vortrainierten
        # Gewichte der ersten Faltung ueber die 3 Kanaele -> gleiche Wirkung,
        # aber 3x weniger Rechenaufwand in der ersten Schicht.
        old = backbone.conv1
        backbone.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                                   stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            backbone.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))

        n_features = backbone.fc.in_features    # 512
        backbone.fc = nn.Identity()             # Original-Klassifikator (1000 ImageNet-Klassen) weg
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.age_head = nn.Linear(n_features, len(C.AGE_CLASSES))
        self.gender_head = nn.Linear(n_features, len(C.GENDER_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.dropout(self.backbone(x))
        return self.age_head(z), self.gender_head(z)   # Logits (ohne Softmax)


def load_model(path, device="cpu") -> AgeGenderNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AgeGenderNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
