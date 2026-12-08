"""Zentrale Konfiguration.

Alle Parameter, die sowohl beim Training als auch in der Demo gleich sein
MUESSEN (Abtastrate, Laenge, Mel-Parameter), stehen hier an genau einer Stelle.
Sonst sieht das Modell in der Demo andere Eingaben als im Training.
"""
from pathlib import Path

# ---------------------------------------------------------------- Pfade
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"        # train.csv / val.csv / test.csv
FEATURE_DIR = DATA_DIR / "features"    # vorberechnete Log-Mel-Spektrogramme (.npy)
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------- Audio
SAMPLE_RATE = 16_000      # Sprache: relevante Information liegt unter 8 kHz (Nyquist)
CLIP_SECONDS = 4.0        # feste Eingabelaenge fuer das CNN
NUM_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
TRIM_TOP_DB = 30          # Stille am Anfang/Ende abschneiden (dB unter Maximum)

# ---------------------------------------------------------------- Mel-Spektrogramm
N_FFT = 400               # 25 ms Fenster bei 16 kHz (Standard in der Sprachverarbeitung)
HOP_LENGTH = 160          # 10 ms Schrittweite -> 401 Zeitframes fuer 4 s
N_MELS = 64               # 64 Mel-Baender (wie z. B. VGGish / Hershey et al. 2017)
F_MIN = 20
F_MAX = 8_000
NUM_FRAMES = NUM_SAMPLES // HOP_LENGTH + 1   # = 401

# ---------------------------------------------------------------- Labels
# Common Voice gibt das Alter nur in Jahrzehnten an. Daraus bilden wir 4 Klassen.
AGE_MAP = {
    "teens": 0,
    "twenties": 1, "thirties": 1,
    "fourties": 2, "forties": 2, "fifties": 2,
    "sixties": 3, "seventies": 3, "eighties": 3, "nineties": 3,
}
AGE_CLASSES = ["<20", "20-39", "40-59", "60+"]

# Neuere CV-Versionen: "male_masculine" / "female_feminine", aeltere: "male" / "female".
# Alle anderen Angaben (z. B. "do_not_wish_to_say") werden verworfen -> Limitation im Paper.
GENDER_MAP = {
    "male": 0, "male_masculine": 0,
    "female": 1, "female_feminine": 1,
}
GENDER_CLASSES = ["maennlich", "weiblich"]

# ---------------------------------------------------------------- Datenauswahl
MAX_CLIPS_PER_SPEAKER = 20    # verhindert, dass Vielsprecher das Training dominieren
MAX_CLIPS_PER_AGE_CLASS = 15_000  # Obergrenze pro Altersklasse (Rechenzeit + Balance)
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42

# ---------------------------------------------------------------- Training
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GENDER_LOSS_WEIGHT = 0.5      # Gesamtverlust = CE_alter + lambda * CE_geschlecht
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 2               # unter Windows ggf. auf 0 setzen, falls Probleme
