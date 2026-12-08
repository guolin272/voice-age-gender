# 🎙️ Voice Age & Gender Estimation

Schätzt aus einer kurzen Sprachaufnahme die **Altersgruppe** (<20, 20–39, 40–59, 60+) und das **Geschlecht** der sprechenden Person. Man kann direkt ins eigene Handy- oder Laptop-Mikrofon sprechen.

Projekt im Modul *Advances in Intelligent Systems*, Hochschule Düsseldorf (B.Sc. DAISY), präsentiert auf der KI-CON 2027.

![Pipeline](docs/pipeline.png)

## Worum geht es?

Sprachschnittstellen wissen nicht, wer mit ihnen spricht. Eine grobe Altersschätzung aus der Stimme könnte zum Beispiel Jugendschutz in Voice-Chats ermöglichen, ohne dass jemand einen Ausweis hochladen muss, oder Sprachassistenten kindgerechter antworten lassen. Gleichzeitig ist das Alter aus der Stimme schwer zu bestimmen, und Fehler können Menschen ausschließen. Dieses Projekt untersucht, **wie gut ein Standard-CNN das kann und wo die Grenzen liegen**.

## Wie funktioniert es?

```
Audio (Mikrofon/Datei)
  → Mono, 16 kHz, Stille entfernen, auf 4 s bringen
  → Log-Mel-Spektrogramm (64 Mel-Bänder × 401 Frames)
  → Standardisierung pro Aufnahme
  → ResNet18 (ImageNet-vortrainiert, 1-Kanal-Eingang)
  → zwei Ausgänge: Altersklasse (4) und Geschlecht (2)
```

- **Daten:** [Mozilla Common Voice](https://commonvoice.mozilla.org) Scripted Speech 27.0, Deutsch (CC0), Alters- und Geschlechtsangaben der Sprecher*innen selbst angegeben
- **Aufteilung nach Sprecher** (nicht nach Clip), damit keine Stimme in Training und Test vorkommt
- **Multi-Task-Learning:** gemeinsamer CNN-Rumpf, Verlust = CE(Alter) + 0,5 · CE(Geschlecht), Klassen gewichtet
- **Baseline zum Vergleich:** MFCC-Statistiken + Logistische Regression
- **Metrik:** UAR (Unweighted Average Recall), da die Klassen unausgeglichen sind

Warum diese Entscheidungen getroffen wurden und welche Alternativen es gab: [`docs/decisions.md`](docs/decisions.md)

## Ergebnisse

| Modell | Alter UAR | Geschlecht UAR |
|---|---|---|
| Zufall | 0,25 | 0,50 |
| MFCC + LogReg (Baseline) | TODO | TODO |
| ResNet18 ohne Vortraining | TODO | TODO |
| **ResNet18 vortrainiert (Multi-Task)** | **TODO** | **TODO** |

## Installation

Voraussetzungen: Python 3.10+, optional eine NVIDIA-GPU (getestet mit RTX 3060 Ti).

```bash
git clone https://github.com/guolin272/voice-age-gender.git
cd voice-age-gender
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)

# PyTorch mit CUDA (fuer CPU: --index-url weglassen)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Nur die Demo ausprobieren

Wenn ein trainiertes Modell unter `checkpoints/resnet18_pretrained.pt` liegt:

```bash
python app.py            # http://127.0.0.1:7860
python app.py --share    # öffentlicher HTTPS-Link, z. B. per QR-Code fürs Handy
```

Ohne Modell startet die Demo im **Demo-Modus** (untrainiertes Netz). Damit lassen sich Oberfläche und Mikrofon testen.

> Browser geben das Mikrofon nur über HTTPS oder `localhost` frei. Fürs Handy deshalb `--share` nutzen (braucht Internet) oder ein eigenes Zertifikat: `python app.py --ssl cert.pem key.pem`.

## Selbst trainieren

1. Datensatz *Common Voice Scripted Speech 27.0 – German* bei der [Mozilla Data Collective](https://datacollective.mozillafoundation.org) herunterladen und entpacken (ca. 35 GB).
2. Pipeline ausführen:

```bash
python -m src.prepare_data --cv-dir "PFAD/ZU/cv-corpus-27.0-.../de"   # filtern + Sprecher-Split
python -m src.precompute --workers 8                                  # Spektrogramme vorberechnen
python -m src.train                                                   # Training (GPU)
python -m src.evaluate                                                # Test-Metriken + Confusion Matrix
python -m src.baseline                                                # Vergleich: MFCC + LogReg
```

Vergleichsläufe (Ablationen) mit je 3 Seeds, Auswertung nur auf Validierung:

```powershell
.\run_ablations.ps1          # pretrained / scratch / age_only, jeweils Seeds 1-3
python -m src.summarize_runs  # Mittelwert ± Standardabweichung
```

Alle Parameter stehen zentral in [`src/config.py`](src/config.py).

## Projektstruktur

```
app.py               Gradio-Demo
src/config.py        alle Parameter an einer Stelle
src/audio.py         Audio -> Log-Mel (identisch fuer Training und Demo)
src/prepare_data.py  Metadaten filtern, Labels bilden, Sprecher-Split
src/precompute.py    Spektrogramme vorberechnen
src/dataset.py       PyTorch-Dataset inkl. SpecAugment
src/model.py         ResNet18 mit zwei Koepfen
src/train.py         Training (AdamW, Cosine-LR, Mixed Precision, Early Stopping)
src/evaluate.py      Test-Auswertung, Confusion Matrices, Fairness nach Geschlecht
src/baseline.py      MFCC + Logistische Regression
src/summarize_runs.py  Ablationen ueber Seeds zusammenfassen
docs/                Entscheidungslog, Paper-Entwurf, Poster-Inhalt, Fachgespraech-Vorbereitung
results/             Statistiken, Lernkurven, Metriken
```

## Grenzen

- Alter und Geschlecht sind **Selbstangaben** und nur grob erfasst (Jahrzehnte, binäres Geschlecht).
- Die Klasse <20 ist im Datensatz deutlich seltener als die anderen.
- Die Ergebnisse gelten für vorgelesenes Deutsch. Dialekte, Krankheit, Mikrofon und Raum beeinflussen die Vorhersage.
- **Nicht** für Entscheidungen über Personen gedacht: Das ist ein Forschungsprototyp.

## Lizenz

Code: MIT (siehe [LICENSE](LICENSE)). Daten: Mozilla Common Voice, CC0.
