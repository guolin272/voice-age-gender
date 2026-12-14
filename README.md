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
- **Baselines zum Vergleich:** MFCC-Statistiken, eGeMAPS (openSMILE) und eingefrorenes wav2vec 2.0 (XLS-R), jeweils + Logistische Regression
- **Metrik:** UAR (Unweighted Average Recall), da die Klassen unausgeglichen sind

Warum diese Entscheidungen getroffen wurden und welche Alternativen es gab: [`docs/decisions.md`](docs/decisions.md)

## Ergebnisse

Testset: 6.063 Clips von 639 Sprecher*innen, die nie im Training vorkamen. Alle Ansätze nutzen dieselben Clips und denselben Sprecher-Split.

| Ansatz | Alter UAR | Geschlecht UAR | Alter UAR (m) | Alter UAR (w) |
|---|---|---|---|---|
| Zufall | 0,25 | 0,50 | 0,25 | 0,25 |
| MFCC + LogReg (Baseline) | 0,35 | 0,92 | 0,36 | 0,31 |
| eGeMAPS + LogReg | 0,39 | 0,93 | 0,39 | 0,42 |
| **ResNet18 auf Log-Mel (Demo-Modell)** | **0,46** | **0,93** | 0,46 | 0,44 |
| wav2vec 2.0 XLS-R (eingefroren) + LogReg | **0,61** | 0,93 | 0,61 | 0,61 |

**Ablation** (Validierung, Mittel ± Std über 3 Seeds):

| Variante | Alter UAR | Geschlecht UAR |
|---|---|---|
| ResNet18 vortrainiert, Multi-Task | 0,478 ± 0,015 | 0,955 ± 0,006 |
| ResNet18 ohne Vortraining | 0,436 ± 0,005 | 0,956 ± 0,004 |
| ResNet18 vortrainiert, nur Alter | 0,481 ± 0,018 | – |

**Erkenntnisse**

- Geschlecht ist mit allen Ansätzen ähnlich gut lösbar (ca. 0,93), schon einfache Merkmale reichen.
- Beim Alter ist Vortraining der wichtigste Hebel: ImageNet bringt ca. +4 Punkte, ein auf Sprache vortrainiertes Modell (wav2vec 2.0) ca. +15 Punkte gegenüber dem ResNet18.
- Geschlecht mitzulernen hilft dem Alter nicht (0,478 vs. 0,481).
- Das ResNet18 überfittet ab ca. Epoche 3: Der Train-Loss fällt weiter, die Val-UAR stagniert bei ca. 0,47.
- Fehler beim Alter liegen meist in der Nachbargruppe; 60+ wird oft als 40–59 erkannt.
- Für die Demo bleibt das ResNet18, weil es klein (ca. 11 Mio. Parameter) und echtzeitfähig ist; XLS-R hat ca. 300 Mio.

Vollständige Tabelle: [`results/comparison.md`](results/comparison.md)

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

# nur für die alternativen Baselines (eGeMAPS, wav2vec 2.0)
pip install opensmile transformers
```

Nur für die Demo auf einem Laptop ohne GPU reicht die CPU-Version von PyTorch:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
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

Alternative Merkmale (gleiche Clips, gleicher Split, gleiche LogReg):

```bash
python -m src.alt_baselines --method egemaps     # 88 eGeMAPS-Merkmale (openSMILE), CPU
python -m src.alt_baselines --method wav2vec     # wav2vec 2.0 XLS-R, eingefroren, GPU empfohlen
python -m src.compare_results                    # Vergleichstabelle -> results/comparison.md
```

Bei wav2vec werden vier Schichten (6, 12, 18, 24) gespeichert; die beste wird auf dem Validierungsset gewählt. Mit `--limit 300` läuft ein kurzer Test.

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
src/alt_baselines.py   Alternative Merkmale: eGeMAPS und wav2vec 2.0 + LogReg
src/compare_results.py Vergleichstabelle aller Ansaetze
docs/                Entscheidungslog, Paper-Entwurf, Poster-Inhalt, Fachgespraech-Vorbereitung
results/             Statistiken, Lernkurven, Metriken
```

## Grenzen

- Alter und Geschlecht sind **Selbstangaben** und nur grob erfasst (Jahrzehnte, binäres Geschlecht).
- Unausgeglichene Daten: ca. 85 % der Clips stammen von Männern, und in Validierung und Test gibt es nur 45 Sprecher*innen über 60.
- Das ResNet18 überfittet früh und ist **überkonfident**: Es nennt teils hohe Wahrscheinlichkeiten, obwohl es falsch liegt.
- Das Modell hört stark auf die Tonhöhe und lässt sich durch eine verstellte Stimme täuschen.
- Die Ergebnisse gelten für vorgelesenes Deutsch. Dialekte, Krankheit, Mikrofon, Raum und Hintergrundgeräusche beeinflussen die Vorhersage.
- wav2vec 2.0 XLS-R wurde u. a. auf Common-Voice-Audio vortrainiert (ohne Alters- oder Geschlechtslabels); ein kleiner Vorteil durch bekannte Daten ist nicht ausgeschlossen. Der Vergleich beruht auf einem Lauf.
- **Nicht** für Entscheidungen über Personen gedacht: Das ist ein Forschungsprototyp.

## Nächste Schritte

- wav2vec 2.0 als Hauptmodell prüfen (eventuell auch in der Demo)
- Robustheit gegen Rauschen und Tonhöhenverschiebung messen
- Bessere Stille-Erkennung (VAD) für Aufnahmen mit Hintergrundgeräuschen

## Lizenz

Code: MIT (siehe [LICENSE](LICENSE)). Daten: Mozilla Common Voice, CC0.
