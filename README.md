# 🎙️ Voice Age & Gender Estimation

Schätzt aus einer kurzen Sprachaufnahme die **Altersgruppe** (<20, 20–39, 40–59, 60+) und das **Geschlecht** der sprechenden Person. Man kann direkt ins eigene Handy- oder Laptop-Mikrofon sprechen.

Projekt im Modul *Advances in Intelligent Systems*, Hochschule Düsseldorf (B.Sc. DAISY), präsentiert auf der KI-CON 2027.

![Pipeline](docs/pipeline.png)

## Worum geht es?

Sprachschnittstellen wissen nicht, wer mit ihnen spricht. Eine grobe Altersschätzung aus der Stimme könnte zum Beispiel Jugendschutz in Voice-Chats ermöglichen, ohne dass jemand einen Ausweis hochladen muss, oder Sprachassistenten kindgerechter antworten lassen. Gleichzeitig ist das Alter aus der Stimme schwer zu bestimmen, und Fehler können Menschen ausschließen.

Das Projekt vergleicht zwei Wege auf denselben Daten: ein **kompaktes CNN auf Mel-Spektrogrammen** und ein **auf Sprache vortrainiertes Modell (wav2vec 2.0)**. Die Frage ist, wie gut beide das können und wo die Grenzen liegen.

## Wie funktioniert es?

```
Audio (Mikrofon/Datei)
  → Mono, 16 kHz, Stille entfernen, höchstens 4 s
  ├─ A · Hauptmodell: wav2vec 2.0 XLS-R (eingefroren)
  │      → Schicht 6, Mittelwert über die Zeit (1024 Zahlen)
  │      → je eine Logistische Regression für Alter und Geschlecht
  └─ B · Vergleich:   Log-Mel-Spektrogramm (64 × 401), standardisiert
         → ResNet18 (ImageNet-vortrainiert, feinjustiert) mit zwei Köpfen
  → Altersklasse (4) und Geschlecht (2) mit Wahrscheinlichkeiten
```

- **Daten:** [Mozilla Common Voice](https://commonvoice.mozilla.org) Scripted Speech 27.0, Deutsch (CC0), Alters- und Geschlechtsangaben der Sprecher*innen selbst angegeben
- **Aufteilung nach Sprecher** (nicht nach Clip), damit keine Stimme in Training und Test vorkommt
- **A · wav2vec 2.0:** [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), selbstüberwacht vortrainiert auf rund 436.000 Stunden Sprache in 128 Sprachen. Das Modell bleibt eingefroren; trainiert werden nur die zwei LogReg-Klassifikatoren. Die Schicht wurde auf dem Validierungsset gewählt (getestet: 6, 12, 18, 24).
- **B · ResNet18:** gemeinsamer CNN-Rumpf, Verlust = CE(Alter) + 0,5 · CE(Geschlecht), SpecAugment, Early Stopping
- **Weitere Baselines:** MFCC-Statistiken und eGeMAPS (openSMILE), jeweils + Logistische Regression
- **Klassengewichte** gegen das Ungleichgewicht (85 % der Clips von Männern)
- **Metrik:** UAR (Unweighted Average Recall), mit 95-%-Konfidenzintervall per Bootstrap über Sprecher

Warum diese Entscheidungen getroffen wurden und welche Alternativen es gab: [`docs/decisions.md`](docs/decisions.md)

## Ergebnisse

Testset: 6.063 Clips von 639 Sprecher*innen, die nie im Training vorkamen. Alle Ansätze nutzen dieselben Clips und denselben Sprecher-Split. In Klammern: 95-%-Konfidenzintervall (1.000 Bootstrap-Ziehungen über Sprecher).

| Ansatz | Alter UAR | Geschlecht UAR | Alter UAR (m) | Alter UAR (w) |
|---|---|---|---|---|
| Zufall | 0,25 | 0,50 | 0,25 | 0,25 |
| MFCC + LogReg | 0,35 | 0,92 | 0,36 | 0,31 |
| eGeMAPS + LogReg | 0,39 | 0,93 | 0,39 | 0,42 |
| B · ResNet18 auf Log-Mel | 0,46 (0,42–0,49) | 0,93 (0,89–0,96) | 0,46 | 0,44 |
| **A · wav2vec 2.0 + LogReg** | **0,61 (0,57–0,64)** | **0,93 (0,89–0,96)** | **0,61** | **0,61** |

**Konfusionsmatrix Alter, wav2vec 2.0** (Anteil pro wahrer Klasse):

| wahr ↓ / vorhergesagt → | <20 | 20–39 | 40–59 | 60+ |
|---|---|---|---|---|
| <20 | **0,69** | 0,27 | 0,02 | 0,01 |
| 20–39 | 0,19 | **0,61** | 0,19 | 0,02 |
| 40–59 | 0,03 | 0,21 | **0,56** | 0,20 |
| 60+ | 0,03 | 0,03 | 0,38 | **0,57** |

**Ablation ResNet18** (Validierung, Mittel ± Std über 3 Seeds):

| Variante | Alter UAR | Geschlecht UAR |
|---|---|---|
| ResNet18 vortrainiert, Multi-Task | 0,478 ± 0,015 | 0,955 ± 0,006 |
| ResNet18 ohne Vortraining | 0,436 ± 0,005 | 0,956 ± 0,004 |
| ResNet18 vortrainiert, nur Alter | 0,481 ± 0,018 | – |

**Erkenntnisse**

- **Beim Alter ist wav2vec 2.0 klar besser:** 0,61 statt 0,46. Die Konfidenzintervalle überlappen sich nicht.
- **Beim Geschlecht gibt es keinen Unterschied:** Alle Ansätze liegen bei 0,92–0,93, schon einfache Merkmale reichen.
- **Vortraining ist der wichtigste Hebel:** ImageNet bringt dem ResNet ca. +4 Punkte, Vortraining auf Sprache ca. +15.
- **Fairness:** wav2vec schätzt das Alter bei Männern und Frauen gleich gut (0,61 / 0,61), das ResNet bei Frauen etwas schlechter (0,44).
- **Fehler liegen fast nur in der Nachbargruppe.** Am stärksten verbessert sich 60+ (ResNet 0,34 → wav2vec 0,57).
- **Das ResNet18 überfittet ab ca. Epoche 3:** Rund 3.000 Trainingssprecher sind für ein feinjustiertes CNN zu wenig. wav2vec bringt sein Wissen über Stimmen aus dem Vortraining mit.
- **Beide Modelle sind überkonfident:** wav2vec ist sich im Mittel zu 77 % sicher, liegt aber nur bei 60 % der Clips richtig.
- Geschlecht mitzulernen hilft dem ResNet beim Alter nicht (0,478 vs. 0,481).

Vollständige Tabellen: [`results/comparison.md`](results/comparison.md), [`results/wav2vec_test_metrics.json`](results/wav2vec_test_metrics.json)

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

Nur für die Demo auf einem Laptop ohne GPU reicht die CPU-Version von PyTorch:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## Demo

```bash
python app.py                    # Hauptmodell wav2vec 2.0, http://127.0.0.1:7860
python app.py --model resnet     # Vergleichsmodell ResNet18
python app.py --share            # öffentlicher HTTPS-Link, z. B. per QR-Code fürs Handy
```

Benötigt werden `checkpoints/wav2vec_logreg.joblib` (aus `python -m src.train_w2v`) bzw. `checkpoints/resnet18_pretrained.pt`. Beim ersten Start lädt die Demo XLS-R (ca. 1,2 GB) von Hugging Face. Auf einer GPU dauert eine Vorhersage unter einer Sekunde, auf einer Laptop-CPU einige Sekunden.

> Browser geben das Mikrofon nur über HTTPS oder `localhost` frei. Fürs Handy deshalb `--share` nutzen (braucht Internet) oder ein eigenes Zertifikat: `python app.py --ssl cert.pem key.pem`.

## Selbst trainieren

1. Datensatz *Common Voice Scripted Speech 27.0 – German* bei der [Mozilla Data Collective](https://datacollective.mozillafoundation.org) herunterladen und entpacken (ca. 35 GB).
2. Gemeinsame Vorbereitung:

```bash
python -m src.prepare_data --cv-dir "PFAD/ZU/cv-corpus-27.0-.../de"   # filtern + Sprecher-Split
python -m src.precompute --workers 8                                  # Spektrogramme vorberechnen
```

3. **A · wav2vec 2.0** (Hauptmodell):

```bash
python -m src.alt_baselines --method wav2vec     # Merkmale extrahieren (GPU, ca. 30 min), Schicht auf Val wählen
python -m src.train_w2v                          # LogReg trainieren + speichern, Test-Metriken, Konfusionsmatrix, KI
```

4. **B · ResNet18** und Baselines:

```bash
python -m src.train                              # Training (GPU)
python -m src.evaluate                           # Test-Metriken, Konfusionsmatrix, KI
python -m src.baseline                           # MFCC + LogReg
python -m src.alt_baselines --method egemaps     # eGeMAPS + LogReg (CPU)
python -m src.compare_results                    # Vergleichstabelle -> results/comparison.md
```

Mit `--limit 300` laufen die `alt_baselines` als kurzer Test.

Vergleichsläufe (Ablationen) mit je 3 Seeds, Auswertung nur auf Validierung:

```powershell
.\run_ablations.ps1          # pretrained / scratch / age_only, jeweils Seeds 1-3
python -m src.summarize_runs  # Mittelwert ± Standardabweichung
```

Alle Parameter stehen zentral in [`src/config.py`](src/config.py).

## Projektstruktur

```
app.py                 Gradio-Demo (wav2vec 2.0 oder ResNet18)
src/config.py          alle Parameter an einer Stelle
src/audio.py           Audio -> Log-Mel (identisch fuer Training und Demo)
src/w2v.py             wav2vec-2.0-Kette (identisch fuer Training und Demo)
src/prepare_data.py    Metadaten filtern, Labels bilden, Sprecher-Split
src/precompute.py      Spektrogramme vorberechnen
src/alt_baselines.py   Merkmale extrahieren: eGeMAPS und wav2vec 2.0 (+ LogReg, Schichtwahl)
src/train_w2v.py       Hauptmodell: LogReg auf wav2vec-Merkmalen trainieren, speichern, testen
src/dataset.py         PyTorch-Dataset inkl. SpecAugment
src/model.py           ResNet18 mit zwei Koepfen
src/train.py           ResNet-Training (AdamW, Cosine-LR, Mixed Precision, Early Stopping)
src/evaluate.py        ResNet-Test-Auswertung, Confusion Matrices, Fairness, KI
src/baseline.py        MFCC + Logistische Regression
src/metrics.py         UAR, Fairness nach Geschlecht, Bootstrap-KI ueber Sprecher
src/summarize_runs.py  Ablationen ueber Seeds zusammenfassen
src/compare_results.py Vergleichstabelle aller Ansaetze
docs/                  Entscheidungslog, Paper-Entwurf, Poster, Fachgespraech-Vorbereitung
results/               Statistiken, Lernkurven, Metriken, Konfusionsmatrizen
```

## Grenzen

- Alter und Geschlecht sind **Selbstangaben** und nur grob erfasst (Jahrzehnte, binäres Geschlecht).
- Unausgeglichene Daten: ca. 85 % der Clips stammen von Männern, und in Validierung und Test gibt es nur 45 Sprecher*innen über 60.
- Beide Modelle sind **überkonfident**: Die angezeigten Wahrscheinlichkeiten sind höher als die tatsächliche Trefferquote.
- Eine verstellte Stimme kann die Vorhersage verschieben. In der Demo ließ sich wav2vec durch Falsett beim Geschlecht nicht täuschen, schätzte das Alter aber mit 90 % Sicherheit zu hoch (ein Beispiel, kein systematischer Test).
- Die Ergebnisse gelten für vorgelesenes Deutsch. Dialekte, Krankheit, Mikrofon, Raum und Hintergrundgeräusche beeinflussen die Vorhersage.
- XLS-R wurde u. a. auf Common-Voice-Audio vortrainiert (ohne Alters- oder Geschlechtslabels); ein kleiner Vorteil durch bekannte Aufnahmen ist nicht ausgeschlossen.
- XLS-R ist mit ca. 300 Mio. Parametern deutlich größer und langsamer als das ResNet18 (ca. 11 Mio.).
- **Nicht** für Entscheidungen über Personen gedacht: Das ist ein Forschungsprototyp.

## Nächste Schritte

- Wahrscheinlichkeiten kalibrieren (z. B. Temperature Scaling auf Validierung)
- Robustheit gegen Rauschen und Tonhöhenverschiebung systematisch messen
- wav2vec 2.0 feinjustieren statt nur einzufrieren
- Bessere Stille-Erkennung (VAD) für Aufnahmen mit Hintergrundgeräuschen

## Lizenz

Code: MIT (siehe [LICENSE](LICENSE)). Daten: Mozilla Common Voice, CC0. Vortrainiertes Modell: XLS-R (Meta AI), Apache 2.0.
