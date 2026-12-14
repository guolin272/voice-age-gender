# Entscheidungslog

Für jede wichtige Entscheidung: **was** gewählt wurde, **welche Alternativen** es gab, **nach welchen Kriterien** entschieden wurde. Grundlage für den Method-Teil des Papers und fürs Fachgespräch.

---

## E1 – Aufgabe: Klassifikation in Altersgruppen statt Regression

| | Klassifikation (gewählt) | Regression (exaktes Alter) |
|---|---|---|
| Labels in Common Voice | passen: nur Jahrzehnte vorhanden | geht nicht: exakte Jahre fehlen |
| Interpretierbarkeit | Softmax = Sicherheit pro Gruppe, gut für die Demo | eine Zahl ± Fehler |
| Anwendung | Jugendschutz braucht Schwellen (<20 ja/nein) | feiner, aber oft unnötig |

**Kriterium:** Die Datenlage entscheidet. Mit Jahrzehnt-Labels ist Regression nicht sinnvoll möglich.

## E2 – Altersklassen: <20 / 20–39 / 40–59 / 60+

Im Exposé geplant: <20 / 20–34 / 35–54 / 55+. **Geändert**, weil Common Voice das Alter nur in Jahrzehnten liefert (teens, twenties, …). Grenzen bei 35 und 55 lassen sich daraus nicht bilden.
Alternative: 6 Jahrzehnt-Klassen. Verworfen, weil benachbarte Jahrzehnte akustisch kaum unterscheidbar sind und die Klassen sehr klein würden.

## E3 – Datensatz: Mozilla Common Voice DE 27.0

| Datensatz | Sprache | Zugang | Bewertung |
|---|---|---|---|
| **Common Voice DE** | Deutsch | frei, CC0 | gewählt |
| aGender (Burkhardt et al. 2010) | Deutsch | 455 € (Forschung) | ideal fürs Thema, aber Kosten + Telefonqualität (8 kHz) |
| VoxCeleb-Enrichment (Hechmi et al. 2021) | v. a. Englisch | frei | Promis, YouTube, Alter geschätzt |
| TIMIT | Englisch | kostenpflichtig | klein, englisch |

**Kriterien:** Sprache passt zur Demo, kostenlos, groß, **Aufnahmebedingungen (Browser/Handy-Mikro) ähneln der Demo** → geringer Domain Shift.
**Nachteil:** Labels sind Selbstangaben und nicht geprüft; sehr ungleich verteilt.

## E4 – Aufteilung nach Sprecher (client_id)

Alternative: zufällige Aufteilung der Clips. Verworfen, weil dieselbe Stimme in Train und Test landen würde. Das Modell würde dann teilweise Personen wiedererkennen statt Alter zu schätzen (Data Leakage), und die Testwerte wären zu optimistisch.
Zusätzlich max. 20 Clips pro Sprecher, damit Vielsprecher das Training nicht dominieren.

## E5 – Eingabe: Log-Mel-Spektrogramm

| Option | Vorteil | Nachteil |
|---|---|---|
| **Log-Mel (gewählt)** | erhält Zeit-Frequenz-Struktur, passt zu CNNs, gehörangepasste Skala | Phase geht verloren |
| MFCC | kompakt, klassischer Standard | DCT dekorreliert und glättet: Feinstruktur geht verloren → **als Baseline genutzt** |
| Rohsignal / wav2vec 2.0 | Stand der Technik (Burkhardt et al. 2023) | großes Modell (95–300 Mio. Parameter), schwer zu erklären, langsamer in der Demo |
| Handgemachte Merkmale (F0, Jitter, Shimmer, eGeMAPS) | interpretierbar | viel Feature-Engineering, eigenes Wissen nötig |

Parameter: 16 kHz (Sprache liegt unter 8 kHz), 25-ms-Fenster, 10-ms-Hop, 64 Mel-Bänder, 4 s Länge, Stille abgeschnitten, mittlerer Ausschnitt.

**Nachträglich überprüft (Dezember 2026):** Alle vier Eingaben wurden auf denselben Clips verglichen (Test-UAR Alter): MFCC 0,35 · eGeMAPS 0,39 · Log-Mel + ResNet18 0,46 · wav2vec 2.0 0,61. Die Einschätzung „zu groß, zu langsam“ für wav2vec war zu vorsichtig: Eingefroren lief die Merkmalsextraktion in rund 25 Minuten auf der RTX 3060 Ti. → **Neue Entscheidung in E12.**

## E6 – Modell: ResNet18 mit ImageNet-Vortraining

| Option | Parameter | Bewertung |
|---|---|---|
| **ResNet18 vortrainiert (gewählt)** | 11 Mio. | bewährt, schnell, läuft in Echtzeit auf dem Laptop; Transfer von ImageNet auf Spektrogramme funktioniert erfahrungsgemäß gut (Palanisamy et al. 2020) |
| Kleines CNN von Grund auf | < 1 Mio. | weniger Overfitting-Risiko, aber meist schwächer |
| ResNet50 | 25 Mio. | mehr Kapazität, langsamer; bei dieser Datenmenge vermutlich kein großer Gewinn |
| wav2vec 2.0 / WavLM feintunen | 95–300 Mio. | wahrscheinlich besser, aber zu groß für die verfügbare Zeit und GPU |
| x-Vector / ECAPA-Embeddings + Klassifikator | – | sehr stark für Sprechermerkmale, aber vortrainiertes Fremdsystem |

**Kriterien:** Erklärbarkeit, Trainingszeit auf RTX 3060 Ti, Echtzeitfähigkeit für die Demo, Vergleichbarkeit mit Literatur (CNN auf Common Voice).
**Anpassung:** erste Faltung auf 1 Kanal umgebaut (vortrainierte Gewichte über die RGB-Kanäle summiert), Klassifikator durch zwei Köpfe ersetzt.
**Überprüfung:** Vergleichslauf ohne Vortraining (`--no-pretrained`): 0,436 statt 0,478 (Val, 3 Seeds), Vortraining bringt also ca. +4 Punkte.
**Seit E12:** ResNet18 ist nicht mehr Hauptmodell, sondern Vergleichsmodell (Weg B).

## E7 – Multi-Task: ein Netz für Alter + Geschlecht

Alternative: zwei getrennte Modelle. Gewählt: gemeinsamer Rumpf, zwei lineare Köpfe.
Gründe: halbe Größe/Rechenzeit, gemeinsame akustische Merkmale, Geschlecht kann das Alter mit erklären (Stimmalterung verläuft bei Männern und Frauen unterschiedlich).
Verlust = CE(Alter) + λ · CE(Geschlecht), λ = 0,5, weil Geschlecht leichter ist und das Training sonst dominieren könnte.
**Überprüfung:** Vergleichslauf `--gender-weight 0`: 0,481 ohne vs. 0,478 mit Geschlechtskopf (Val, 3 Seeds). **Die Annahme hat sich nicht bestätigt:** Geschlecht mitzulernen hilft dem Alter nicht. Der Kopf bleibt, weil ein Modell beides liefern soll.

## E8 – Umgang mit unausgeglichenen Klassen

Gewichtete Cross-Entropy (inverse Klassenhäufigkeit) + Obergrenze pro Altersklasse.
Alternativen: Oversampling (WeightedRandomSampler), Undersampling auf die kleinste Klasse (wirft viele Daten weg), Focal Loss.

## E9 – Training

AdamW (lr 3e-4, Weight Decay 1e-4), Cosine-Lernratenplan, Mixed Precision, Batch 64, max. 20 Epochen, Early Stopping (Geduld 4) auf Validierungs-UAR.
Augmentation: SpecAugment (Park et al. 2019), also Frequenz- und Zeitmasken.
Normalisierung pro Aufnahme, damit Mikrofonpegel und Lautstärke keine Rolle spielen.

## E10 – Metrik: UAR

Accuracy wäre bei ungleichen Klassen irreführend. UAR = Mittelwert der Recalls pro Klasse, Zufall = 1/K. Standard in den Interspeech Paralinguistic Challenges (Schuller et al. 2010), daher vergleichbar mit der Literatur. Zusätzlich: Confusion Matrix und Alters-UAR getrennt nach Geschlecht (Fairness).
**95-%-Konfidenzintervall** per Bootstrap über **Sprecher** (1.000 Ziehungen, `src/metrics.py`): Clips einer Person sind nicht unabhängig, deshalb werden ganze Sprecher gezogen. Für die LogReg sind mehrere Seeds nicht aussagekräftig, weil sie deterministisch ist; das KI zeigt stattdessen, wie stark die UAR mit der Auswahl der Testsprecher schwankt.

## E11 – Demo: Gradio

| Option | Bewertung |
|---|---|
| **Gradio (gewählt)** | Mikrofon-Komponente eingebaut, Softmax-Balken (`gr.Label`), wenige Zeilen Code, `share`-Link mit HTTPS fürs Handy |
| Streamlit | Mikrofon nur über Zusatzpakete |
| Eigenes Web-Frontend (Flask + JS) | volle Kontrolle, aber viel Aufwand ohne Mehrwert für die Fragestellung |

## E12 – Hauptmodell: wav2vec 2.0 (eingefroren) + LogReg

**Ausgangslage:** Im Vergleich (E5) war wav2vec 2.0 beim Alter deutlich besser als das ResNet18. Nach dem Feedback im Praktikum (14.12.2026) wird es Hauptmodell; das ResNet18 bleibt als Vergleich auf Poster und im Paper.

| Option | Alter UAR (Test) | Größe | Bewertung |
|---|---|---|---|
| **wav2vec 2.0 XLS-R eingefroren + LogReg (gewählt)** | **0,61 (0,57–0,64)** | ca. 300 Mio. | beste Genauigkeit, kaum Overfitting (nur die LogReg lernt), fair bei m/w |
| ResNet18 feinjustiert (bisher) | 0,46 (0,42–0,49) | ca. 11 Mio. | klein und schnell, aber überfittet ab Epoche 3 |
| wav2vec 2.0 feinjustieren | – | ca. 300 Mio. | vermutlich etwas besser, aber Stunden Training, viel GPU-Speicher, hohes Overfitting-Risiko bei ~3.000 Sprechern → Ausblick |
| WavLM / HuBERT | – | 95–300 Mio. | ähnliche Idee, nur Englisch vortrainiert; XLS-R kennt Deutsch |

**Warum eingefroren?** Trainiert wird nur eine lineare LogReg auf 1024 Merkmalen. Das ist schnell, deterministisch und überfittet kaum. Der Engpass des ResNet waren die Daten (~3.000 Trainingssprecher), nicht das Modell; wav2vec bringt das Wissen über Stimmen aus dem Vortraining mit.

**Warum Schicht 6?** Auf Validierung getestet (UAR Alter): Schicht 6 → 0,629, 12 → 0,612, 18 → 0,615, 24 → 0,590. Frühe Schichten tragen mehr Klang- und Sprechermerkmale, späte mehr sprachlichen Inhalt.

**Warum Mittelwert über die Zeit?** Ein fester Vektor pro Aufnahme, unabhängig von der Länge. Alternativen (Attention-Pooling, Statistik-Pooling mit Standardabweichung) wären ein möglicher nächster Schritt.

**Preis:** größeres, langsameres Modell (auf Laptop-CPU einige Sekunden pro Vorhersage), weniger erklärbar als ein sichtbares Spektrogramm. XLS-R hat beim Vortraining auch Common-Voice-Audio gehört (ohne Labels) → als Limitation nennen.

**Überprüfung:** gleicher Sprecher-Split, gleiche Clips, gleiche Metrik, KI per Bootstrap; Demo-Vergleich mit normaler, tiefer und hoher Stimme (`app.py --model resnet` vs. Standard).

---

## Offen / erledigt
- [x] Teens-Sprecher: reichen für eine eigene Klasse (76 Sprecher in Test); wav2vec erkennt <20 mit 0,69
- [x] Clip-Länge 4 s: beibehalten
- [ ] Wahrscheinlichkeiten kalibrieren (Temperature Scaling)
- [ ] Robustheit gegen Rauschen und Tonhöhe systematisch messen
