# Paper-Entwurf (Mini-Paper, max. 4 Seiten)

> Entwurf zum Übertragen ins Proceedings-Template. Stand 14.12.2026: wav2vec 2.0 ist Hauptmodell, ResNet18 Vergleich. Alle Zahlen aus `results/`. Für 4 Seiten ggf. Abschnitt 2 und die Prototyp-Absätze kürzen.
> **Literaturangaben vor der Abgabe selbst prüfen** (Autoren, Jahr, Venue) und im Zitierstil des Templates formatieren.

---

**Titel:** Wie alt klingt eine Stimme? Altersgruppe und Geschlecht aus vier Sekunden Sprache: vortrainiertes Sprachmodell vs. CNN

**Autor:** Guohua Lin, Hochschule Düsseldorf, Fachbereich Medien, B.Sc. Data Science, KI und Intelligente Systeme

**Abstract (≈120 Wörter).** Wir untersuchen, wie gut sich aus etwa vier Sekunden gelesener deutscher Sprache die Altersgruppe (<20, 20–39, 40–59, 60+) und das Geschlecht einer Person schätzen lassen. Auf Common-Voice-Aufnahmen mit sprecherdisjunkter Aufteilung vergleichen wir ein feinjustiertes ResNet18 auf Log-Mel-Spektrogrammen mit einem eingefrorenen, selbstüberwacht vortrainierten wav2vec-2.0-Modell (XLS-R) und einer logistischen Regression sowie MFCC- und eGeMAPS-Baselines. wav2vec 2.0 erreicht beim Alter einen UAR von 0,61 (95-%-KI 0,57–0,64) gegenüber 0,46 (0,42–0,49) für das ResNet18 und ist bei Frauen und Männern gleich genau; beim Geschlecht liegen alle Ansätze bei 0,93. Fehler betreffen fast nur Nachbargruppen, die Wahrscheinlichkeiten sind jedoch überkonfident. Ein interaktiver Prototyp macht Vorhersage und Unsicherheit live erfahrbar.

---

## 1 Introduction & Motivation

Sprachschnittstellen sind inzwischen alltäglich, sie wissen aber in der Regel nicht, wer mit ihnen spricht. Eine grobe Einschätzung des Alters aus der Stimme hätte gesellschaftlichen Nutzen: Plattformen mit Voice-Chat könnten Minderjährige besser schützen, ohne Ausweisdokumente einzusammeln, und Sprachassistenten könnten mit Kindern anders kommunizieren als mit Erwachsenen. Dieselbe Technik birgt aber Risiken: Fehlklassifikationen können Menschen ausschließen, und Merkmale aus der Stimme abzuleiten, ohne dass die Person es merkt, berührt den Datenschutz.

Akustisch ist die Aufgabe schwierig. Die Stimme verändert sich mit dem Alter (Stimmbruch, hormonelle Veränderungen, im höheren Alter z. B. mehr Rauigkeit und Zittern), aber diese Veränderungen verlaufen individuell sehr unterschiedlich und überlagern sich mit Sprechweise, Gesundheitszustand und Aufnahmebedingungen. Hinzu kommt, dass gelabelte Daten knapp sind: Selbst ein großes Korpus liefert nur wenige tausend Sprecher*innen mit Altersangabe.

Diese Arbeit untersucht deshalb die Frage: **Wie gut schätzen ein kompaktes CNN und ein auf Sprache vortrainiertes Modell Altersgruppe und Geschlecht aus etwa vier Sekunden gelesener deutscher Sprache, und wo liegen die Grenzen?** Unsere Beiträge sind (1) eine reproduzierbare Pipeline auf frei verfügbaren Daten mit sprecherdisjunkter Evaluation und Konfidenzintervallen, (2) ein Vergleich von vier Merkmalsdarstellungen auf denselben Clips (MFCC, eGeMAPS, Log-Mel mit ResNet18, wav2vec 2.0), ergänzt um Ablationen und eine Fairness-Analyse nach Geschlecht, sowie (3) ein interaktiver Prototyp, der die Unsicherheit des Modells sichtbar macht.

## 2 State of the Art

**Datensätze.** Für die Alters- und Geschlechtserkennung aus Sprache gibt es nur wenige öffentliche Korpora. aGender [Burkhardt et al. 2010] enthält deutsche Telefonaufnahmen von 945 Sprecher*innen und war Grundlage der Altersaufgabe der Interspeech 2010 Paralinguistic Challenge [Schuller et al. 2010], in der vor allem GMM- und SVM-Systeme auf großen akustischen Merkmalssätzen eingesetzt wurden. Mozilla Common Voice [Ardila et al. 2020] ist ein frei lizenziertes, crowdgesourctes Korpus vorgelesener Sätze, bei dem viele Sprecher*innen freiwillig Alter (in Jahrzehnten) und Geschlecht angeben. Für VoxCeleb wurden Altersangaben nachträglich ergänzt [Hechmi et al. 2021].

**Merkmale und Modelle.** Klassische Ansätze nutzen MFCCs oder kompakte, phonetisch motivierte Merkmalssätze wie eGeMAPS [Eyben et al. 2016] mit GMM/SVM. Später setzten sich Sprecher-Embeddings wie x-Vektoren durch [Snyder et al. 2018], die sich auch für Alters- und Geschlechtsschätzung eignen [Kwaśny & Hemmerling 2020]. In der Audioklassifikation hat sich außerdem die Verarbeitung von Log-Mel-Spektrogrammen mit Bild-CNNs etabliert [Hershey et al. 2017]; auf ImageNet vortrainierte Netze lassen sich auf Spektrogramme übertragen [Palanisamy et al. 2020]. Den aktuellen Stand bilden selbstüberwacht vortrainierte Transformer wie wav2vec 2.0 [Baevski et al. 2020] und seine mehrsprachige Variante XLS-R [Babu et al. 2022]. Ihre Zwischenschichten tragen unterschiedliche Information: frühe eher akustische, spätere eher sprachliche [Pasad et al. 2021]. Burkhardt et al. [2023] feintunen ein solches Modell auf mehreren Korpora und erreichen für das Geschlecht mindestens 91 % Accuracy und für das Alter einen mittleren Fehler von 7–11 Jahren.

**Einordnung.** Wir vergleichen bewusst ein kleines, vollständig nachvollziehbares CNN [He et al. 2016] mit einem großen vortrainierten Sprachmodell, das wir nur eingefroren als Merkmalsextraktor nutzen. Der Schwerpunkt liegt nicht auf einem neuen Modell, sondern auf einer sauberen, sprecherdisjunkten Evaluation mit Konfidenzintervallen und der kritischen Analyse, für welche Gruppen die Modelle versagen.

## 3 Method

**Daten.** Wir verwenden Common Voice Scripted Speech 27.0 (Deutsch). Behalten werden nur validierte Clips mit Alters- und binärer Geschlechtsangabe; andere Geschlechtsangaben sind zu selten für eigene Klassen (siehe Limitations). Die Jahrzehnte werden zu vier Klassen zusammengefasst: <20, 20–39, 40–59 und 60+. Pro Sprecher werden höchstens 20 Clips verwendet und pro Altersklasse höchstens 15.000. Die Aufteilung in Training, Validierung und Test (70/15/15) erfolgt **nach Sprecher-ID**, stratifiziert nach Alter × Geschlecht. Es bleiben 40.806 Clips von 4.259 Sprecher*innen (Train 28.396 / 2.981, Val 6.347 / 639, Test 6.063 / 639). 85 % der Clips stammen von Männern; in Validierung und Test gibt es je nur 45 Sprecher*innen über 60.

**Vorverarbeitung.** Jedes Signal wird zu Mono konvertiert, auf 16 kHz resampelt, von Stille am Anfang und Ende befreit (Schwelle 30 dB) und auf höchstens 4 s gekürzt (mittlerer Ausschnitt). Für das CNN werden kürzere Signale mit Nullen auf 4 s aufgefüllt; für die übrigen Verfahren entfällt das Auffüllen, da es Mittelwerte verfälschen würde. Dieselbe Vorverarbeitung läuft im Prototyp.

**A · wav2vec 2.0 (Hauptmodell).** Wir verwenden XLS-R mit 300 Mio. Parametern [Babu et al. 2022], selbstüberwacht vortrainiert auf rund 436.000 Stunden Sprache in 128 Sprachen. Das Modell bleibt eingefroren. Pro Clip mitteln wir die versteckten Zustände einer Transformer-Schicht über die Zeit und erhalten einen Vektor mit 1024 Werten. Die Schicht wählen wir auf dem Validierungsset aus {6, 12, 18, 24}; Schicht 6 war am besten (Val-UAR Alter 0,629 gegenüber 0,612 / 0,615 / 0,590). Darauf trainieren wir je eine logistische Regression für Alter und Geschlecht (Standardisierung, inverse Klassengewichte).

**B · ResNet18 (Vergleich).** Aus dem 4-s-Signal wird ein Log-Mel-Spektrogramm mit 64 Bändern (20–8000 Hz, 25-ms-Fenster, 10-ms-Hop) berechnet, also 64 × 401 Werte, standardisiert pro Aufnahme. Ein auf ImageNet vortrainiertes ResNet18 [He et al. 2016] erhält eine angepasste erste Faltung (Gewichte über die Farbkanäle summiert) sowie Dropout (p = 0,3) und zwei lineare Köpfe. Verlust: L = CE_Alter + 0,5 · CE_Geschlecht mit inversen Klassengewichten. Training mit AdamW (3·10⁻⁴, Weight Decay 10⁻⁴), Cosine-Annealing, Batchgröße 64, Mixed Precision, SpecAugment [Park et al. 2019] und Early Stopping auf dem Validierungs-UAR (RTX 3060 Ti).

**Baselines und Ablationen.** (a) MFCC: 40 MFCCs, Mittelwert und Standardabweichung über die Zeit (80 Merkmale). (b) eGeMAPS [Eyben et al. 2016]: 88 Funktionale aus openSMILE. Beide mit derselben logistischen Regression wie A. (c) ResNet18 ohne Vortraining und (d) ResNet18 nur für das Alter, jeweils mit drei Seeds auf Validierung.

**Evaluation.** Hauptmetrik ist der Unweighted Average Recall (UAR, Zufall = 0,25 bzw. 0,50), ergänzt durch Accuracy, Macro-F1 und Konfusionsmatrizen. Das 95-%-Konfidenzintervall bestimmen wir per Bootstrap mit 1.000 Ziehungen über **Sprecher**, da Clips einer Person nicht unabhängig sind. Für die Fairness-Analyse berechnen wir den Alters-UAR getrennt nach Geschlecht. Das Testset wird nur einmal am Ende verwendet.

**Prototyp.** Eine Gradio-Webanwendung nimmt Audio vom Mikrofon (Laptop oder Handy über HTTPS) entgegen und zeigt das Mel-Spektrogramm und die Wahrscheinlichkeiten für Alter und Geschlecht an; zwischen A und B lässt sich umschalten.

## 4 Results & Evaluation

Tabelle 1: Test-Ergebnisse (UAR; in Klammern 95-%-KI), 6.063 Clips, 639 Sprecher*innen

| Ansatz | Alter | Geschlecht | Alter (m) | Alter (w) |
|---|---|---|---|---|
| Zufall | 0,25 | 0,50 | 0,25 | 0,25 |
| MFCC + LogReg | 0,35 | 0,92 | 0,36 | 0,31 |
| eGeMAPS + LogReg | 0,39 | 0,93 | 0,39 | 0,42 |
| B · ResNet18 | 0,46 (0,42–0,49) | 0,93 (0,89–0,96) | 0,46 | 0,44 |
| **A · wav2vec 2.0 + LogReg** | **0,61 (0,57–0,64)** | **0,93 (0,89–0,96)** | **0,61** | **0,61** |

Tabelle 2: Ablation ResNet18 (Validierung, Mittel ± Std über 3 Seeds): vortrainiert, Multi-Task 0,478 ± 0,015 · ohne Vortraining 0,436 ± 0,005 · nur Alter 0,481 ± 0,018.

Abbildung 1: Konfusionsmatrix Alter, wav2vec 2.0 (`results/wav2vec_test_cm_age.png`); Recall pro Klasse 0,69 / 0,61 / 0,56 / 0,57 (ResNet18: 0,52 / 0,49 / 0,48 / 0,34).

**Alter.** Beide Modelle liegen deutlich über Zufall und über den klassischen Baselines. wav2vec 2.0 übertrifft das ResNet18 um 15 Punkte; die Konfidenzintervalle überlappen nicht. Die eGeMAPS-Merkmale verbessern die MFCC-Baseline leicht, bleiben aber unter beiden gelernten Darstellungen. Vortraining ist damit der wichtigste Faktor: ImageNet bringt dem ResNet18 rund 4 Punkte (Tabelle 2), Vortraining auf Sprache rund 15 weitere.

**Geschlecht.** Alle Ansätze erreichen 0,92–0,93; die Intervalle von A und B sind praktisch identisch. Die Grundtonhöhe trennt die beiden Klassen bereits gut, zusätzliche Modellkapazität bringt hier nichts. Gemeinsames Lernen des Geschlechts verbessert die Altersschätzung des ResNet18 nicht (0,478 vs. 0,481).

**Fehleranalyse.** Fehler betreffen fast ausschließlich Nachbargruppen; Verwechslungen über zwei Gruppen hinweg liegen bei wav2vec unter 4 %. Am stärksten profitiert die seltenste Gruppe 60+ (0,34 → 0,57), die das ResNet18 meist als 40–59 einordnet. Das ResNet18 überfittet ab etwa der dritten Epoche: Der Trainingsverlust sinkt weiter, während der Validierungs-UAR bei 0,47 stagniert. Mit rund 3.000 Trainingssprecher*innen ist ein feinjustiertes CNN datenbegrenzt; das eingefrorene wav2vec-Modell bringt seine Repräsentation aus dem Vortraining mit.

**Fairness und Kalibrierung.** wav2vec 2.0 schätzt das Alter bei Frauen und Männern gleich gut (je 0,61), obwohl nur 15 % der Trainingsclips von Frauen stammen; das ResNet18 ist bei Frauen etwas schwächer (0,44). Beide Modelle sind überkonfident: wav2vec ordnet der vorhergesagten Altersgruppe im Mittel 77 % Wahrscheinlichkeit zu, ist aber nur bei 60 % der Clips richtig.

**Prototyp.** Im Live-Test mit einer Person (normale, tiefe und hohe Stimme) lagen beide Modelle bei normaler Stimme richtig und ordneten die tiefe Stimme als älter ein. Bei Falsett kippte das ResNet18 zu „<20, weiblich“, während wav2vec beim Geschlecht stabil blieb, das Alter aber mit 90 % Sicherheit zu hoch schätzte. Das ist ein anschauliches Einzelbeispiel, kein systematischer Test.

## 5 Discussion & Limitations

- **Label-Qualität:** Alter und Geschlecht sind Selbstangaben, das Alter nur in Jahrzehnten. Eine Person mit 39 und eine mit 40 landen in verschiedenen Klassen, obwohl sie gleich klingen. Das begrenzt die erreichbare Genauigkeit und erklärt einen Teil der Nachbarfehler.
- **Datenverteilung:** 85 % der Clips stammen von Männern; über 60 gibt es in Validierung und Test nur je 45 Sprecher*innen. Die Werte für diese Gruppen sind entsprechend unsicher.
- **Vortrainingsdaten:** XLS-R wurde u. a. auf Common-Voice-Audio vortrainiert, allerdings ohne Alters- oder Geschlechtslabels. Ein kleiner Vorteil durch bekannte Aufnahmen ist nicht auszuschließen.
- **Kalibrierung:** Die ausgegebenen Wahrscheinlichkeiten sind höher als die tatsächliche Trefferquote und sollten vor einem Einsatz kalibriert werden.
- **Modellgröße:** XLS-R ist mit rund 300 Mio. Parametern etwa 27-mal größer als das ResNet18 und auf einer Laptop-CPU merklich langsamer; das ResNet18 bleibt die leichtgewichtige Alternative.
- **Binäres Geschlecht:** Nicht-binäre und andere Angaben sind zu selten und wurden ausgeschlossen. Die Modelle können diese Personen nicht korrekt abbilden.
- **Domäne:** Vorgelesener Text, Deutsch, vorwiegend Laptop- oder Handy-Mikrofon. Spontansprache, Dialekte, Krankheit oder Lärm sind nicht abgedeckt; eine verstellte Stimme kann die Vorhersage verschieben.
- **Ethik:** Ein Fehler bei der Altersschätzung kann Erwachsene aussperren oder Minderjährige durchlassen. Ein solches System sollte höchstens als ein Signal unter mehreren und nie als alleinige Entscheidung dienen. Außerdem lassen sich Merkmale aus der Stimme ohne Wissen der Person ableiten (Profiling); der Einsatz braucht Transparenz und Einwilligung.

## 6 Conclusion

Aus vier Sekunden gelesener Sprache lässt sich das Geschlecht mit allen untersuchten Ansätzen zuverlässig schätzen (UAR 0,93), die Altersgruppe dagegen nur mäßig. Ein eingefrorenes, auf Sprache vortrainiertes wav2vec-2.0-Modell mit einfacher logistischer Regression erreicht beim Alter 0,61 und übertrifft ein feinjustiertes ResNet18 (0,46) deutlich, bei gleicher Genauigkeit für Frauen und Männer. Der entscheidende Faktor ist Vortraining auf Sprache, nicht die Größe des Klassifikators. Offene Punkte sind die Kalibrierung der Wahrscheinlichkeiten, systematische Robustheitstests gegen Rauschen und verstellte Stimmen sowie das Feinjustieren des Sprachmodells.

---

## Literatur (vor Abgabe prüfen und formatieren)

- Ardila, R. et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. *LREC 2020*.
- Babu, A. et al. (2022). XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. *Interspeech 2022*. arXiv:2111.09296.
- Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*.
- Burkhardt, F., Eckert, M., Johannsen, W., Stegmann, J. (2010). A Database of Age and Gender Annotated Telephone Speech. *LREC 2010*.
- Burkhardt, F., Wagner, J., Wierstorf, H., Eyben, F., Schuller, B. (2023). Speech-based Age and Gender Prediction with Transformers. *ITG Conference on Speech Communication*. arXiv:2306.16962.
- Eyben, F. et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing. *IEEE Transactions on Affective Computing* 7(2).
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.
- Hechmi, K. et al. (2021). VoxCeleb Enrichment for Age and Gender Recognition. *ASRU 2021*. arXiv:2109.13510.
- Hershey, S. et al. (2017). CNN Architectures for Large-Scale Audio Classification. *ICASSP 2017*.
- Kwaśny, D., Hemmerling, D. (2020). Joint Gender and Age Estimation Based on Speech Signals Using x-Vectors and Transfer Learning. arXiv:2012.01551.
- Palanisamy, K., Singhania, D., Yao, A. (2020). Rethinking CNN Models for Audio Classification. arXiv:2007.11154.
- Pasad, A., Chou, J.-C., Livescu, K. (2021). Layer-wise Analysis of a Self-supervised Speech Representation Model. *ASRU 2021*. arXiv:2107.04734.
- Park, D. S. et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. *Interspeech 2019*.
- Schuller, B. et al. (2010). The INTERSPEECH 2010 Paralinguistic Challenge. *Interspeech 2010*.
- Snyder, D. et al. (2018). X-Vectors: Robust DNN Embeddings for Speaker Recognition. *ICASSP 2018*.
