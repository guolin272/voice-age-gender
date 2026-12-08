# Paper-Entwurf (Mini-Paper, max. 4 Seiten)

> Entwurf zum Übertragen ins Proceedings-Template. Abschnitte 1–3 sind ausformuliert, 4–6 haben eine Struktur mit TODOs, die nach dem Training ausgefüllt werden.
> **Literaturangaben vor der Abgabe selbst prüfen** (Autoren, Jahr, Venue) und im Zitierstil des Templates formatieren.

---

**Titel:** Wie alt klingt eine Stimme? Multi-Task-Schätzung von Altersgruppe und Geschlecht mit einem CNN auf Mel-Spektrogrammen

**Autor:** Guohua Lin, Hochschule Düsseldorf, Fachbereich Medien, B.Sc. Data Science, KI und Intelligente Systeme

**Abstract (≈100 Wörter, zuletzt schreiben).** Wir untersuchen, wie gut ein Standard-Faltungsnetz aus wenigen Sekunden gelesener Sprache die Altersgruppe (<20, 20–39, 40–59, 60+) und das Geschlecht einer Person schätzen kann. Ein ImageNet-vortrainiertes ResNet18 mit zwei Ausgabeköpfen wird auf Log-Mel-Spektrogrammen deutscher Common-Voice-Aufnahmen trainiert, aufgeteilt nach Sprechern. Wir erreichen TODO UAR für das Alter und TODO UAR für das Geschlecht gegenüber TODO / TODO einer MFCC-Baseline. Die Fehleranalyse zeigt TODO. Ein interaktiver Prototyp macht die Vorhersage und ihre Unsicherheit live erfahrbar. Repository: QR-Code.

---

## 1 Introduction & Motivation

Sprachschnittstellen sind inzwischen alltäglich, sie wissen aber in der Regel nicht, wer mit ihnen spricht. Eine grobe Einschätzung des Alters aus der Stimme hätte gesellschaftlichen Nutzen: Plattformen mit Voice-Chat könnten Minderjährige besser schützen, ohne Ausweisdokumente einzusammeln, und Sprachassistenten könnten mit Kindern anders kommunizieren als mit Erwachsenen. Dieselbe Technik birgt aber Risiken: Fehlklassifikationen können Menschen ausschließen, und Merkmale aus der Stimme abzuleiten, ohne dass die Person es merkt, berührt den Datenschutz.

Akustisch ist die Aufgabe schwierig. Die Stimme verändert sich mit dem Alter (Stimmbruch, hormonelle Veränderungen, im höheren Alter z. B. mehr Rauigkeit und Zittern), aber diese Veränderungen verlaufen individuell sehr unterschiedlich und überlagern sich mit Sprechweise, Gesundheitszustand und Aufnahmebedingungen. Selbst Menschen schätzen das Alter fremder Stimmen nur grob.

Diese Arbeit untersucht deshalb die Frage: **Wie gut kann ein kompaktes, echtzeitfähiges CNN aus etwa vier Sekunden gelesener deutscher Sprache Altersgruppe und Geschlecht bestimmen, und wo liegen die Grenzen?** Unsere Beiträge sind (1) eine reproduzierbare Pipeline auf frei verfügbaren Daten mit sprecherdisjunkter Evaluation, (2) ein Vergleich mit einer klassischen MFCC-Baseline und Ablationen zu Vortraining und Multi-Task-Learning sowie (3) ein interaktiver Prototyp, der die Unsicherheit des Modells sichtbar macht.

## 2 State of the Art

**Datensätze.** Für die Alters- und Geschlechtserkennung aus Sprache gibt es nur wenige öffentliche Korpora. aGender [Burkhardt et al. 2010] enthält deutsche Telefonaufnahmen von 945 Sprecher*innen und wurde gezielt für diese Aufgabe gesammelt. Er war Grundlage der Altersaufgabe der Interspeech 2010 Paralinguistic Challenge [Schuller et al. 2010], in der vor allem GMM- und SVM-Systeme auf großen akustischen Merkmalssätzen eingesetzt wurden. Mozilla Common Voice [Ardila et al. 2020] ist ein frei lizenziertes, crowdgesourctes Korpus vorgelesener Sätze, bei dem viele Sprecher*innen freiwillig Alter (in Jahrzehnten) und Geschlecht angeben. Für VoxCeleb wurden Altersangaben nachträglich über Prominenten-Datenbanken ergänzt [Hechmi et al. 2021].

**Merkmale und Modelle.** Klassische Ansätze nutzen MFCCs oder i-Vektoren mit GMM/SVM. Später setzten sich Sprecher-Embeddings wie x-Vektoren durch [Snyder et al. 2018], die sich auch für Alters- und Geschlechtsschätzung erweitern lassen [Kwaśny & Hemmerling 2020]. Parallel dazu hat sich in der Audioklassifikation die Verarbeitung von Log-Mel-Spektrogrammen mit Bild-CNNs etabliert [Hershey et al. 2017]; auf ImageNet vortrainierte Netze lassen sich dabei erfolgreich auf Spektrogramme übertragen [Palanisamy et al. 2020]. Für Common Voice berichten mehrere Arbeiten über CNNs, die Alter und Geschlecht gemeinsam klassifizieren (zusammengefasst in [Burkhardt et al. 2023]). Den aktuellen Stand bilden selbstüberwacht vortrainierte Transformer wie wav2vec 2.0 [Baevski et al. 2020]; Burkhardt et al. [2023] feintunen ein solches Modell auf mehreren Korpora und erreichen für das Geschlecht mindestens 91 % Accuracy und für das Alter einen mittleren Fehler von 7–11 Jahren.

**Einordnung.** Unsere Arbeit liegt bewusst zwischen klassischer Baseline und großen Transformer-Modellen: Ein ResNet18 [He et al. 2016] ist klein genug, um in Echtzeit auf einem Laptop zu laufen und vollständig nachvollzogen zu werden, und nutzt dennoch Transfer Learning. Statt eines neuen Modells liegt der Schwerpunkt auf einer sauberen, sprecherdisjunkten Evaluation, dem Vergleich mit einer Baseline und der kritischen Analyse, für welche Gruppen das Modell versagt.

## 3 Method

**Daten.** Wir verwenden Common Voice Scripted Speech 27.0 (Deutsch). Behalten werden nur validierte Clips mit Alters- und binärer Geschlechtsangabe; andere Geschlechtsangaben sind zu selten für eigene Klassen (siehe Limitations). Die Jahrzehnte werden zu vier Klassen zusammengefasst: <20, 20–39, 40–59 und 60+. Pro Sprecher werden höchstens 20 Clips verwendet und pro Altersklasse höchstens 15.000. Die Aufteilung in Training, Validierung und Test (70/15/15) erfolgt **nach Sprecher-ID**, stratifiziert nach Alter × Geschlecht, sodass keine Stimme in mehr als einem Split vorkommt. TODO: Tabelle mit Clips/Sprechern pro Klasse und Split (`results/data_stats.md`).

**Vorverarbeitung.** Jedes Signal wird zu Mono konvertiert, auf 16 kHz resampelt, von Stille am Anfang und Ende befreit (Schwelle 30 dB) und auf 4 s gebracht (mittlerer Ausschnitt bzw. Auffüllen mit Nullen). Daraus wird ein Log-Mel-Spektrogramm mit 64 Bändern (20–8000 Hz, 25-ms-Fenster, 10-ms-Hop) berechnet, also 64 × 401 Werte. Jedes Spektrogramm wird auf Mittelwert 0 und Standardabweichung 1 normalisiert, damit Lautstärke und Mikrofonverstärkung keine Rolle spielen. Dieselbe Vorverarbeitung läuft im Prototyp.

**Modell.** Wir verwenden ein auf ImageNet vortrainiertes ResNet18. Die erste Faltung wird für einen Eingangskanal angepasst, indem die vortrainierten Gewichte über die drei Farbkanäle summiert werden. Der ursprüngliche Klassifikator wird durch Dropout (p = 0,3) und zwei lineare Köpfe für Alter (4 Klassen) und Geschlecht (2 Klassen) ersetzt. Der Verlust ist L = CE_Alter + λ · CE_Geschlecht mit λ = 0,5. Beide Cross-Entropy-Terme werden mit der inversen Klassenhäufigkeit gewichtet.

**Training.** AdamW (Lernrate 3·10⁻⁴, Weight Decay 10⁻⁴), Cosine-Annealing, Batchgröße 64, Mixed Precision, SpecAugment [Park et al. 2019] mit einer Frequenzmaske (≤ 8 Bänder) und einer Zeitmaske (≤ 40 Frames). Gespeichert wird das Modell mit dem besten gewichteten Validierungs-UAR (0,75 · Alter + 0,25 · Geschlecht). Early Stopping greift nach 4 Epochen ohne Verbesserung. Hardware: eine NVIDIA RTX 3060 Ti.

**Baseline und Ablationen.** (a) MFCC-Baseline: 40 MFCCs, die als DCT aus denselben Log-Mel-Spektrogrammen berechnet werden; Mittelwert und Standardabweichung über die Zeit (80 Merkmale) gehen in eine logistische Regression mit Klassengewichtung. (b) ResNet18 ohne Vortraining. (c) ResNet18 nur für das Alter (λ = 0).

**Evaluation.** Hauptmetrik ist der Unweighted Average Recall (UAR, Zufall = 0,25 bzw. 0,5), ergänzt durch Accuracy, Macro-F1 und Confusion Matrices. Für die Fairness-Analyse berechnen wir den Alters-UAR getrennt für männliche und weibliche Sprecher.

**Prototyp.** Eine Gradio-Webanwendung nimmt Audio vom Mikrofon (Laptop oder Handy über HTTPS) entgegen, zeigt das Mel-Spektrogramm und die Softmax-Wahrscheinlichkeiten beider Köpfe an.

## 4 Results & Evaluation  *(nach dem Training ausfüllen)*

Tabelle 1: Test-Ergebnisse (UAR / Accuracy)

| Modell | Alter UAR | Alter Acc | Geschlecht UAR |
|---|---|---|---|
| Zufall | 0,25 | – | 0,50 |
| MFCC + LogReg | TODO | TODO | TODO |
| ResNet18, ohne Vortraining | TODO | TODO | TODO |
| ResNet18, nur Alter | TODO | TODO | – |
| **ResNet18, vortrainiert, Multi-Task** | **TODO** | **TODO** | **TODO** |

Abbildung 1: Confusion Matrix Alter (`results/resnet18_pretrained_test_cm_age.png`)

Was beschreiben:
- Abstand zur Baseline: Lohnt sich das CNN? Wie viel bringt Vortraining, wie viel Multi-Task?
- Welche Klassen werden verwechselt? Erwartung: vor allem Nachbarklassen, die Grenzen sind fließend
- Alters-UAR männlich vs. weiblich
- Kurzer Vergleich mit der Literatur (auf UAR achten, Datensätze sind nicht identisch)

## 5 Discussion & Limitations

- **Label-Qualität:** Alter und Geschlecht sind Selbstangaben, das Alter nur in Jahrzehnten. Eine Person mit 39 und eine mit 40 landen in verschiedenen Klassen, obwohl sie gleich klingen. Das setzt der erreichbaren Genauigkeit eine Grenze.
- **Datenverteilung:** Unter 20 und über 60 sind seltener (TODO: Zahlen). Gewichtung hilft nur teilweise.
- **Binäres Geschlecht:** Nicht-binäre und andere Angaben sind zu selten und wurden ausgeschlossen. Das Modell kann diese Personen nicht korrekt abbilden.
- **Domäne:** Vorgelesener Text, Deutsch, vorwiegend Laptop- oder Handy-Mikrofon. Spontansprache, Dialekte, Krankheit oder Lärm sind nicht abgedeckt. TODO: Beobachtungen aus der Demo.
- **Wenige Sekunden Audio:** Bei 4 s Länge fehlen manche Hinweise auf das Alter, etwa Sprechtempo oder Pausen.
- **Ethik:** Ein Fehler bei der Altersschätzung kann Erwachsene aussperren oder Minderjährige durchlassen. Ein solches System sollte höchstens als ein Signal unter mehreren und nie als alleinige Entscheidung dienen. Außerdem lassen sich Merkmale aus der Stimme ohne Wissen der Person ableiten (Profiling); der Einsatz braucht Transparenz und Einwilligung.

## 6 Conclusion

TODO (3–4 Sätze): Fragestellung, Hauptergebnis in Zahlen, wichtigste Grenze, Ausblick (z. B. wav2vec 2.0 / WavLM, längere Aufnahmen, Regression mit feineren Labels, Kalibrierung der Wahrscheinlichkeiten).

---

## Literatur (vor Abgabe prüfen und formatieren)

- Ardila, R. et al. (2020). Common Voice: A Massively-Multilingual Speech Corpus. *LREC 2020*.
- Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*.
- Burkhardt, F., Eckert, M., Johannsen, W., Stegmann, J. (2010). A Database of Age and Gender Annotated Telephone Speech. *LREC 2010*.
- Burkhardt, F., Wagner, J., Wierstorf, H., Eyben, F., Schuller, B. (2023). Speech-based Age and Gender Prediction with Transformers. *ITG Conference on Speech Communication*. arXiv:2306.16962.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.
- Hechmi, K. et al. (2021). VoxCeleb Enrichment for Age and Gender Recognition. *ASRU 2021*. arXiv:2109.13510.
- Hershey, S. et al. (2017). CNN Architectures for Large-Scale Audio Classification. *ICASSP 2017*.
- Kwaśny, D., Hemmerling, D. (2020). Joint Gender and Age Estimation Based on Speech Signals Using x-Vectors and Transfer Learning. arXiv:2012.01551.
- Palanisamy, K., Singhania, D., Yao, A. (2020). Rethinking CNN Models for Audio Classification. arXiv:2007.11154.
- Park, D. S. et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. *Interspeech 2019*.
- Schuller, B. et al. (2010). The INTERSPEECH 2010 Paralinguistic Challenge. *Interspeech 2010*.
- Snyder, D. et al. (2018). X-Vectors: Robust DNN Embeddings for Speaker Recognition. *ICASSP 2018*.
