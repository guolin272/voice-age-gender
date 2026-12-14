# Vorbereitung Fachgespräch (KI-CON)

Wahrscheinliche Fragen mit Kurzantworten. Die Antworten **selbst formulieren können**, nicht auswendig lernen.

**Was ist ein Mel-Spektrogramm und warum Mel?**
Das Signal wird in kurze Fenster (25 ms) zerlegt, je Fenster per FFT in Frequenzen. Die Frequenzachse wird auf die Mel-Skala gestaucht: unten fein, oben grob, so wie das menschliche Gehör. Am Ende Logarithmus (dB), weil Lautstärke logarithmisch wahrgenommen wird und die Werte sonst über viele Größenordnungen streuen.

**Warum ein Bild-CNN für Audio?**
Ein Spektrogramm ist ein 2D-Bild (Zeit × Frequenz). Alterstypische Muster wie Grundfrequenz, Formanten und Rauigkeit sind lokale Muster darin, die Faltungen gut erkennen. Vortrainierte Filter (Kanten, Texturen) sind auch auf Spektrogrammen nützlich.

**Warum funktioniert ImageNet-Vortraining überhaupt?**
Die frühen Schichten lernen allgemeine Bildmerkmale (Kanten, Übergänge, Texturen), die nicht an Fotos gebunden sind. Das gibt einen besseren Startpunkt als Zufallsgewichte. Überprüft mit dem Lauf `--no-pretrained`.

**Was macht die Anpassung der ersten Schicht?**
ResNet erwartet 3 Kanäle (RGB). Die vortrainierten Gewichte werden über die 3 Kanäle summiert. Das entspricht mathematisch dem Fall, dass man das Graubild 3× kopiert, spart aber Rechenzeit.

**Warum Split nach Sprecher?**
Sonst Data Leakage: Das Modell erkennt die Stimme wieder statt das Alter zu schätzen, und die Testwerte werden zu gut.

**Warum UAR statt Accuracy?**
Die Klassen sind ungleich groß. Ein Modell, das immer die häufigste Klasse sagt, hätte hohe Accuracy, aber UAR = 0,25. Außerdem ist UAR der Standard in der Literatur (Interspeech Challenges).

**Was ist Cross-Entropy, warum Klassengewichte?**
CE = −log(vorhergesagte Wahrscheinlichkeit der richtigen Klasse). Die Gewichte machen Fehler bei seltenen Klassen teurer, damit das Modell sie nicht ignoriert.

**Warum Multi-Task, warum λ = 0,5?**
Ein gemeinsamer Rumpf spart Größe und nutzt gemeinsame Merkmale. Geschlecht ist leichter, deshalb weniger Gewicht, damit es das Training nicht dominiert. Überprüft mit `--gender-weight 0`.

**Was ist SpecAugment?**
Zufällige Frequenz- und Zeitstreifen werden auf 0 gesetzt. Das ist Regularisierung: Das Modell darf sich nicht auf einzelne Bänder verlassen.

**Warum Normalisierung pro Aufnahme?**
Mikrofone und Abstand ändern den Pegel. Nach der Normalisierung zählt nur die Form des Spektrums, nicht die Lautstärke. Wichtig für die Demo mit fremden Handys.

**Was macht AdamW / Cosine-Schedule / Mixed Precision?**
AdamW: adaptive Lernraten pro Parameter, Weight Decay entkoppelt. Cosine: Die Lernrate sinkt sanft gegen 0, sodass das Modell am Ende fein justiert. Mixed Precision: Rechnung in float16, wo es geht → schneller, weniger GPU-Speicher, GradScaler verhindert Unterlauf der Gradienten.

**Warum ist jetzt wav2vec 2.0 das Hauptmodell?**
Im Vergleich auf denselben Clips war es beim Alter klar besser (UAR 0,61 vs. 0,46, Konfidenzintervalle überlappen nicht) und bei Frauen genauso gut wie bei Männern. Das ResNet überfittet, weil ~3.000 Trainingssprecher zu wenig sind. wav2vec bringt sein Wissen über Stimmen aus dem Vortraining mit. Nach dem Feedback im Praktikum ist es deshalb Hauptmodell, das ResNet bleibt als Vergleich.

**Was ist wav2vec 2.0 / XLS-R?**
Ein Transformer, der direkt auf der Wellenform arbeitet: Ein CNN-Encoder macht alle 20 ms einen Vektor, 24 Transformer-Schichten verbinden sie. Vortrainiert selbstüberwacht (Lückentext für Audio: verdeckte Stellen erraten), ohne Labels, auf ~436.000 Stunden Sprache in 128 Sprachen. ~300 Mio. Parameter.

**Was heißt eingefroren? Warum nicht feinjustiert?**
Die Gewichte von wav2vec werden nicht verändert; es liefert nur Merkmale. Trainiert wird nur eine logistische Regression darauf. Das ist schnell, deterministisch und überfittet kaum. Feinjustieren wäre vermutlich etwas besser, braucht aber Stunden, viel GPU-Speicher und überfittet bei wenigen Sprechern leicht. Das ist der nächste Schritt.

**Warum Schicht 6?**
Auf Validierung getestet: 6 → 0,629, 12 → 0,612, 18 → 0,615, 24 → 0,590. Frühe Schichten tragen mehr Klang- und Sprechermerkmale, späte mehr sprachlichen Inhalt (Pasad et al. 2021). Fürs Alter zählt der Klang.

**Wie wird aus einer Aufnahme ein Vektor?**
Pro 20 ms ein 1024er-Vektor aus Schicht 6, dann Mittelwert über die Zeit → ein Vektor pro Aufnahme, unabhängig von der Länge.

**Ist der Vergleich fair?**
Gleiche Clips, gleicher Sprecher-Split, gleiche Metrik, Testset nur einmal am Ende. Einschränkung: XLS-R hat beim Vortraining auch Common-Voice-Audio gehört, aber ohne Alters- oder Geschlechtslabels.

**Was ist das Konfidenzintervall und warum Bootstrap über Sprecher?**
Die Testsprecher werden 1.000-mal mit Zurücklegen neu gezogen und jedes Mal die UAR berechnet; die mittleren 95 % der Werte sind das Intervall. Über Sprecher statt Clips, weil Clips einer Person nicht unabhängig sind. Mehrere Seeds wären bei der LogReg sinnlos, sie ist deterministisch.

**Was zeigt der Demo-Test mit verstellter Stimme?**
Falsett: ResNet kippt zu „<20, weiblich“, wav2vec bleibt „männlich“, schätzt das Alter aber mit 90 % zu hoch. wav2vec hört also nicht nur auf die Tonhöhe. Aber: eine Person, kein Beweis.

**Ist die Softmax-Ausgabe eine echte Wahrscheinlichkeit?**
Nein, gemessen: 77 % Sicherheit vs. 60 % Treffer. Neuronale Netze sind oft überkonfident. Man müsste kalibrieren (z. B. Temperature Scaling). Ehrlich als Limitation nennen.

**Wo versagt das Modell?**
Fehler liegen fast nur in der Nachbargruppe (z. B. 38 vs. 41 Jahre klingen gleich, Labels nur in Jahrzehnten). 60+ wird oft als 40–59 erkannt (wav2vec 0,57 richtig, ResNet nur 0,34). Beide Modelle sind überkonfident: wav2vec ist sich im Mittel zu 77 % sicher, liegt aber nur bei 60 % richtig. Mikrofon und verstellte Stimme verschieben die Vorhersage.

**Gesellschaftlicher Kontext / Ethik?**
Jugendschutz ohne Ausweis ist datensparsam, aber Fehler haben Folgen. Daher nur als ein Signal unter mehreren, mit Transparenz und Einwilligung; keine verdeckte Profilbildung.
