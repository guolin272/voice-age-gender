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

**Warum nicht wav2vec 2.0?**
Wahrscheinlich bessere Ergebnisse (Burkhardt et al. 2023), aber 95–300 Mio. Parameter, längeres Training, langsamer in der Demo und schwerer nachzuvollziehen. Das ist der naheliegende nächste Schritt.

**Ist die Softmax-Ausgabe eine echte Wahrscheinlichkeit?**
Nicht unbedingt. Neuronale Netze sind oft überkonfident. Man müsste kalibrieren (z. B. Temperature Scaling). Ehrlich als Limitation nennen.

**Wo versagt das Modell?**
TODO nach Training: Confusion Matrix ansehen, typische Verwechslungen, Unterschied m/w, Beobachtungen aus der Demo.

**Gesellschaftlicher Kontext / Ethik?**
Jugendschutz ohne Ausweis ist datensparsam, aber Fehler haben Folgen. Daher nur als ein Signal unter mehreren, mit Transparenz und Einwilligung; keine verdeckte Profilbildung.
