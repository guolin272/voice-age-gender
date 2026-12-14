# Poster-Inhalt (DIN A1 quer, 4 Spalten)

Fertiges Poster: [`docs/poster_A1_quer.pdf`](poster_A1_quer.pdf) · Stand 14.12.2026 (wav2vec 2.0 als Hauptmodell, ResNet18 als Vergleich)

**Kopfzeile:** Wie alt klingt deine Stimme? · Altersgruppe und Geschlecht aus 4 Sekunden Sprache: vortrainiertes Sprachmodell vs. CNN · Guohua Lin · HSD · B.Sc. DAISY · Logos HSD + ZDD · QR-Code → GitHub

| 1 · Motivation | 2 · Daten & zwei Wege | 3 · Ergebnisse | 4 · Fehler & Ausblick |
|---|---|---|---|
| **Problem:** Sprachsysteme wissen nicht, wer spricht | 40.806 Clips · 4.259 Sprecher*innen · 4 Altersgruppen | **wav2vec: Alter 0,61 (KI 0,57–0,64), Geschlecht 0,93** | Konfusionsmatrix Alter (wav2vec), Fehler fast nur in der Nachbargruppe |
| **Relevanz:** Jugendschutz ohne Ausweis, kindgerechte Assistenten | ⚠ 85 % Männer (orange als Problem markiert) | Balken aller 4 Ansätze mit KI für A und B: überlappen nicht | **Überkonfident:** 77 % Sicherheit vs. 60 % Treffer |
| **Warum schwer?** Stimmalterung individuell, gelabelte Sprecher knapp | Pipeline mit zwei Zweigen: **A** wav2vec 2.0 eingefroren + LogReg (Hauptmodell), **B** Log-Mel + ResNet18 (Vergleich) | **Fairer bei Frauen:** ResNet 0,46/0,44 vs. wav2vec 0,61/0,61 | **Probier's selbst!** normal / tief / hoch, ResNet vs. wav2vec |
| **Forschungsfrage:** CNN vs. vortrainiertes Sprachmodell, wo liegen die Grenzen? | Schicht 6 auf Val gewählt | **Warum gewinnt wav2vec?** ResNet überfittet; ImageNet +4, Sprache +15 | **Grenzen:** Jahrzehnte, wenige Frauen/60+, binär, XLS-R kennt CV-Audio · **Nächstes:** Kalibrierung, Rauschen, Feinjustieren |
| **Ethik-Kasten:** nie alleinige Entscheidung | | | |

Für die KI-CON zusätzlich: QR-Code zur Live-Demo (gradio.live-Link am Tag selbst erzeugen).
