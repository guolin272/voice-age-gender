# Poster-Inhalt (DIN A1, 3 Spalten)

**Titelleiste:** Wie alt klingt deine Stimme? Altersgruppe & Geschlecht aus 4 Sekunden Sprache
Guohua Lin · Hochschule Düsseldorf · B.Sc. DAISY · Advances in Intelligent Systems

| Spalte 1 – Motivation | Spalte 2 – Technische Umsetzung | Spalte 3 – Ergebnisse & Ausblick |
|---|---|---|
| **Problem:** Sprachsysteme wissen nicht, wer spricht | Pipeline-Grafik (`docs/pipeline.png`) | Tabelle: Baseline vs. CNN (UAR) |
| **Mehrwert:** Jugendschutz ohne Ausweis, kindgerechte Assistenten | Daten: Common Voice DE, X Clips, Y Sprecher, Split nach Sprecher | Confusion Matrix Alter |
| **Warum schwer?** Stimmalterung ist individuell, Grenzen fließend | Beispiel-Spektrogramme: jung vs. alt, m vs. w | Alter-UAR männlich vs. weiblich |
| **Forschungsfrage:** Wie gut schafft das ein kompaktes CNN, und wo liegen die Grenzen? | Modell: ResNet18 (vortrainiert) mit zwei Köpfen, Multi-Task-Loss | **Grenzen:** Selbstangaben, binäres Geschlecht, wenige <20 |
| **Ethik-Kasten:** Fehler schließen Menschen aus → nie alleinige Entscheidung | Warum so? 3 Kernentscheidungen mit Alternativen (aus `decisions.md`) | Ausblick: wav2vec 2.0, längere Aufnahmen, Kalibrierung |
| | | **QR-Code → GitHub-Repo** · „Probier's selbst!“ → QR zur Demo |

Gestaltungsregeln: Titel ≥ 80 pt, Text ≥ 24 pt, pro Spalte max. ca. 150 Wörter, mehr Grafiken als Text.
