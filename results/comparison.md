# Vergleich auf dem Testset (639 Sprecher, 6.063 Clips)

| Ansatz | UAR Alter | UAR Geschlecht | UAR Alter (m) | UAR Alter (w) |
|---|---|---|---|---|
| Zufall | 0.250 | 0.500 | 0.250 | 0.250 |
| MFCC + LogReg (Baseline) | 0.352 | 0.919 | 0.356 | 0.313 |
| eGeMAPS + LogReg | 0.393 | 0.928 | 0.393 | 0.422 |
| wav2vec 2.0 XLS-R (eingefroren) + LogReg | 0.606 | 0.929 | 0.609 | 0.610 |
| ResNet18 auf Log-Mel (unser Modell) | 0.457 | 0.931 | 0.456 | 0.440 |
