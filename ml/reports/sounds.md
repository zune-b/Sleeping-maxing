# Sound classifier

Trained 2026-11-28 on 98474 one-second windows: ESC-50 clips
(snoring, coughing, sneezing, breathing, laughing, crying, and 44 other everyday sounds)
and MINDS-14 phone speech, mixed into synthetic bedroom background at 3-30 dB above it,
at 16 kHz and 48 kHz; plus real snoring and other sounds from 24 PSG-Audio sleep-lab nights.
5-fold cross-validation by recording group (clip fold, speaker, patient).

| Sound | Seconds | F1 | Found (recall) | Correct when it says so (precision) |
|---|---|---|---|---|
| breath | 244 | 0.24 | 25% | 22% |
| snore | 28383 | 0.69 | 65% | 73% |
| cough | 271 | 0.37 | 43% | 32% |
| talk | 2986 | 0.65 | 90% | 51% |
| other | 66590 | 0.86 | 86% | 85% |

Confusion matrix (rows = true, columns = predicted):

| | breath | snore | cough | talk | other |
|---|---|---|---|---|---|
| **breath** | 62 | 9 | 10 | 23 | 140 |
| **snore** | 20 | 18576 | 4 | 385 | 9398 |
| **cough** | 9 | 0 | 116 | 100 | 46 |
| **talk** | 12 | 18 | 29 | 2682 | 245 |
| **other** | 176 | 6970 | 200 | 2107 | 57137 |

**Real bedrooms** (PSG-Audio, 24 patients, bedside mic, snoring marked by the sleep lab):
snoring found 66% of 28137 s; other sounds wrongly called snoring 12% of 54661 s.

Caveat: these are clean, close-up clips. Real bedrooms are messier, so expect
lower numbers at night. ESC-50 is licensed for non-commercial use only.
