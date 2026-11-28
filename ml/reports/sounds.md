# Sound classifier

Trained 2026-11-28 on 15676 one-second windows: ESC-50 clips
(snoring, coughing, sneezing, breathing, laughing, crying, and 44 other everyday sounds)
and LibriSpeech speech, mixed into synthetic bedroom background at 3-30 dB above it,
at 16 kHz and 48 kHz. 5-fold cross-validation by recording group.

| Sound | Seconds | F1 | Found (recall) | Correct when it says so (precision) |
|---|---|---|---|---|
| breath | 244 | 0.34 | 30% | 40% |
| snore | 246 | 0.36 | 36% | 37% |
| cough | 271 | 0.51 | 57% | 46% |
| talk | 2986 | 0.84 | 85% | 84% |
| other | 11929 | 0.93 | 93% | 94% |

Confusion matrix (rows = true, columns = predicted):

| | breath | snore | cough | talk | other |
|---|---|---|---|---|---|
| **breath** | 73 | 2 | 5 | 6 | 158 |
| **snore** | 7 | 88 | 4 | 10 | 137 |
| **cough** | 2 | 1 | 155 | 35 | 78 |
| **talk** | 11 | 7 | 30 | 2544 | 394 |
| **other** | 91 | 140 | 145 | 445 | 11108 |

Caveat: these are clean, close-up clips. Real bedrooms are messier, so expect
lower numbers at night. ESC-50 is licensed for non-commercial use only.
