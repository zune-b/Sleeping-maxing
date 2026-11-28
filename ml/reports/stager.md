# Sleep/wake model (PSG-Audio)

Trained 2026-11-28 on 78 nights (347 h) from: psg-audio.
Validation: 5-fold cross-validation by night (a night is never in both training and test).

| Method | Accuracy | Cohen's κ | Sleep/wake acc. | F1 wake | F1 light | F1 deep | F1 REM | Sleep-time error | Deep % error | REM % error |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 44.0% | -0.02 | 79.8% | 0.11 | 0.62 | 0.07 | 0.04 | 36 min | 22.3 pts | 12.3 pts |
| trees | 80.5% | 0.21 | 88.9% | 0.39 | 0.89 | 0.08 | 0.00 | 16 min | 6.1 pts | 2.5 pts |
| trees+hmm(alpha=0.5) **(exported)** | 42.5% | 0.09 | 79.8% | 0.34 | 0.56 | 0.15 | 0.06 | 39 min | 20.2 pts | 24.4 pts |
| trees+hmm(alpha=0.75) | 38.3% | 0.09 | 77.7% | 0.34 | 0.51 | 0.15 | 0.07 | 45 min | 22.2 pts | 27.3 pts |
| trees+hmm(alpha=1.0) | 36.5% | 0.09 | 76.2% | 0.33 | 0.49 | 0.15 | 0.07 | 49 min | 22.8 pts | 28.3 pts |

Confusion matrix for the exported method (rows = expert label, columns = model):

| | wake | light | deep | rem |
|---|---|---|---|---|
| **wake** | 2182 | 893 | 297 | 591 |
| **light** | 6235 | 14492 | 6144 | 7889 |
| **deep** | 254 | 813 | 661 | 141 |
| **rem** | 128 | 398 | 110 | 312 |

Sleep-time / deep % / REM % errors are mean absolute differences per night between the
method and the expert hypnogram, i.e. how far off the app's numbers would be.

## Sleep vs wake (what the app uses this model for)

The app uses the model only to decide asleep vs awake (3-epoch smoothed wake
probability > 0.4); the rules then split sleep into light / deep / REM.

| Method | Accuracy | Cohen's κ | Wake epochs found | Sleep epochs found | Sleep-time error |
|---|---|---|---|---|---|
| rules | 79.8% | 0.00 | 13.1% | 86.9% | 36 min |
| model | 87.4% | 0.33 | 43.3% | 92.1% | 19 min |
