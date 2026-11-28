# Training a sleep-stage model

The app scores sleep with hand-written rules by default. This folder trains a
**machine-learning sleep stager** on real nights where experts scored the sleep
stages from a full lab sleep study (polysomnography, PSG), while a microphone
recorded the same night. The trained model ships as `web/models/stager.json`;
the web app and CLI use it automatically when it exists.

```
night audio ──▶ SoundAnalyzer ──▶ features.js ──▶ LightGBM trees ──▶ HMM ──▶ wake / light / deep / REM
(web/core/analyzer.js)            (40+ per 30-s epoch)  (stage probabilities)  (smooths the sequence)
```

The same JavaScript code computes features for training and in the app, so the
model never sees inputs computed differently from what it was trained on.

## Data you can pull

| Dataset | What's in it | Fit | Where |
|---|---|---|---|
| **Tao et al. 2025** "A multimodal dataset for training deep learning models aimed at detecting and analyzing sleep apnea" (*Scientific Data* 12:1263) | ~48–50 patients, ~7 h each. **Smartphone on the bedside table** + 2 voice recorders, synchronized PSG with expert sleep stages, SpO₂, heart rate. CC BY 4.0. | **Best**: real phone audio, like this app | [Science Data Bank, DOI 10.57760/sciencedb.19070](https://doi.org/10.57760/sciencedb.19070) |
| **PSG-Audio** (Korompili et al. 2021, *Scientific Data*) | 212 patients. Ambient + tracheal microphones (48 kHz) with full PSG; RML annotations by the Sismanoglio hospital team (Athens). | Good: more nights, but a studio mic, not a phone | [Science Data Bank, DOI 10.57760/sciencedb.00345](https://doi.org/10.57760/sciencedb.00345) |

Both cohorts are people referred for **sleep apnea** testing, so they snore
and wake more than average and have less deep sleep. A model trained on them is
a much better starting point than rules, but it should still be checked on
healthy sleepers.

## The shipped model (web/models/stager.json)

Trained on 78 PSG-Audio nights (347 h, CC BY 4.0, downloaded from the Hugging
Face mirror with `node ml/datasets/psgaudio.js --limit 80 --jobs 3`), then:

    python3 ml/train.py ml/work/psgaudio --name "Sleep/wake model (PSG-Audio)" \
        --use wake --rounds 60 --out web/models/stager.json --report ml/reports/stager.md

Night-wise cross-validation ([report](reports/stager.md)) showed that audio alone
separates **asleep vs awake** well (sleep-time error 19 min vs 36 min for the
rules, wake κ 0.33 vs 0.00), but light / deep / REM poorly (κ ≈ 0.1): these
patients have little deep sleep and REM (4% and 2% of epochs), so there is little
to learn from. So the app uses the model only for sleep vs wake (`use: "wake"`),
and the rules split sleep into stages. Retrain with `--use stages` once phone
recordings of healthier sleepers (e.g. Tao 2025) are available.

## Sound classifier (web/models/sounds.json)

Every second, the analyzer reduces the sound to a fingerprint (web/core/sounds.js:
16 band levels, loudness above the floor, tonality, how fast it changes, the last
few seconds' rhythm) and a small tree model labels it snore / cough / talk /
breath / other. Only the per-epoch seconds of each kind are stored.

    pip install pyarrow soundfile
    # ESC-50 (ashraq/esc50 mirror, CC BY-NC 3.0) and MINDS-14 speech (PolyAI/minds14, CC BY 4.0)
    #   -> ml/data/esc50/*.parquet, ml/data/speech/minds14-*.parquet
    python3 -I ml/datasets/extract_clips.py ml/data/esc50/*.parquet ml/data/speech/minds14-*.parquet \
        --max-per-file 60 --out ml/data/clips
    node ml/sounds.js ml/data/clips --out ml/work/sounds.json
    node ml/datasets/psgaudio.js --sounds --limit 24 --jobs 3   # real snoring, marked by the sleep lab
    python3 ml/train_sounds.py ml/work/sounds.json --psg ml/work/psgsounds \
        --out web/models/sounds.json --report ml/reports/sounds.md

Results: [reports/sounds.md](reports/sounds.md). ESC-50 is non-commercial only:
retrain without it before any commercial use.

Not usable here: Sleep-EDF / MESA / SHHS (no audio); the Korean smartphone-audio
studies (Hong et al. 2022/2023; data not public); AudioSet snoring (YouTube clips,
no sleep stages).

## Quick start with the smartphone dataset (Tao 2025)

Science Data Bank lets anyone browse the files, but **downloading needs a free
account** (anonymous downloads get "Forbidden"). The full dataset is 57 GB; only
two files per patient are needed (~17 GB for all 50):

1. Create an account at https://www.scidb.cn and open
   https://doi.org/10.57760/sciencedb.19070 (latest version, folder `Data`).
2. For each patient folder `01`…`50`, download `NN_phone.wav` and
   `NN_sleep_stage.csv` into `ml/data/tao/NN/`.
3. Run:
   ```sh
   node ml/datasets/tao2025.js ml/data/tao
   node ml/prepare.js manifest ml/data/tao/manifest.jsonl --out ml/work/tao --jobs 4
   pip install lightgbm scikit-learn numpy
   python3 ml/train.py ml/work/tao --name "Sleep stager (Tao 2025)" \
       --out web/models/stager.json --report ml/reports/stager.md
   ```
4. Read `ml/reports/stager.md`. Ship the model (commit `web/models/stager.json`)
   only if it beats the rules there.

## Steps (any dataset)

1. **Download** a dataset into `ml/data/<name>/` (see the dataset pages above).
2. **Convert labels** to one CSV per night: `start_sec,stage` rows with stages
   `W, N1, N2, N3, R` (N1+N2 become "light", N3 "deep"). Write a manifest, one JSON
   object per night:
   ```json
   {"id": "tao-01", "audio": "ml/data/tao/01/phone.wav", "labels": "ml/data/tao/01/stages.csv", "offsetSec": 0, "source": "tao2025"}
   ```
   `offsetSec` is how many seconds after the labels' time zero the audio starts.
3. **Prepare** (runs the app's analyzer on every night):
   ```sh
   node ml/prepare.js manifest ml/data/tao/manifest.jsonl --out ml/work/tao --jobs 4
   ```
4. **Train and validate** (night-wise cross-validation, compared with the rules):
   ```sh
   pip install lightgbm scikit-learn numpy
   python3 ml/train.py ml/work/tao --name "Sleep stager (Tao 2025)" \
       --out web/models/stager.json --report ml/reports/stager.md
   ```
5. `npm test` checks that the browser's inference matches Python's on stored samples.

## Testing the pipeline without real data

```sh
node ml/prepare.js synth --nights 32 --out ml/work/synth --jobs 4
python3 ml/train.py ml/work/synth --name "Synthetic smoke test" --out ml/work/synth-model.json
```

Synthetic nights come from `test/synth.js`, which is built on the same
assumptions as the detector, so their scores say nothing about real accuracy
(on 24 synthetic nights: model 98.5% vs. rules 76.9%, because each synthetic
stage has its own audio signature). Models trained on them are marked
`synthetic` and the app refuses to use them.

What the smoke test did catch: normalizing features against the night's
*median* made awake time look like REM on recordings that are short or mostly
awake/snoring. Features are now relative to the night's quiet baseline (10th
percentile), and `--rules` on the CLI lets you compare against the built-in
stager on any recording.
