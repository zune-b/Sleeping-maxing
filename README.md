# Sleeping-maxing

A sound-based sleep tracker. Leave your iPhone by the pillow, and it listens
through the night and gives you a **sleep score (0–100)**, a **hypnogram**
(awake / REM / light / deep), snoring time, awakenings and tips. This is the
same idea as Sleep Cycle's microphone mode, rebuilt from public research.

- **Private by design.** Audio is reduced to a few numbers every ~50 ms on
  your phone and then discarded. Nothing is recorded or uploaded.
- **No App Store needed.** It is a web page that runs in Safari.
- **Also works offline.** Record a Voice Memo overnight and score it with a
  command-line tool.

See [`docs/RESEARCH.md`](docs/RESEARCH.md) for how commercial trackers do it,
what the research says, and exactly how this one works.

> Not a medical device. Sound-only sleep staging is approximate: research
> models reach ~70–76% agreement with lab sleep studies for wake / REM /
> non-REM. Use the stages as trends.

## Use it on your iPhone

The microphone only works over HTTPS, so host the `web/` folder somewhere
secure. GitHub Pages is free and already set up in this repo:

1. On GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. Push to `main` (or run the **Deploy web app** workflow manually from the
   Actions tab). The workflow prints the URL, e.g.
   `https://<you>.github.io/Sleeping-maxing/`.
3. Open that URL **in Safari** on your iPhone and tap **Start sleeping**, then
   allow the microphone.

Each night:
- Plug the phone in. Lay it next to your pillow, within arm's reach, with the
  bottom edge (where the mic is) toward you.
- Keep the page open. The screen stays on but goes black; tap it to show the
  clock. If the app says the screen may auto-lock, set
  *Settings → Display & Brightness → Auto-Lock → Never* for the night.
- Use the Safari tab, not "Add to Home Screen": iOS cuts the mic for
  home-screen web apps when the screen locks.
- In the morning, **hold** the stop button for a second.

Optional **smart alarm**: pick a wake-up time and window (e.g. 6:30–7:00). It
rings the first time you stir in light sleep inside the window, or at the
deadline. Keep a backup alarm until you trust it.

If the page reloads or crashes mid-night, reopening it offers to **keep
recording** or **score what was saved**. Progress is saved every 30 s.

## Score an overnight recording (command line)

Needs Node 18+ and `ffmpeg`.

```sh
node cli/analyze.js night.m4a --json night.json
# options: --start 2026-11-26T23:10  (if the file has no creation time)
#          --target 7.5              (sleep goal in hours)
```

It prints a report with an ASCII hypnogram. **Import** `night.json` on the
web app's home screen to see the full charts.

## Machine-learning sleep stager

Sleep Cycle's edge is a model trained on lots of labeled nights. `ml/` is the
pipeline to do the same with open data: it runs the app's own analyzer on
nights where experts scored the stages from a lab sleep study, trains
gradient-boosted trees plus an HMM, validates night by night against those
expert labels and the built-in rules, and exports `web/models/stager.json`.
The app and CLI then use the model automatically. See [`ml/README.md`](ml/README.md)
for the datasets (a 2025 smartphone-audio + PSG set and PSG-Audio) and commands.

## Run locally / develop

```sh
npm test                 # unit + end-to-end tests on synthetic nights (~30 s)
node scripts/serve.js    # http://localhost:8080 (mic works on localhost)
```

No dependencies to install.

```
web/
  core/analyzer.js   streaming audio → events (movement, breath, snore, noise) + 30-s epochs
  core/night.js      epochs → sleep/wake, cycles, stages, metrics, score, insights
  core/features.js   per-epoch model features (shared by training and the app)
  core/model.js      runs a trained model: boosted trees + HMM smoothing
  core/fft.js        small FFT
  recorder.js        mic capture, wake lock, interruption recovery, alarm chime
  app.js, charts.js, store.js, index.html, style.css   the iPhone UI
cli/analyze.js       score an audio file via ffmpeg
ml/                  dataset prep (prepare.js) and training (train.py)
test/synth.js        synthetic bedroom audio with a known true hypnogram
docs/RESEARCH.md     research notes and sources
```

## How the score is built

| Part | Weight |
|---|---|
| Duration vs. your goal | 30% |
| Efficiency (asleep ÷ in bed) | 20% |
| Restfulness (awakenings, movement) | 15% |
| Time to fall asleep | 10% |
| Deep sleep share | 10% |
| Snoring | 10% |
| REM share | 5% |

Nights are stored as compact logs (no audio). Scores are recomputed when you
open a night, so improvements to the algorithm apply to past nights as well.
