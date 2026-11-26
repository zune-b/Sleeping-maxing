# Research: how sound-based sleep trackers work

Notes from looking at how phone sleep trackers score sleep from sound, and the
decisions they led to in this project.

## 1. What the commercial apps do

There are two different ways a phone can "hear" you sleep.

| | Passive listening (microphone) | Active sonar (speaker + microphone) |
|---|---|---|
| Example | **Sleep Cycle** (its recommended mode) | **SleepScore** (ResMed / SleepScore Labs) |
| Signal | Sounds you make: breathing, snoring, rustling, coughs, talking | An inaudible tone from the speaker; its echo shifts as your chest and body move |
| Sees | Movement *that makes noise*, snoring, breathing rhythm when audible | Breathing and body movement directly, even when silent |
| Public detail | "Patented sound analysis" picks up breathing, movement and snoring, and detects the switch between deep and light sleep. No algorithm published. | Built on University of Washington research (ApneaApp) licensed by ResMed; validated against polysomnography per the company. |

Neither app publishes its algorithm, so "reverse engineering" here means
rebuilding the same *kind* of pipeline from what is known publicly plus the
research literature, not copying proprietary code.

This project uses **passive listening**, like Sleep Cycle: it needs no special
audio routing, works in a web page, and also works on a plain overnight
recording (e.g. Voice Memos). Sonar is a possible future upgrade (see §6).

## 2. What the research says is possible from sound

- **End-to-end sleep staging from smartphone audio** (Hong et al., *Nature and
  Science of Sleep*, 2022): a deep model on raw audio from a phone ~1 m from
  the head, trained on lab sleep studies (polysomnography, PSG). It
  outperformed earlier work that used high-quality microphones.
- **At home** (follow-up, *JMIR* 2023): 76.2% accuracy for 3 classes
  (wake 63.4%, REM 64.9%, non-REM 83.6%), up from 69.2% before adapting it to
  noisy home recordings.
- **Sleep apnea from a phone's microphone** (*Sleep and Breathing*, 2019):
  c-statistic 0.87 vs. PSG for detecting apnea, using an unmodified Galaxy S5.

Takeaways:
1. Sound carries real information about sleep: breathing regularity, snoring,
   movement.
2. Even the best models are ~70–76% accurate for wake / REM / non-REM. Telling
   deep from light, or picking out REM, is the weakest part. Any app claiming
   precise stages from sound alone is overselling.
3. Wake vs. sleep is the most reliable output, much like wrist actigraphy.

## 3. What a "sleep score" is made of

Oura publishes its score's contributors but not their weights: total sleep,
efficiency, restfulness, REM, deep, latency and timing. Its stated reference
points include efficiency ≥ 85% as good and > 20 min to fall asleep as a
penalty. A sleep-evaluation patent (USPTO 8,608,655) describes a linear
combination of efficiency, latency, wake count and movement, mapped to 0–100.

This project's score is in that spirit, with explicit weights:

| Part | Weight | 100 points when… |
|---|---|---|
| Duration | 30% | within −1 h / +1.5 h of your goal (default 8 h) |
| Efficiency | 20% | ≥ 92% of time in bed asleep (0 points at 65%) |
| Restfulness | 15% | few awakenings, little time awake, ≤ 10 movements/h |
| Time to fall asleep | 10% | ≤ 20 min (falls to 20 points at 60 min) |
| Deep sleep | 10% | ≥ 13% of sleep |
| Snoring | 10% | no snoring (0 points at 40% of sleep) |
| REM | 5% | 18–28% of sleep |

## 4. iPhone constraints (web app)

- `getUserMedia` needs **HTTPS**, hence the GitHub Pages deploy.
- WebKit bug reports say **Home Screen web apps lose the microphone** when
  backgrounded or when the screen locks, while a plain Safari tab fared better.
  This app therefore:
  - is meant to stay open in Safari, with the **Screen Wake Lock API** (Safari
    16.4+) keeping the screen on behind a black "night mode" UI;
  - detects stalls and ended tracks, re-requests the microphone, and marks the
    missing time as gaps instead of making it up;
  - autosaves every 30 s, so a reload can resume or score the partial night.
- Voice processing (echo cancellation, noise suppression, auto gain) is turned
  off. Auto gain in particular would flatten the quiet changes the analysis
  depends on.
- Alarm audio is played only *after* the microphone is released, so iOS sends
  it to the loudspeaker. The Audio Session API (`navigator.audioSession.type =
  'playback'`) lets it ring with the silent switch on, where supported.

## 5. The algorithm in this repo

`web/core/analyzer.js` (runs live, streaming):
1. **Frames** of ~43–64 ms → loudness (dBFS), energy in 50–350 / 350–1500 /
   1500–6000 Hz, and spectral flatness in 50–1000 Hz (tonality).
2. **Adaptive noise floor**: falls quickly to quieter levels and rises at most
   3 dB/min, so it follows a fan or heater turning on but not individual sounds.
3. **Events**: start at 6 dB over the floor, continue above 3 dB.
   - Short sounds (0.3–3.5 s) that **repeat with the breathing rhythm** (3+ in
     a row, every 1–9 s, steady spacing and loudness) are **breaths**, or
     **snores** if low-pitched (≥ 60% of energy below 350 Hz) and tonal.
     Tonal and noisy sounds have separate rhythm trackers, because a snorer's
     loud inhale and quiet exhale form two interleaved rhythms.
   - Faint short sounds during an ongoing rhythm are breaths too.
   - Everything else ≤ 10 s is **movement**; longer sounds are **noise**.
4. **Breathing regularity** every 30 s: autocorrelation of the breath-band
   loudness over the last 60 s, peak at 2–8 s lag (7.5–30 breaths/min).

`web/core/night.js` (after the night):
1. **Activity** per 30-s epoch from movement events.
2. **Sleep/wake** with a weighted window over neighbouring epochs, as in
   actigraphy (Cole–Kripke style), plus Webster-style rescoring. Snoring
   epochs count as asleep.
3. **Sleep onset** = first 10 minutes that are ≥ 90% asleep; **final wake** =
   last sleep epoch.
4. **Cycles**: starting from onset, the next boundary is the most active moment
   70–110 min later (people shift position between cycles), or 90 min if it
   was quiet.
5. **Stages** inside each cycle, using:
   - cycle phase (deep early in a cycle, REM late);
   - night position (deep fades and REM grows across the night);
   - quietness;
   - breathing regularity (regular → deep, irregular → REM);
   - snoring (rare in REM);

   followed by a 5-epoch mode filter.

### Validation so far

Only on **synthetic audio** (`test/synth.js`): a modeled bedroom with breathing,
snoring, movement and passing cars, generated from a known "true" hypnogram.
On a 7.5 h synthetic night: **97% sleep/wake agreement, 82% stage agreement**,
snoring 18.8% detected vs. 19% true. The synthetic sounds follow the same
assumptions as the detector, so this shows the pipeline works as designed, not
that it matches PSG. Real-world accuracy will be lower, closer to the 70–76%
the research reports for wake/REM/non-REM at best.

## 6. Ideas not built yet

- **Sonar mode** (SleepScore-style): play an 18–20 kHz chirp and track the
  echo's phase to see silent breathing and movement.
- **Snore clips**: keep a few seconds of audio around the loudest snores (opt-in).
- **Personal calibration**: learn each user's normal movement level and
  breathing loudness over the first nights.
- **A learned model**: if you ever wear a validated tracker alongside, its
  stages could train a small classifier on this app's 30-s features.

## Sources

- Sleep Cycle, "The technology that powers Sleep Cycle": https://www.sleepcycle.com/features/the-technology-that-powers-sleep-cycle/
- Sleep Cycle, sleep tracking: https://sleepcycle.com/features/sleep-tracking
- MobiHealthNews, SleepScore app uses sound waves: https://www.mobihealthnews.com/news/sleepscores-new-app-monitors-sleep-quality-using-soundwaves
- UW CoMotion, SleepScore inspired by ApneaApp research: https://comotion.uw.edu/press_release/non-contact-sleep-tracking-mobile-app-sleepscore-inspired-in-part-by-apneaapp-research-performed-by-university-of-washington-researchers
- SleepScore CEO interview: https://medium.com/quantified-self-dublin/the-worlds-most-advanced-standalone-sleep-tracking-app-interview-with-ceo-820a427cf497
- End-to-end sleep staging using nocturnal sounds from microphone chips (2022): https://pmc.ncbi.nlm.nih.gov/articles/PMC9241996 · https://www.pubmed.gov/35783665/
- Home sound-based sleep staging (JMIR 2023): https://jmir.org/2023/1/e46216/PDF
- Smartphone acoustic apnea detection (Sleep and Breathing 2019, via CDC Stacks): https://stacks.cdc.gov/view/cdc/78739
- Oura sleep score contributors: https://support.ouraring.com/hc/en-us/articles/360057792293 · https://ouraring.com/blog/sleep-score/
- Sleep evaluation device patent (US 8,608,655): https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8608655
- WebKit bug: home-screen web app loses mic in background: https://bugs.webkit.org/show_bug.cgi?id=236509
- WebKit bug: non-Safari browsers kill audio in background: https://bugs.webkit.org/show_bug.cgi?id=239602
- Apple forums: WKWebView mic muted in background: https://developer.apple.com/forums/thread/689182
