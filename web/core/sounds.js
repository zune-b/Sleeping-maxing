// One-second "sound fingerprints" and the sound classifier that reads them.
//
// The analyzer hands every frame's power spectrum to a SecondFingerprint. Once
// a second of audio has gone by, it reduces those frames to a fixed list of
// numbers describing the sound's shape (not the audio itself): how loud it was
// above the room's background, how its energy spreads over 16 frequency bands,
// how tonal it was and how fast it changed. A small tree model trained by
// ml/train_sounds.py turns that into snore / cough / talk / breath / other.
//
// Every number is relative (to the room's noise floor, or to the sound's own
// total energy), so the phone's microphone gain and the bedroom don't matter.

import { predictProba } from './gbdt.js';

export const SOUND_VERSION = 2;
export const SOUND_CLASSES = ['quiet', 'breath', 'snore', 'cough', 'talk', 'other'];

const N_BANDS = 16;
const F_LO = 60;
const F_HI = 7000;
const ACTIVE_DB = 6; // same as the analyzer's event threshold

export const SOUND_FEATURES = [
  ...Array.from({ length: N_BANDS }, (_, i) => `band${i}`), // band level minus mean band level, dB
  'exMean', 'exMax', 'exSd', 'active', // dB above the noise floor, share of frames > 6 dB
  'flatLow', 'flatAll', // spectral flatness 50-1000 Hz and over all bands
  'centroid', 'centroidSd', // log2(Hz)
  'flux', // mean frame-to-frame change of the band profile, dB
  'lowSd', 'midSd', 'highSd', // frame-to-frame spread of low / mid / high band level, dB
  'prevEx', 'prev2Ex', 'prev3Ex', // previous seconds' mean excess (rhythm, onsets)
  'peak', // strongest band standing out from its neighbours, dB (harmonics, voices)
  'lowShare', // share of energy below ~500 Hz
  'ctxActive', 'ctxExSd', 'prevCent', // previous 6 s: how busy, how much loudness swings; last centroid
];

const db = (p) => 10 * Math.log10(p + 1e-20);

export class SecondFingerprint {
  /**
   * @param {number} sampleRate
   * @param {number} frameSize FFT size used by the analyzer
   * @param {(fp: number[], sec: {t: number, active: number}) => void} onSecond
   */
  constructor(sampleRate, frameSize, onSecond) {
    this.frameSec = frameSize / sampleRate;
    this.onSecond = onSecond;
    const binHz = sampleRate / frameSize;
    const hi = Math.min(F_HI, sampleRate * 0.45);
    // Log-spaced band edges in FFT bins; every band gets at least one bin.
    this.edges = [];
    for (let i = 0; i <= N_BANDS; i++) {
      const hz = F_LO * (hi / F_LO) ** (i / N_BANDS);
      this.edges.push(Math.max(1, Math.round(hz / binHz)));
    }
    for (let i = 1; i <= N_BANDS; i++) this.edges[i] = Math.max(this.edges[i], this.edges[i - 1] + 1);
    this.centers = Array.from({ length: N_BANDS }, (_, i) => Math.log2(F_LO * (hi / F_LO) ** ((i + 0.5) / N_BANDS)));
    this.lowBins = [Math.max(1, Math.round(50 / binHz)), Math.round(1000 / binHz)];
    this.prev = [0, 0, 0];
    this.hist = []; // previous seconds: { ex, active, cent }
    this.lowBands = this.edges.findIndex((e) => e * binHz >= 500);
    this._reset(0);
  }

  _reset(t) {
    this.t0 = t;
    this.n = 0;
    this.band = new Float64Array(N_BANDS);
    this.ex = [];
    this.flatLow = 0;
    this.flatAll = 0;
    this.cent = [];
    this.flux = 0;
    this.lastProf = null;
    this.lmh = [[], [], []];
  }

  /** One analyzer frame: power spectrum, dB above floor, time (s) at frame start. */
  push(p, excess, t) {
    if (this.n === 0) this.t0 = t;
    const bp = new Float64Array(N_BANDS);
    let tot = 0;
    for (let b = 0; b < N_BANDS; b++) {
      let s = 0;
      for (let k = this.edges[b]; k < this.edges[b + 1]; k++) s += p[k];
      bp[b] = s / (this.edges[b + 1] - this.edges[b]);
      this.band[b] += bp[b];
      tot += bp[b];
    }
    // Band profile in dB relative to its own mean (shape only).
    const prof = Array.from(bp, (v) => db(v));
    const m = prof.reduce((a, v) => a + v, 0) / N_BANDS;
    for (let b = 0; b < N_BANDS; b++) prof[b] -= m;
    if (this.lastProf) {
      let d = 0;
      for (let b = 0; b < N_BANDS; b++) d += Math.abs(prof[b] - this.lastProf[b]);
      this.flux += d / N_BANDS;
    }
    this.lastProf = prof;

    let cs = 0;
    for (let b = 0; b < N_BANDS; b++) cs += bp[b] * this.centers[b];
    this.cent.push(cs / (tot + 1e-20));

    let lg = 0, ln = 0;
    const [f0, f1] = this.lowBins;
    for (let k = f0; k <= f1; k++) { lg += Math.log(p[k] + 1e-20); ln += p[k]; }
    const nb = f1 - f0 + 1;
    this.flatLow += Math.exp(lg / nb) / (ln / nb + 1e-20);
    let lga = 0;
    for (let b = 0; b < N_BANDS; b++) lga += Math.log(bp[b] + 1e-20);
    this.flatAll += Math.exp(lga / N_BANDS) / (tot / N_BANDS + 1e-20);

    const third = N_BANDS / 4;
    this.lmh[0].push(db(bp.slice(0, third).reduce((a, v) => a + v, 0)));
    this.lmh[1].push(db(bp.slice(third, 2 * third + 2).reduce((a, v) => a + v, 0)));
    this.lmh[2].push(db(bp.slice(2 * third + 2).reduce((a, v) => a + v, 0)));
    this.ex.push(excess);
    this.n++;
    if (this.n * this.frameSec >= 1) this._emit();
  }

  /** Drop a partial second (e.g. after a microphone gap). */
  reset() {
    this._reset(0);
    this.prev = [0, 0, 0];
    this.hist = [];
  }

  _emit() {
    const n = this.n;
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const sd = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) * (v - m)))); };
    const prof = Array.from(this.band, (v) => db(v / n));
    const pm = mean(prof);
    const exMean = mean(this.ex);
    const fp = [
      ...prof.map((v) => v - pm),
      exMean,
      Math.max(...this.ex),
      sd(this.ex),
      this.ex.filter((e) => e > ACTIVE_DB).length / n,
      this.flatLow / n,
      this.flatAll / n,
      mean(this.cent),
      sd(this.cent),
      n > 1 ? this.flux / (n - 1) : 0,
      sd(this.lmh[0]),
      sd(this.lmh[1]),
      sd(this.lmh[2]),
      ...this.prev,
    ];
    let peak = -Infinity;
    for (let b = 1; b < N_BANDS - 1; b++) peak = Math.max(peak, prof[b] - (prof[b - 1] + prof[b + 1]) / 2);
    const lin = Array.from(this.band);
    const lowEnd = Math.max(1, this.lowBands);
    const share = lin.slice(0, lowEnd).reduce((a, v) => a + v, 0) / (lin.reduce((a, v) => a + v, 0) + 1e-20);
    const h = this.hist;
    fp.push(
      peak,
      share,
      h.length ? mean(h.map((x) => x.active)) : 0,
      h.length > 1 ? sd(h.map((x) => x.ex)) : 0,
      h.length ? h[h.length - 1].cent : fp[N_BANDS + 6],
    );
    const sec = { t: this.t0, active: fp[N_BANDS + 3] };
    this.prev = [exMean, this.prev[0], this.prev[1]];
    h.push({ ex: exMean, active: sec.active, cent: fp[N_BANDS + 6] });
    if (h.length > 6) h.shift();
    this._reset(0);
    this.onSecond(fp, sec);
  }
}

/** Class name for one fingerprint. Seconds with nothing above the floor are 'quiet'. */
export function classifySecond(model, fp, active) {
  if (active < 0.15) return 'quiet';
  const p = predictProba(model, fp);
  let best = 0;
  for (let c = 1; c < p.length; c++) if (p[c] > p[best]) best = c;
  return model.classes[best];
}
