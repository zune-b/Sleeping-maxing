// Streaming sound analyzer: raw microphone samples in, a compact night log out.
//
// Nothing here keeps audio. Each ~50 ms frame is reduced to a handful of
// numbers (loudness, band energies, spectral flatness), and those are reduced
// again to sound *events* (movement, snoring, noise) and 30-second *epochs*.
// The night log is what gets stored and later scored by night.js.

import { powerSpectrum } from './fft.js';
import { SecondFingerprint, classifySecond } from './sounds.js';

export const EPOCH_SEC = 30;

// Frequency bands (Hz). Snoring energy sits mostly in LOW, breathing and
// bedding rustle in MID/HIGH.
const BANDS = {
  low: [50, 350],
  mid: [350, 1500],
  high: [1500, 6000],
};
const BREATH_BAND = [250, 4000];
// Tonality is judged only where snoring lives. Over a wide band, any
// low-pitched noise (like breathing) looks "tonal" just because its energy is
// lopsided; within 50-1000 Hz, noise stays flat while a snore's harmonics don't.
const TONAL_BAND = [50, 1000];

// Event detection thresholds, in dB above the adaptive noise floor.
const START_DB = 6;
const CONTINUE_DB = 3;
const MAX_GAP_SEC = 0.35;
const MIN_EVENT_SEC = 0.12;

// Rhythmic sounds (breaths, snores): 0.3-3.5 s long, one every 1-9 s,
// 3 in a row confirms the rhythm.
const RHYTHM_MIN_SEC = 0.3;
const RHYTHM_MAX_SEC = 3.5;
const RHYTHM_MIN_INTERVAL = 1.0;
const RHYTHM_MAX_INTERVAL = 9;
const RHYTHM_CONFIRM = 3;
// Short sounds fainter than this (dB over floor) during an ongoing breathing
// rhythm are treated as breaths, not movement.
const FAINT_DB = 9;
// A snore is a rhythmic sound that is low-pitched and tonal (harmonic).
const SNORE_MIN_LOWFRAC = 0.6;
const SNORE_MAX_FLATNESS = 0.25;

const MOVEMENT_MAX_SEC = 10;

// Body movement on bedding is a broadband rustle. Sounds with nearly all their
// energy in the bass (building rumble, ventilation, traffic, doors elsewhere)
// are not movement, unless they're loud enough to be a thump on the bed.
// Learned from a real night: ~90% of "movements" were bass-only room noise.
const MOVE_MAX_LOWFRAC = 0.85;
const THUMP_DB = 25;

/**
 * Final kind of an event. Applied when analyzing, so nights recorded with
 * older versions get the same classification.
 */
export function eventKind(ev) {
  if (ev.type === 'movement' && ev.lowFrac >= MOVE_MAX_LOWFRAC && ev.peak < THUMP_DB) return 'sound';
  return ev.type;
}

// Breathing envelope: 5 Hz samples, 60 s analysis window.
const ENV_HZ = 5;
const ENV_WINDOW = 60 * ENV_HZ;

function floorPow2(x) {
  return 2 ** Math.floor(Math.log2(x));
}

function toDb(p) {
  return 10 * Math.log10(p + 1e-12);
}

export class SoundAnalyzer {
  /**
   * @param {object} opts
   * @param {number} opts.sampleRate
   * @param {number} [opts.startTime] wall-clock ms of the first sample
   * @param {(e: object) => void} [opts.onEvent] called when an event ends
   * @param {(ep: object, i: number) => void} [opts.onEpoch] called when an epoch closes
   * @param {object} [opts.soundModel] sound classifier (ml/train_sounds.py); adds
   *   seconds of snoring / coughing / talking / breathing / other sound to each epoch
   * @param {(fp: number[], sec: object, cls: string|null) => void} [opts.onSecond]
   *   every second's sound fingerprint (used to build training data)
   */
  constructor({ sampleRate, startTime = Date.now(), onEvent, onEpoch, soundModel, onSecond } = {}) {
    if (!sampleRate) throw new Error('sampleRate is required');
    this.sampleRate = sampleRate;
    this.start = startTime;
    this.onEvent = onEvent || (() => {});
    this.onEpoch = onEpoch || (() => {});

    this.frameSize = floorPow2(sampleRate * 0.064); // 1024 @16k, 2048 @44.1/48k
    this.frameSec = this.frameSize / sampleRate;
    this.buf = new Float32Array(this.frameSize);
    this.bufLen = 0;
    this.spec = new Float64Array(this.frameSize / 2 + 1);

    const binHz = sampleRate / this.frameSize;
    const nyq = sampleRate / 2;
    const bin = (hz) => Math.max(1, Math.min(this.frameSize / 2, Math.round(Math.min(hz, nyq) / binHz)));
    this.bandBins = Object.fromEntries(
      Object.entries(BANDS).map(([k, [lo, hi]]) => [k, [bin(lo), bin(hi)]]),
    );
    this.breathBins = [bin(BREATH_BAND[0]), bin(BREATH_BAND[1])];
    this.flatBins = [bin(TONAL_BAND[0]), bin(TONAL_BAND[1])];

    this.t = 0; // seconds since start (sample clock, adjusted by resync)
    this.floor = null;
    this.bg = { low: 0, mid: 0, high: 0 };

    this.event = null;
    this.events = [];
    // Recent short sounds, checked for a breathing rhythm.
    this.chains = { tonal: [], noisy: [] };
    this.rhythms = { tonal: null, noisy: null };

    this.epochs = [];
    this.epochIndex = 0;
    this.ep = this._newEpochAcc();

    this.env = []; // breathing envelope (dB), rolling
    this.envAcc = 0;
    this.envN = 0;
    this.envT = 0;

    this.level = -100; // last frame dB, for live meters

    this.soundModel = soundModel || null;
    this.soundSec = { breath: 0, snore: 0, cough: 0, talk: 0, other: 0 };
    this.fp = soundModel || onSecond
      ? new SecondFingerprint(sampleRate, this.frameSize, (fp, sec) => {
        const cls = this.soundModel ? classifySecond(this.soundModel, fp, sec.active) : null;
        if (cls && cls !== 'quiet') {
          this.ep.snd[cls] = (this.ep.snd[cls] || 0) + 1;
          this.soundSec[cls]++;
        }
        if (onSecond) onSecond(fp, sec, cls);
      })
      : null;
  }

  _newEpochAcc() {
    return { pow: 0, max: -Infinity, floor: 0, n: 0, dbs: [], low: 0, mid: 0, high: 0, flat: 0, snd: {} };
  }

  /** Feed mono samples in [-1, 1]. */
  push(samples) {
    let i = 0;
    while (i < samples.length) {
      const take = Math.min(samples.length - i, this.frameSize - this.bufLen);
      this.buf.set(samples.subarray(i, i + take), this.bufLen);
      this.bufLen += take;
      i += take;
      if (this.bufLen === this.frameSize) {
        this._frame(this.buf);
        this.bufLen = 0;
      }
    }
  }

  /**
   * Re-align the sample clock with the wall clock, e.g. after the microphone
   * was interrupted. Epochs with no audio are kept and marked as gaps.
   */
  resync(nowMs = Date.now()) {
    const target = (nowMs - this.start) / 1000;
    if (target - this.t > 2) {
      this._endEvent(true);
      this.t = target;
      this._advanceEpochs();
      this.env = [];
      this.envN = 0;
      this.envAcc = 0;
      if (this.fp) this.fp.reset();
    }
  }

  _frame(frame) {
    let ss = 0;
    for (let i = 0; i < frame.length; i++) ss += frame[i] * frame[i];
    const db = toDb(ss / frame.length);
    this.level = db;

    const p = powerSpectrum(frame, this.spec);
    const band = (lo, hi) => {
      let s = 0;
      for (let k = lo; k <= hi; k++) s += p[k];
      return s;
    };
    const bands = {
      low: band(...this.bandBins.low),
      mid: band(...this.bandBins.mid),
      high: band(...this.bandBins.high),
    };
    const breath = band(...this.breathBins);

    let logSum = 0;
    let linSum = 0;
    const [f0, f1] = this.flatBins;
    for (let k = f0; k <= f1; k++) {
      logSum += Math.log(p[k] + 1e-20);
      linSum += p[k];
    }
    const nb = f1 - f0 + 1;
    const flatness = Math.exp(logSum / nb) / (linSum / nb + 1e-20);

    this._updateFloor(db);
    const excess = this.floor === null ? 0 : db - this.floor;
    this._detect(excess, db, bands, flatness);
    if (this.fp) this.fp.push(p, excess, this.t);

    if (!this.event) {
      const a = Math.min(1, this.frameSec / 10);
      for (const k of Object.keys(bands)) this.bg[k] += (bands[k] - this.bg[k]) * a;
    }

    this._envelope(breath);

    const ep = this.ep;
    ep.pow += ss / frame.length;
    ep.max = Math.max(ep.max, db);
    ep.floor += this.floor ?? db;
    ep.dbs.push(db);
    ep.low += bands.low;
    ep.mid += bands.mid;
    ep.high += bands.high;
    ep.flat += flatness;
    ep.n++;

    this.t += this.frameSec;
    this._advanceEpochs();
  }

  _updateFloor(db) {
    if (db < -100) return; // digital silence (mic warming up), not a real floor
    if (this.floor === null) {
      this.floor = db;
      return;
    }
    const dt = this.frameSec;
    if (this.t < 10) {
      // Warm-up: track the level closely so the floor starts out right.
      if (db < this.floor) this.floor = db;
      else this.floor += (db - this.floor) * Math.min(1, dt / 2);
      return;
    }
    if (db < this.floor) {
      this.floor += (db - this.floor) * Math.min(1, dt / 2); // falls in ~2 s
    } else {
      this.floor += Math.min(db - this.floor, 3) * (dt / 60); // rises ≤3 dB/min
    }
  }

  _detect(excess, db, bands, flatness) {
    const t = this.t;
    if (this.event) {
      const e = this.event;
      if (excess > CONTINUE_DB) {
        e.last = t;
        e.peak = Math.max(e.peak, excess);
        e.n++;
        e.low += bands.low;
        e.mid += bands.mid;
        e.high += bands.high;
        e.flat += flatness;
      } else if (t - e.last > MAX_GAP_SEC) {
        this._endEvent(false);
      }
    } else if (excess > START_DB) {
      this.event = {
        start: t, last: t, peak: excess, n: 1,
        low: bands.low, mid: bands.mid, high: bands.high, flat: flatness,
      };
    }
  }

  _endEvent(forced) {
    const e = this.event;
    if (!e) return;
    this.event = null;
    const dur = e.last - e.start + this.frameSec;
    if (dur < MIN_EVENT_SEC && !forced) return;

    const low = Math.max(e.low / e.n - this.bg.low, 0);
    const mid = Math.max(e.mid / e.n - this.bg.mid, 0);
    const high = Math.max(e.high / e.n - this.bg.high, 0);
    const lowFrac = low / (low + mid + high + 1e-20);
    const flat = e.flat / e.n;

    const ev = {
      t: round(e.start, 2),
      dur: round(dur, 2),
      peak: round(e.peak, 1),
      lowFrac: round(lowFrac, 2),
      flat: round(flat, 2),
      type: 'movement',
    };

    const tonal = lowFrac >= SNORE_MIN_LOWFRAC && flat <= SNORE_MAX_FLATNESS;
    if (dur > MOVEMENT_MAX_SEC) {
      ev.type = 'noise';
      this.chains = { tonal: [], noisy: [] };
    } else if (dur >= RHYTHM_MIN_SEC && dur <= RHYTHM_MAX_SEC) {
      ev.type = tonal ? 'sound' : 'movement';
      this._rhythmCandidate(ev, tonal ? 'tonal' : 'noisy');
    }
    ev.type = eventKind(ev);
    this.events.push(ev);
    this.onEvent(ev);
  }

  /**
   * Breaths and snores repeat with the breathing rhythm; body movements don't.
   * Short sounds that arrive at a steady pace (similar spacing, similar
   * loudness) for 3+ in a row are re-labeled: tonal & low-pitched -> snore,
   * noisy -> breath. Tonal and noisy sounds are tracked separately, because a
   * snorer's loud inhale and quiet exhale form two interleaved rhythms. A much
   * louder sound on top of a rhythm stays a movement without breaking it.
   */
  _rhythmCandidate(ev, kind) {
    const chain = this.chains[kind];
    const label = kind === 'tonal' ? 'snore' : 'breath';
    const last = chain[chain.length - 1];
    if (last) {
      const gap = ev.t - last.t;
      const prevGap = chain.length >= 2 ? last.t - chain[chain.length - 2].t : null;
      const medPeak = median(chain.map((c) => c.peak));
      if (chain.length >= RHYTHM_CONFIRM && ev.peak > medPeak + 8) return; // movement over breathing
      const steady =
        gap >= RHYTHM_MIN_INTERVAL && gap <= RHYTHM_MAX_INTERVAL &&
        (prevGap === null || (gap / prevGap > 0.5 && gap / prevGap < 2)) &&
        Math.abs(ev.peak - medPeak) <= 6;
      if (!steady) chain.length = 0;
    }
    chain.push(ev);
    if (chain.length > 8) chain.shift();
    const rhythm = this.rhythms[kind];
    if (chain.length >= RHYTHM_CONFIRM) {
      for (const c of chain) c.type = label;
      this.rhythms[kind] = { lastT: ev.t, medPeak: median(chain.map((c) => c.peak)) };
    } else if (rhythm && ev.t - rhythm.lastT < 12 && Math.abs(ev.peak - rhythm.medPeak) <= 6) {
      // The rhythm just stumbled (an irregular breath); keep labeling it.
      ev.type = label;
      rhythm.lastT = ev.t;
    } else if (ev.type === 'movement' && ev.peak < FAINT_DB && this._rhythmActive(ev.t)) {
      // Faint, short and amid ongoing breathing/snoring: an uneven breath.
      ev.type = 'breath';
    }
  }

  _rhythmActive(t) {
    return Object.values(this.rhythms).some((r) => r && t - r.lastT < 12);
  }

  /** Breath events are numerous; fold old ones into a per-epoch count. */
  _pruneBreaths() {
    const cutoff = this.t - 40;
    let w = 0;
    for (let r = 0; r < this.events.length; r++) {
      const e = this.events[r];
      if (e.type === 'breath' && e.t < cutoff) {
        const ep = this.epochs[Math.floor(e.t / EPOCH_SEC)];
        if (ep && !ep.gap) ep.br = (ep.br || 0) + 1;
        continue;
      }
      this.events[w++] = e;
    }
    this.events.length = w;
  }

  _envelope(breathPow) {
    this.envAcc += breathPow;
    this.envN++;
    this.envT += this.frameSec;
    if (this.envT >= 1 / ENV_HZ) {
      this.env.push(toDb(this.envAcc / this.envN));
      if (this.env.length > ENV_WINDOW) this.env.shift();
      this.envAcc = 0;
      this.envN = 0;
      this.envT -= 1 / ENV_HZ;
    }
  }

  _advanceEpochs() {
    const idx = Math.floor(this.t / EPOCH_SEC);
    while (this.epochIndex < idx) {
      this._closeEpoch();
      this.epochIndex++;
      this.ep = this._newEpochAcc();
    }
  }

  _closeEpoch() {
    const ep = this.ep;
    const i = this.epochIndex;
    let out;
    if (ep.n === 0) {
      out = { gap: true };
    } else {
      const { reg, rate } = this._breathing(i);
      const dbs = ep.dbs.sort((a, b) => a - b);
      const pct = (q) => dbs[Math.min(dbs.length - 1, Math.floor(q * dbs.length))];
      out = {
        db: round(toDb(ep.pow / ep.n), 1),
        max: round(ep.max, 1),
        floor: round(ep.floor / ep.n, 1),
        reg,
        rate,
        // Extra per-epoch statistics, used as model features (see features.js).
        p10: round(pct(0.1), 1),
        p50: round(pct(0.5), 1),
        p90: round(pct(0.9), 1),
        lo: round(toDb(ep.low / ep.n), 1),
        mi: round(toDb(ep.mid / ep.n), 1),
        hi: round(toDb(ep.high / ep.n), 1),
        fl: round(ep.flat / ep.n, 3),
        es: this._envelopeSpread(),
      };
      if (this.soundModel) {
        // Seconds of each kind of sound, from the sound classifier.
        const s = ep.snd;
        Object.assign(out, { sn: s.snore || 0, co: s.cough || 0, tk: s.talk || 0, bt: s.breath || 0, ot: s.other || 0 });
      }
    }
    this.epochs[i] = out;
    this._pruneBreaths();
    this.onEpoch(out, i);
  }

  /** Spread (SD, dB) of the breath-band envelope over the last 30 s. */
  _envelopeSpread() {
    const x = this.env.slice(-EPOCH_SEC * ENV_HZ);
    if (x.length < 10) return null;
    let m = 0;
    for (const v of x) m += v;
    m /= x.length;
    let v2 = 0;
    for (const v of x) v2 += (v - m) * (v - m);
    return round(Math.sqrt(v2 / x.length), 2);
  }

  /**
   * Breathing regularity over the last 60 s: peak of the normalized
   * autocorrelation of the breath-band envelope at lags of 2-8 s
   * (7.5-30 breaths/min). Returns nulls when breathing isn't audible or the
   * window is dominated by movement.
   */
  _breathing(epochIdx) {
    const x = this.env;
    if (x.length < ENV_WINDOW * 0.75) return { reg: null, rate: null };

    const winStart = this.t - x.length / ENV_HZ;
    let moveSec = 0;
    for (let k = this.events.length - 1; k >= 0; k--) {
      const e = this.events[k];
      if (e.t + e.dur < winStart) break;
      const kind = eventKind(e);
      if (kind === 'movement' || kind === 'noise') moveSec += e.dur;
    }
    if (moveSec > 3) return { reg: null, rate: null };

    // Remove linear trend, clip large outliers (single loud sounds).
    const n = x.length;
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sx += i; sy += x[i]; sxx += i * i; sxy += i * x[i]; }
    const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    const icept = (sy - slope * sx) / n;
    const y = new Float64Array(n);
    let v = 0;
    for (let i = 0; i < n; i++) { y[i] = x[i] - (icept + slope * i); v += y[i] * y[i]; }
    const sd = Math.sqrt(v / n);
    if (sd < 0.25) return { reg: null, rate: null }; // envelope flat: nothing audible
    for (let i = 0; i < n; i++) y[i] = Math.max(-3 * sd, Math.min(3 * sd, y[i]));

    let v0 = 0;
    for (let i = 0; i < n; i++) v0 += y[i] * y[i];
    const minLag = 2 * ENV_HZ;
    const maxLag = 8 * ENV_HZ;
    const r = new Float64Array(maxLag + 2);
    for (let l = minLag - 1; l <= maxLag + 1; l++) {
      let s = 0;
      for (let i = 0; i + l < n; i++) s += y[i] * y[i + l];
      r[l] = (s / v0) * (n / (n - l));
    }
    let best = -1, bestLag = 0;
    for (let l = minLag; l <= maxLag; l++) {
      if (r[l] > r[l - 1] && r[l] >= r[l + 1] && r[l] > best) { best = r[l]; bestLag = l; }
    }
    if (bestLag === 0) return { reg: 0, rate: null };
    return {
      reg: round(Math.max(0, Math.min(1, best)), 2),
      rate: round((60 * ENV_HZ) / bestLag, 1),
    };
  }

  /**
   * Continue a night log that was saved earlier (e.g. the page was reloaded
   * mid-night). The time in between becomes gap epochs.
   */
  restore(log, nowMs = Date.now()) {
    this.start = log.start;
    this.epochs = log.epochs.slice();
    this.events = log.events.slice();
    this.epochIndex = this.epochs.length;
    this.t = this.epochs.length * EPOCH_SEC;
    this.resync(nowMs);
  }

  /** Live counters for the recording screen. */
  stats() {
    const c = { movement: 0, snore: 0, noise: 0, sound: 0, breath: 0 };
    for (const e of this.events) c[eventKind(e)]++;
    return {
      elapsedSec: this.t,
      level: this.level,
      floor: this.floor,
      counts: c,
      snoreSec: this.soundModel
        ? this.soundSec.snore
        : this.events.filter((e) => e.type === 'snore').reduce((s, e) => s + e.dur, 0),
      soundSec: this.soundModel ? { ...this.soundSec } : null,
    };
  }

  /** Snapshot of the night log so far (safe to store and resume scoring from). */
  snapshot() {
    return {
      version: 1,
      start: this.start,
      end: this.start + this.t * 1000,
      sampleRate: this.sampleRate,
      epochSec: EPOCH_SEC,
      epochs: this.epochs.slice(),
      events: this.events.slice(),
      ...(this.soundModel ? { soundModel: this.soundModel.meta?.name || 'sound model' } : {}),
    };
  }

  /** Close the current epoch and return the complete night log. */
  finish() {
    this._endEvent(true);
    if (this.ep.n > 0) this._closeEpoch();
    return this.snapshot();
  }
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  return s[s.length >> 1];
}

function round(x, d) {
  const m = 10 ** d;
  return Math.round(x * m) / m;
}
