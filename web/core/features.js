// Per-epoch feature vectors for the sleep-stage model.
//
// This is the single source of truth for model inputs: training (Node +
// Python, see ml/) and inference (browser and CLI) both call epochFeatures(),
// so the model always sees features computed exactly the same way.
//
// Missing values are NaN (the tree model routes them explicitly).

import { EPOCH_SEC, eventKind } from './analyzer.js';

// Bump whenever the feature list or any computation changes; models record
// the version they were trained with and refuse to run on another.
export const FEATURE_VERSION = 4;

const CONTEXT = [2, 10, 30]; // half-widths in epochs: ±1, ±5, ±15 minutes
const CAP = 120; // cap for "epochs since/until movement"

/** Base per-epoch values (before context windows). */
function baseValues(log) {
  const n = log.epochs.length;
  const v = Array.from({ length: n }, () => ({
    moveN: 0, moveSec: 0, movePeak: 0, snoreSec: 0, snoreN: 0, noiseSec: 0, soundN: 0,
  }));
  for (const ev of log.events) {
    const e = v[Math.floor(ev.t / EPOCH_SEC)];
    if (!e) continue;
    const kind = eventKind(ev);
    if (kind === 'movement') {
      e.moveN++;
      e.moveSec += Math.min(ev.dur, EPOCH_SEC);
      e.movePeak = Math.max(e.movePeak, ev.peak);
    } else if (kind === 'snore') { e.snoreSec += ev.dur; e.snoreN++; }
    else if (kind === 'noise') e.noiseSec += Math.min(ev.dur, EPOCH_SEC);
    else if (kind === 'sound') e.soundN++;
  }
  const num = (x) => (x === null || x === undefined ? NaN : x);
  for (let i = 0; i < n; i++) {
    const ep = log.epochs[i] || { gap: true };
    const e = v[i];
    e.gap = !!ep.gap;
    e.ex = num(ep.db) - num(ep.floor);
    e.mx = num(ep.max) - num(ep.floor);
    e.spread = num(ep.p90) - num(ep.p10);
    e.p50x = num(ep.p50) - num(ep.floor);
    e.tiltLo = num(ep.lo) - num(ep.db);
    e.tiltMi = num(ep.mi) - num(ep.db);
    e.tiltHi = num(ep.hi) - num(ep.db);
    e.fl = num(ep.fl);
    e.es = num(ep.es);
    e.reg = num(ep.reg);
    e.rate = num(ep.rate);
    e.br = e.gap ? NaN : ep.br || 0;
    e.activity = e.moveN + 0.5 * e.moveSec + 0.1 * e.soundN + 0.05 * e.noiseSec;
    if (e.gap) {
      for (const k of ['moveN', 'moveSec', 'movePeak', 'snoreSec', 'snoreN', 'noiseSec', 'soundN', 'activity']) e[k] = NaN;
    }
  }
  return v;
}

function nightQuantile(v, key, q) {
  const xs = v.map((e) => e[key]).filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  return xs.length ? xs[Math.min(xs.length - 1, Math.floor(q * xs.length))] : NaN;
}

/** Mean of finite values in [i-h, i+h]. */
function windowMean(arr, i, h) {
  let s = 0, c = 0;
  for (let j = Math.max(0, i - h); j <= Math.min(arr.length - 1, i + h); j++) {
    if (Number.isFinite(arr[j])) { s += arr[j]; c++; }
  }
  return c ? s / c : NaN;
}

function windowMax(arr, i, h) {
  let m = -Infinity;
  for (let j = Math.max(0, i - h); j <= Math.min(arr.length - 1, i + h); j++) {
    if (Number.isFinite(arr[j]) && arr[j] > m) m = arr[j];
  }
  return m === -Infinity ? NaN : m;
}

/**
 * @returns {{ names: string[], rows: number[][], gap: boolean[] }}
 */
export function epochFeatures(log) {
  const v = baseValues(log);
  const n = v.length;

  // Loudness-type values relative to this night's quiet baseline (its 10th
  // percentile): removes the effect of microphone gain and distance, which
  // differ between phones and nights. Not the median: how much of a recording
  // is awake or snoring varies a lot, and that drags the median around.
  for (const key of ['ex', 'spread', 'p50x', 'es']) {
    const base = nightQuantile(v, key, 0.1);
    for (const e of v) e[`${key}Rel`] = e[key] - base;
  }

  const series = (key) => v.map((e) => e[key]);
  const ctxKeys = ['activity', 'exRel', 'esRel', 'reg', 'snoreSec', 'br', 'spreadRel'];
  const ctx = Object.fromEntries(ctxKeys.map((k) => [k, series(k)]));

  // Epochs since the last / until the next movement (activity > 0).
  const since = new Array(n).fill(CAP);
  const until = new Array(n).fill(CAP);
  let last = -Infinity;
  for (let i = 0; i < n; i++) {
    if (v[i].activity > 0) last = i;
    since[i] = Math.min(CAP, i - last);
  }
  let next = Infinity;
  for (let i = n - 1; i >= 0; i--) {
    if (v[i].activity > 0) next = i;
    until[i] = Math.min(CAP, next - i);
  }

  const names = [
    'ex', 'mx', 'spread', 'p50x', 'exRel', 'spreadRel', 'p50xRel',
    'tiltLo', 'tiltMi', 'tiltHi', 'fl', 'es', 'esRel', 'reg', 'rate', 'br',
    'moveN', 'moveSec', 'movePeak', 'snoreSec', 'snoreN', 'noiseSec', 'soundN', 'activity',
  ];
  for (const k of ctxKeys) for (const h of CONTEXT) names.push(`${k}_m${h}`);
  // Time since the recording started (not "fraction of the night": that would
  // depend on the recording's total length and break on partial nights).
  names.push('activity_max10', 'sinceMove', 'untilMove', 'hours');

  const rows = new Array(n);
  for (let i = 0; i < n; i++) {
    const e = v[i];
    const row = names.slice(0, 24).map((k) => e[k]);
    for (const k of ctxKeys) for (const h of CONTEXT) row.push(windowMean(ctx[k], i, h));
    row.push(windowMax(ctx.activity, i, 10), since[i], until[i], (i * EPOCH_SEC) / 3600);
    rows[i] = row;
  }
  return { names, rows, gap: v.map((e) => e.gap) };
}
