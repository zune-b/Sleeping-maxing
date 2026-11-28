// Turns a night log (from SoundAnalyzer) into a hypnogram, metrics and a
// 0-100 sleep score. Runs once, after the night, so it can look both
// backwards and forwards in time.
//
// Pipeline:
//   events  -> per-epoch activity
//   activity -> sleep/wake (actigraphy-style weighted window + rescoring)
//   sleep epochs -> cycles (position shifts roughly every 70-110 min)
//   cycle phase + quietness + breathing regularity -> light / deep / REM
//   stages -> metrics -> weighted score
//
// If a trained model is passed (see model.js / ml/), it replaces the three
// rule-based staging steps; onset detection, metrics and the score stay the same.
// A model with use: 'wake' only replaces the sleep/wake step; the rules then
// split sleep into light / deep / REM.

import { EPOCH_SEC, eventKind } from './analyzer.js';
import { stageWithModel, wakeProbs } from './model.js';

const EPM = 60 / EPOCH_SEC; // epochs per minute

// Sleep/wake: weighted activity window (k = -4..+2 epochs around the epoch).
const WAKE_KERNEL = [0.06, 0.08, 0.12, 0.18, 0.30, 0.14, 0.12];
const WAKE_KERNEL_CENTER = 4;
const WAKE_THRESHOLD = 1.2;

export const STAGES = ['wake', 'rem', 'light', 'deep'];

export function analyzeNight(log, { targetSleepHours = 8, model = null } = {}) {
  const n = log.epochs.length;
  // Nights recorded with the sound classifier carry per-epoch sound seconds.
  const soundModel = !!log.soundModel;
  const ep = Array.from({ length: n }, (_, i) => {
    const e = log.epochs[i] || { gap: true };
    return {
      i,
      t: log.start + i * EPOCH_SEC * 1000,
      gap: !!e.gap,
      db: e.db ?? null,
      max: e.max ?? null,
      floor: e.floor ?? null,
      reg: e.reg ?? null,
      rate: e.rate ?? null,
      moveN: 0,
      moveSec: 0,
      snoreSec: 0,
      noiseSec: 0,
      soundN: 0,
      // From the sound classifier (seconds), when the night was recorded with one.
      // A few stray seconds are more often a misheard room sound than real talk
      // or a cough, so only epochs with enough of them count.
      talkSec: (e.tk ?? 0) >= 5 ? e.tk : 0,
      coughSec: (e.co ?? 0) >= 2 ? e.co : 0,
      activity: 0,
      stage: e.gap ? 'gap' : 'wake',
    };
  });

  for (const ev of log.events) {
    const k = Math.floor(ev.t / EPOCH_SEC);
    const e = ep[k];
    if (!e) continue;
    const kind = eventKind(ev);
    if (kind === 'movement') { e.moveN++; e.moveSec += Math.min(ev.dur, EPOCH_SEC); }
    else if (kind === 'snore' && !soundModel) e.snoreSec += ev.dur;
    else if (kind === 'noise') e.noiseSec += Math.min(ev.dur, EPOCH_SEC);
    else if (kind === 'sound') e.soundN++;
  }
  for (const e of ep) {
    if (soundModel) {
      // The classifier listens to every second; a few stray "snore" seconds in
      // an epoch are more likely a fan or a car than snoring.
      const sn = log.epochs[e.i]?.sn ?? 0;
      e.snoreSec = sn >= 5 ? sn : 0;
    }
    // Room sounds count only a little: they rarely mean you are awake.
    // Talking and coughing usually do.
    e.activity = e.moveN + 0.5 * e.moveSec + 0.1 * e.soundN + 0.05 * e.noiseSec +
      0.15 * e.talkSec + 0.3 * e.coughSec;
  }

  let onset, final, cycles;
  const method = !model || !n ? 'rules' : model.use === 'wake' ? 'hybrid' : 'model';
  if (method === 'hybrid') {
    const pw = wakeProbs(log, model);
    const th = model.wakeThreshold ?? 0.4;
    for (let i = 0; i < n; i++) {
      if (ep[i].gap) continue;
      // Snoring means asleep, whatever the model says.
      ep[i].stage = pw[i] > th && ep[i].snoreSec < 3 ? 'wake' : 'sleep';
    }
    ({ onset, final } = findSleepPeriod(ep));
    cycles = onset >= 0 ? findCycles(ep, onset, final) : [];
    if (onset >= 0) assignStages(ep, cycles);
  } else if (method === 'model') {
    const { stages } = stageWithModel(log, model);
    for (let i = 0; i < n; i++) {
      ep[i].stage = stages[i] === 'gap' ? 'gap' : stages[i] === 'wake' ? 'wake' : 'sleep';
    }
    ({ onset, final } = findSleepPeriod(ep));
    for (let i = 0; i < n; i++) if (ep[i].stage === 'sleep') ep[i].stage = stages[i];
    cycles = onset >= 0 ? cyclesFromStages(ep, onset, final) : [];
  } else {
    scoreSleepWake(ep);
    ({ onset, final } = findSleepPeriod(ep));
    cycles = onset >= 0 ? findCycles(ep, onset, final) : [];
    if (onset >= 0) assignStages(ep, cycles);
  }

  const metrics = computeMetrics(log, ep, onset, final, cycles);
  const score = computeScore(metrics, targetSleepHours);
  const insights = makeInsights(metrics, score);

  return {
    start: log.start,
    end: log.end,
    epochs: ep.map((e) => ({
      t: e.t, stage: e.stage, db: e.db, activity: round(e.activity, 2),
      snoreSec: round(e.snoreSec, 1), moveN: e.moveN, reg: e.reg,
    })),
    cycles: cycles.map(([a, b]) => ({ start: ep[a].t, end: ep[Math.min(b, n - 1)].t + EPOCH_SEC * 1000 })),
    metrics,
    score,
    insights,
    staging: method !== 'rules'
      ? { method, model: model.meta?.name || 'model', trainedOn: model.meta?.trainedOn || null }
      : { method },
  };
}

// ---------------------------------------------------------------- sleep/wake

function scoreSleepWake(ep) {
  const n = ep.length;
  for (let i = 0; i < n; i++) {
    if (ep[i].gap) continue;
    let d = 0;
    for (let k = 0; k < WAKE_KERNEL.length; k++) {
      const j = i + k - WAKE_KERNEL_CENTER;
      if (j >= 0 && j < n && !ep[j].gap) d += WAKE_KERNEL[k] * ep[j].activity;
    }
    let sleep = d <= WAKE_THRESHOLD;
    if (ep[i].snoreSec >= 3 && ep[i].moveN <= 1) sleep = true; // snoring means asleep
    ep[i].stage = sleep ? 'sleep' : 'wake';
  }

  // Rescoring, in the spirit of Webster et al. (1982):
  // 1) the first 2 epochs after >=4 min of wake are wake (falling back asleep is gradual);
  // 2) short sleep bouts (<=6 min) inside long wake (>=10 min either side) are wake.
  const runs = runsOf(ep, (e) => e.stage);
  for (let r = 0; r < runs.length; r++) {
    const run = runs[r];
    if (run.v === 'wake' && run.len >= 4 * EPM) {
      for (let j = run.end + 1; j <= Math.min(run.end + 2, ep.length - 1); j++) {
        if (ep[j].stage === 'sleep' && ep[j].snoreSec < 3) ep[j].stage = 'wake';
      }
    }
  }
  const runs2 = runsOf(ep, (e) => e.stage);
  for (let r = 1; r < runs2.length - 1; r++) {
    const [a, b, c] = [runs2[r - 1], runs2[r], runs2[r + 1]];
    if (b.v === 'sleep' && b.len <= 6 * EPM && a.v === 'wake' && c.v === 'wake' &&
        a.len >= 10 * EPM && c.len >= 10 * EPM) {
      for (let j = b.start; j <= b.end; j++) ep[j].stage = 'wake';
    }
  }
}

/** Onset = start of the first 10 min with >= 9 min asleep. Final = last sleep epoch. */
function findSleepPeriod(ep) {
  const n = ep.length;
  const win = 10 * EPM;
  let onset = -1;
  for (let i = 0; i < n && onset < 0; i++) {
    if (ep[i].stage !== 'sleep') continue;
    let s = 0, valid = 0;
    for (let j = i; j < Math.min(n, i + win); j++) {
      if (ep[j].gap) continue;
      valid++;
      if (ep[j].stage === 'sleep') s++;
    }
    if (valid >= win * 0.8 && s >= valid * 0.9) onset = i;
  }
  if (onset < 0) {
    for (const e of ep) if (e.stage === 'sleep') e.stage = 'wake';
    return { onset: -1, final: -1 };
  }
  let final = onset;
  for (let i = n - 1; i >= onset; i--) if (ep[i].stage === 'sleep') { final = i; break; }
  for (let i = 0; i < n; i++) {
    if ((i < onset || i > final) && ep[i].stage === 'sleep') ep[i].stage = 'wake';
  }
  return { onset, final };
}

// ---------------------------------------------------------------- cycles

function smooth(values, sigma, valid = () => true) {
  const n = values.length;
  const r = Math.ceil(sigma * 3);
  const w = Array.from({ length: 2 * r + 1 }, (_, k) => Math.exp(-0.5 * ((k - r) / sigma) ** 2));
  const out = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    let s = 0, ws = 0;
    for (let k = -r; k <= r; k++) {
      const j = i + k;
      if (j < 0 || j >= n || values[j] === null || !valid(j)) continue;
      s += w[k + r] * values[j];
      ws += w[k + r];
    }
    out[i] = ws > 0 ? s / ws : null;
  }
  return out;
}

/**
 * Sleep cycles last ~90 min (70-110) and people tend to shift position near
 * the end of each one. Starting at onset, pick the most active moment in the
 * 70-110 min window as the next boundary; with no movement, assume 90 min.
 */
function findCycles(ep, onset, final) {
  const act = smooth(ep.map((e) => (e.gap ? null : e.activity)), 4);
  const cycles = [];
  let a = onset;
  const minLen = 70 * EPM, maxLen = 110 * EPM, defLen = 90 * EPM;
  while (a <= final) {
    if (final - a < minLen + 20 * EPM) { cycles.push([a, final]); break; }
    let best = -1, bestJ = a + defLen;
    for (let j = a + minLen; j <= Math.min(a + maxLen, final); j++) {
      if (act[j] !== null && act[j] > best) { best = act[j]; bestJ = j; }
    }
    if (best < 0.15) bestJ = Math.min(a + defLen, final);
    cycles.push([a, bestJ - 1]);
    a = bestJ;
  }
  return cycles;
}

/** With model stages: a cycle ends where a REM period (>= 1.5 min) ends. */
function cyclesFromStages(ep, onset, final) {
  const cycles = [];
  let a = onset;
  let remRun = 0;
  for (let i = onset; i <= final; i++) {
    if (ep[i].stage === 'rem') { remRun++; continue; }
    if (remRun >= 3 && i - a >= 30 * EPM) { cycles.push([a, i - 1]); a = i; }
    remRun = 0;
  }
  if (a <= final) cycles.push([a, final]);
  return cycles;
}

// ---------------------------------------------------------------- stages

const DEEP_STRENGTH = [1, 0.8, 0.45, 0.25, 0.15];
const REM_STRENGTH = [0.35, 0.65, 0.85, 1, 1];

function assignStages(ep, cycles) {
  // Depth depends on *your* movement, not on room sounds (a ventilation hum
  // doesn't make sleep lighter; real arousals already show up as wake).
  const body = (e) => e.moveN + 0.5 * e.moveSec;
  const act = smooth(ep.map((e) => (e.gap ? null : body(e))), 3);
  // Breathing regularity only means something if breathing was audible this
  // night. If the regularity is low nearly everywhere, it is measuring room
  // noise, which looks "irregular" and would wrongly push deep sleep to REM.
  const regs = ep.map((e) => e.reg).filter((r) => r !== null).sort((a, b) => a - b);
  const audible = regs.length > 20 && regs[regs.length >> 1] >= 0.3;
  const reg = smooth(ep.map((e) => (audible ? e.reg : null)), 2);

  for (let c = 0; c < cycles.length; c++) {
    const [a, b] = cycles[c];
    const len = Math.max(1, b - a + 1);
    const ds = DEEP_STRENGTH[Math.min(c, DEEP_STRENGTH.length - 1)];
    const rs = REM_STRENGTH[Math.min(c, REM_STRENGTH.length - 1)];
    for (let i = a; i <= b; i++) {
      const e = ep[i];
      if (e.stage !== 'sleep') continue;
      // Use real cycle length for the phase, but a full-length cycle for a
      // truncated last cycle so it isn't squeezed into a whole deep/REM arc.
      const span = c === cycles.length - 1 && len < 70 * EPM ? 90 * EPM : len;
      const phi = (i - a) / span;
      const quiet = Math.exp(-(act[i] ?? 0) / 0.8);
      const r = reg[i];

      let pDeep = ds * Math.exp(-(((phi - 0.35) / 0.17) ** 2)) * quiet * quiet;
      let pRem = rs * Math.exp(-(((phi - 0.85) / 0.13) ** 2)) * quiet;
      const pLight = 0.3 + 0.25 * (1 - quiet);
      if (r !== null) {
        pDeep *= 0.4 + 1.2 * r;   // deep sleep: slow, very regular breathing
        pRem *= 1.4 - r;          // REM: irregular breathing
      }
      if (e.snoreSec >= 3) { pRem *= 0.4; pDeep *= 1.1; }

      e.stage = pDeep >= pRem && pDeep > pLight ? 'deep' : pRem > pLight ? 'rem' : 'light';
    }
  }

  // Mode filter (5 epochs) on sleep stages to remove single-epoch flicker.
  const st = ep.map((e) => e.stage);
  for (let i = 0; i < ep.length; i++) {
    if (!['light', 'deep', 'rem'].includes(st[i])) continue;
    const count = { light: 0, deep: 0, rem: 0 };
    for (let j = i - 2; j <= i + 2; j++) if (st[j] in count) count[st[j]]++;
    let bestS = st[i];
    for (const s of Object.keys(count)) if (count[s] > count[bestS]) bestS = s;
    ep[i].stage = bestS;
  }
}

// ---------------------------------------------------------------- metrics

function computeMetrics(log, ep, onset, final, cycles) {
  const valid = ep.filter((e) => !e.gap);
  const min = (k) => k / EPM;
  const count = (s, from = 0, to = ep.length - 1) => {
    let c = 0;
    for (let i = from; i <= to; i++) if (ep[i].stage === s) c++;
    return c;
  };

  const inBed = min(valid.length);
  const asleep = onset >= 0;
  const deep = count('deep'), light = count('light'), rem = count('rem');
  const sleepEp = deep + light + rem;

  let latency = asleep ? 0 : inBed;
  if (asleep) for (let i = 0; i < onset; i++) if (!ep[i].gap) latency += 1 / EPM;

  let waso = 0, awakenings = 0;
  if (asleep) {
    waso = min(count('wake', onset, final));
    for (const r of runsOf(ep.slice(onset, final + 1), (e) => e.stage)) {
      if (r.v === 'wake' && r.len >= 2) awakenings++;
    }
  }

  const sleepRange = asleep ? ep.slice(onset, final + 1) : [];
  const snoreSec = sleepRange.reduce((s, e) => s + e.snoreSec, 0);
  const snoreEp = sleepRange.filter((e) => e.snoreSec >= 3 && e.stage !== 'wake').length;
  const moves = sleepRange.filter((e) => e.stage !== 'wake').reduce((s, e) => s + e.moveN, 0);
  const noiseEvents = log.events.filter((e) => eventKind(e) === 'noise').length;
  const talkSec = sleepRange.reduce((s, e) => s + e.talkSec, 0);
  const coughSec = ep.reduce((s, e) => s + e.coughSec, 0);
  const rates = sleepRange.filter((e) => e.reg !== null && e.reg >= 0.3 && e.rate).map((e) => e.rate);
  const dbs = valid.map((e) => e.db).filter((x) => x !== null);
  const floors = valid.map((e) => e.floor).filter((x) => x !== null);

  const tst = min(sleepEp);
  return {
    inBedMin: round(inBed, 1),
    asleepMin: round(tst, 1),
    latencyMin: round(latency, 1),
    efficiency: inBed > 0 ? round(tst / inBed, 3) : 0,
    wasoMin: round(waso, 1),
    awakenings,
    deepMin: round(min(deep), 1),
    lightMin: round(min(light), 1),
    remMin: round(min(rem), 1),
    deepPct: sleepEp ? round((100 * deep) / sleepEp, 1) : 0,
    lightPct: sleepEp ? round((100 * light) / sleepEp, 1) : 0,
    remPct: sleepEp ? round((100 * rem) / sleepEp, 1) : 0,
    snoreMin: round(snoreSec / 60, 1),
    snorePct: sleepEp ? round((100 * snoreEp) / sleepEp, 1) : 0,
    movementsPerHour: tst > 0 ? round(moves / (tst / 60), 1) : 0,
    noiseEvents,
    soundModel: !!log.soundModel,
    talkMin: round(talkSec / 60, 1),
    coughSec: Math.round(coughSec),
    cycles: cycles.length,
    breathRate: rates.length ? round(median(rates), 1) : null,
    roomDb: dbs.length ? round(median(dbs), 1) : null,
    floorDb: floors.length ? round(median(floors), 1) : null,
    gapMin: round(min(ep.length - valid.length), 1),
    sleepOnset: asleep ? ep[onset].t : null,
    wakeUp: asleep ? ep[final].t + EPOCH_SEC * 1000 : null,
  };
}

// ---------------------------------------------------------------- score

const clamp = (x, a = 0, b = 100) => Math.max(a, Math.min(b, x));

export function computeScore(m, target = 8) {
  const h = m.asleepMin / 60;
  let duration;
  if (h < target - 1) duration = clamp((100 * (h - 3)) / (target - 1 - 3));
  else if (h <= target + 1.5) duration = 100;
  else duration = clamp(100 - (h - target - 1.5) * 20, 60);

  const efficiency = clamp(((m.efficiency - 0.65) / (0.92 - 0.65)) * 100);

  let latency;
  if (m.latencyMin <= 20) latency = 100;
  else if (m.latencyMin <= 60) latency = 100 - ((m.latencyMin - 20) / 40) * 80;
  else latency = clamp(20 - (m.latencyMin - 60) / 3);

  const restfulness = clamp(
    100 - m.awakenings * 8 - m.wasoMin * 0.8 - Math.max(0, m.movementsPerHour - 10) * 2,
  );

  const deep = m.deepPct >= 13 ? 100 : clamp((m.deepPct / 13) * 100);
  let rem;
  if (m.remPct < 18) rem = clamp((m.remPct / 18) * 100);
  else if (m.remPct <= 28) rem = 100;
  else rem = clamp(100 - (m.remPct - 28) * 3);

  const snoring = clamp(100 - m.snorePct * 2.5);

  const parts = [
    { key: 'duration', label: 'Duration', weight: 30, score: duration },
    { key: 'efficiency', label: 'Efficiency', weight: 20, score: efficiency },
    { key: 'restfulness', label: 'Restfulness', weight: 15, score: restfulness },
    { key: 'latency', label: 'Time to fall asleep', weight: 10, score: latency },
    { key: 'deep', label: 'Deep sleep', weight: 10, score: deep },
    { key: 'snoring', label: 'Snoring', weight: 10, score: snoring },
    { key: 'rem', label: 'REM sleep', weight: 5, score: rem },
  ].map((p) => ({ ...p, score: Math.round(p.score) }));

  const total = m.asleepMin > 0
    ? Math.round(parts.reduce((s, p) => s + (p.weight * p.score) / 100, 0))
    : 0;
  const rating = total >= 85 ? 'Excellent' : total >= 70 ? 'Good' : total >= 55 ? 'Fair' : 'Poor';
  return { total, rating, parts };
}

function makeInsights(m, score) {
  const tips = [];
  const by = Object.fromEntries(score.parts.map((p) => [p.key, p.score]));
  if (m.asleepMin === 0) {
    return ['No sleep was detected. Put the phone within about 1 m of your pillow, and make sure recording ran all night.'];
  }
  if (by.duration < 80) tips.push(`You slept ${fmtH(m.asleepMin)}. Going to bed a bit earlier is the quickest way to raise your score.`);
  if (by.latency < 80) tips.push(`It took about ${Math.round(m.latencyMin)} min to fall asleep. Dim screens and a steady bedtime usually shorten this.`);
  if (by.restfulness < 70) tips.push(`${m.awakenings} awakening${m.awakenings === 1 ? '' : 's'} and ${m.movementsPerHour} movements per hour: your sleep was broken up.`);
  if (by.snoring < 80) tips.push(`Snoring in ${m.snorePct}% of your sleep. Sleeping on your side, and skipping alcohol before bed, often helps. Loud, frequent snoring is worth raising with a doctor.`);
  if (m.talkMin >= 1) tips.push(`About ${Math.round(m.talkMin)} min of talking was heard while you were asleep. Sleep talking is common and usually harmless; if it's someone else, earplugs may help.`);
  if (m.coughSec >= 20) tips.push(`Coughing was heard for about ${m.coughSec} s. If it keeps happening, a cold, dry air or reflux can be the cause.`);
  if (m.noiseEvents >= 5) tips.push(`${m.noiseEvents} long noises (traffic, talking, TV) were picked up. A quieter room or white noise may help.`);
  if (!tips.length) tips.push('A solid night. Keep your bedtime consistent to stay here.');
  return tips;
}

// ---------------------------------------------------------------- helpers

function runsOf(arr, key) {
  const runs = [];
  for (let i = 0; i < arr.length; i++) {
    const v = key(arr[i]);
    const last = runs[runs.length - 1];
    if (last && last.v === v) { last.end = i; last.len++; }
    else runs.push({ v, start: i, end: i, len: 1 });
  }
  return runs;
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function round(x, d) {
  const k = 10 ** d;
  return Math.round(x * k) / k;
}

export function fmtH(min) {
  const h = Math.floor(min / 60);
  const m = Math.round(min % 60);
  return `${h}h ${String(m).padStart(2, '0')}m`;
}
