// Synthetic bedroom audio with a known "true" hypnogram, so the pipeline can
// be tested end to end without a real overnight recording.
//
// Sounds modeled: room noise, audible breathing (regular in deep sleep,
// irregular in REM/wake), body movement (broadband rustle bursts), snoring
// (harmonic, low-pitched, one per breath) and long noises (a passing car).

export const SR = 16000;

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Default night: 20 min awake, four 90-min cycles with an awakening in the
 * middle, snoring during deep sleep of cycles 2-3, 15 min awake at the end.
 * Returns segments of [stage, minutes, opts].
 */
export function defaultScript() {
  const cycle = (snore = false, remMin = 20) => [
    ['light', 15], ['deep', 35, { snore }], ['light', 20], ['rem', remMin], ['shift', 1],
  ];
  return [
    ['wake', 20],
    ['light', 10],
    ...cycle(false, 10),
    ...cycle(true, 20),
    ['wake', 6],
    ['light', 5],
    ...cycle(true, 25),
    ...cycle(false, 30),
    ['wake', 15],
  ];
}

/**
 * Expand the script into a per-30s-epoch truth array and an event timeline.
 * opts.moveRate scales how often people move (2 = twice as restless).
 */
export function plan(script, seed = 1, { moveRate = 1 } = {}) {
  const rand = rng(seed);
  const truth = [];
  const events = []; // {t, dur, type, amp}
  const stageAt = []; // per second
  let t = 0;
  for (const [stage, minutes, opts = {}] of script) {
    const end = t + minutes * 60;
    const trueStage = stage === 'shift' ? 'light' : stage;
    for (let s = t; s < end; s++) stageAt[s] = { stage: trueStage, snore: !!opts.snore };
    for (let e = t; e < end; e += 30) truth.push(trueStage);

    // Movement schedule per stage.
    let next = t + rand() * 30;
    const gap = { wake: [10, 40], light: [240, 720], deep: [1e9, 1e9], rem: [300, 900], shift: [8, 20] }[stage];
    while (next < end) {
      events.push({ t: next, dur: 0.4 + rand() * 2.2, type: 'move', amp: 0.02 + rand() * 0.04 });
      next += (gap[0] + rand() * (gap[1] - gap[0])) / moveRate;
    }
    t = end;
  }
  // A few cars passing during the night.
  for (const at of [3600 * 1.3, 3600 * 3.7, 3600 * 5.2]) {
    if (at < t) events.push({ t: at, dur: 14, type: 'car', amp: 0.02 });
  }
  events.sort((a, b) => a.t - b.t);
  return { truth, events, stageAt, totalSec: t };
}

/**
 * Generate audio second by second. Calls emit(Float32Array) once per second.
 * opts scale the room noise, breathing, snoring and movement loudness.
 */
export function synthesize({ events, stageAt, totalSec }, emit, seed = 2,
  { room = 1, breath = 1, snoreAmp = 1, move = 1 } = {}) {
  const rand = rng(seed);
  const gauss = () => {
    const u = rand() || 1e-9, v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  let lp1 = 0, lp2 = 0, hp = 0;   // filter states
  let breathPhase = 0;
  let rate = 14 / 60;              // breaths per second
  let snorePhase = 0;
  let ei = 0;
  const active = [];
  const buf = new Float32Array(SR);

  for (let sec = 0; sec < totalSec; sec++) {
    const { stage, snore } = stageAt[sec];
    // Breathing regularity by stage.
    const jitter = { deep: 0.01, light: 0.04, rem: 0.18, wake: 0.25 }[stage];
    const base = { deep: 13, light: 14, rem: 16, wake: 16 }[stage] / 60;
    rate += (base - rate) * 0.2 + gauss() * jitter * base;
    rate = Math.max(0.12, Math.min(0.5, rate));

    while (ei < events.length && events[ei].t < sec + 1) active.push(events[ei++]);

    for (let i = 0; i < SR; i++) {
      const t = sec + i / SR;
      // Room noise: low-passed white noise.
      const w = gauss();
      lp1 += 0.05 * (w - lp1);
      let x = 0.004 * room * lp1;

      // Breathing: band-limited noise, gated by inhalation/exhalation.
      breathPhase += rate / SR;
      const ph = breathPhase % 1;
      const gate = ph < 0.4 ? Math.sin((Math.PI * ph) / 0.4) : ph < 0.9 ? 0.6 * Math.sin((Math.PI * (ph - 0.4)) / 0.5) : 0;
      lp2 += 0.3 * (w - lp2);
      hp = lp2 - (hp + 0.02 * (lp2 - hp));
      x += 0.0035 * breath * gate * gate * lp2;

      // Snoring on inhalation: harmonic buzz around 90-110 Hz.
      if (snore && ph < 0.35) {
        snorePhase += (95 + 10 * Math.sin(2 * Math.PI * ph)) / SR;
        const env = Math.sin((Math.PI * ph) / 0.35);
        let s = 0;
        for (let h = 1; h <= 4; h++) s += Math.sin(2 * Math.PI * h * snorePhase) / h;
        x += 0.03 * snoreAmp * env * s;
      }

      // Transient events.
      for (const e of active) {
        if (t < e.t || t > e.t + e.dur) continue;
        const u = (t - e.t) / e.dur;
        const env = Math.min(1, u * 10) * (1 - u);
        if (e.type === 'move') x += move * e.amp * env * (gauss() * 0.7 + 0.3 * lp2);
        else x += room * e.amp * Math.sin(Math.PI * u) * lp1 * 4; // car: low rumble
      }
      buf[i] = x;
    }
    for (let k = active.length - 1; k >= 0; k--) if (active[k].t + active[k].dur < sec) active.splice(k, 1);
    emit(buf);
  }
}

/** A random but plausible night script (for training-pipeline tests). */
export function randomScript(seed) {
  const rand = rng(seed);
  const m = (x) => Math.max(0.5, Math.round(x * 2) / 2); // whole epochs
  const s = [['wake', m(5 + rand() * 35)]];
  const cycles = 4 + Math.floor(rand() * 3);
  const snorer = rand() < 0.5;
  const deepBase = [0.35, 0.3, 0.15, 0.08, 0.05, 0.03];
  const remBase = [0.1, 0.18, 0.25, 0.3, 0.35, 0.35];
  for (let c = 0; c < cycles; c++) {
    const len = 75 + rand() * 35;
    const deep = Math.max(0, deepBase[c] + (rand() - 0.5) * 0.1);
    const rem = Math.min(0.45, remBase[c] + (rand() - 0.5) * 0.1);
    const light = 1 - deep - rem;
    s.push(['light', m(len * light * 0.5)]);
    if (deep * len >= 2) s.push(['deep', m(deep * len), { snore: snorer && rand() < 0.8 }]);
    s.push(['light', m(len * light * 0.5), { snore: snorer && rand() < 0.3 }]);
    s.push(['rem', m(rem * len)]);
    s.push(['shift', 1]);
    if (rand() < 0.25) s.push(['wake', m(2 + rand() * 8)]);
  }
  s.push(['wake', m(3 + rand() * 20)]);
  return s;
}

/** Random loudness/restlessness settings for a synthetic sleeper and room. */
export function randomConditions(seed) {
  const rand = rng(seed * 7919 + 13);
  const logU = (a, b) => Math.exp(Math.log(a) + rand() * (Math.log(b) - Math.log(a)));
  return {
    moveRate: logU(0.6, 1.8),
    audio: { room: logU(0.5, 3), breath: logU(0.4, 1.5), snoreAmp: logU(0.3, 1.5), move: logU(0.5, 2) },
  };
}
