import { test } from 'node:test';
import assert from 'node:assert/strict';
import { powerSpectrum } from '../web/core/fft.js';
import { SoundAnalyzer, EPOCH_SEC } from '../web/core/analyzer.js';
import { analyzeNight, computeScore } from '../web/core/night.js';
import { plan, synthesize, SR } from './synth.js';

test('FFT puts a sine at the right bin', () => {
  const n = 1024;
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) f[i] = Math.sin((2 * Math.PI * 64 * i) / n);
  const p = powerSpectrum(f);
  let best = 0;
  for (let k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
  assert.equal(best, 64);
});

function runScript(script, seed = 1) {
  const p = plan(script, seed);
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  synthesize(p, (b) => a.push(b));
  return { p, log: a.finish() };
}

test('quiet steady breathing produces no movement events', () => {
  const { log } = runScript([['deep', 5]]);
  const moves = log.events.filter((e) => e.type === 'movement');
  assert.ok(moves.length <= 2, `got ${moves.length} movements`);
  assert.equal(log.epochs.length, 10);
  const regs = log.epochs.map((e) => e.reg).filter((r) => r !== null);
  assert.ok(regs.length >= 6 && regs.every((r) => r > 0.6), `regularity ${regs}`);
});

test('rhythmic low buzzing is labeled snoring', () => {
  const { log } = runScript([['deep', 4, { snore: true }]]);
  const snores = log.events.filter((e) => e.type === 'snore');
  // ~13 breaths/min for 4 min.
  assert.ok(snores.length >= 35, `got ${snores.length} snores`);
});

test('breathing without snoring is never labeled snoring', () => {
  const { log } = runScript([['wake', 4], ['light', 4], ['rem', 4]], 5);
  const snores = log.events.filter((e) => e.type === 'snore');
  assert.equal(snores.length, 0, `false snores at ${snores.map((e) => e.t)}`);
});

test('restless wake produces many movement events', () => {
  const { p, log } = runScript([['wake', 5]]);
  const truth = p.events.filter((e) => e.type === 'move').length;
  const moves = log.events.filter((e) => e.type === 'movement').length;
  assert.ok(moves >= truth * 0.7, `detected ${moves} of ${truth}`);
});

test('resync after a mic interruption leaves gap epochs', () => {
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  const noise = new Float32Array(SR).map(() => (Math.random() - 0.5) * 0.001);
  for (let s = 0; s < 60; s++) a.push(noise);
  a.resync(5 * 60 * 1000); // came back after 5 minutes
  for (let s = 0; s < 60; s++) a.push(noise);
  const log = a.finish();
  assert.equal(log.epochs.length, 12);
  assert.equal(log.epochs.filter((e) => e.gap).length, 8);
});

test('a short synthetic night is staged sensibly', () => {
  const script = [
    ['wake', 15],
    ['light', 15], ['deep', 35, { snore: true }], ['light', 20], ['rem', 15], ['shift', 1],
    ['light', 15], ['deep', 25], ['light', 20], ['rem', 25], ['shift', 1],
    ['wake', 10],
  ];
  const { p, log } = runScript(script, 7);
  const r = analyzeNight(log);
  let agree = 0;
  r.epochs.forEach((e, i) => {
    const t = p.truth[i] === 'wake' ? 'wake' : 'sleep';
    const g = e.stage === 'wake' ? 'wake' : 'sleep';
    if (t === g) agree++;
  });
  const acc = agree / r.epochs.length;
  assert.ok(acc > 0.85, `sleep/wake agreement ${acc}`);
  assert.ok(r.epochs.every((e) => ['wake', 'light', 'deep', 'rem', 'gap'].includes(e.stage)));
  assert.ok(r.metrics.deepMin > 20, `deep ${r.metrics.deepMin}`);
  assert.ok(r.metrics.remMin > 10, `rem ${r.metrics.remMin}`);
  assert.ok(r.metrics.snoreMin > 5, `snore ${r.metrics.snoreMin}`);
  assert.ok(r.metrics.latencyMin >= 10 && r.metrics.latencyMin <= 30, `latency ${r.metrics.latencyMin}`);
  assert.ok(r.score.total > 0 && r.score.total <= 100);
  assert.equal(r.epochs.length * EPOCH_SEC, p.totalSec);
});

test('score rewards a good night and punishes a short one', () => {
  const good = {
    asleepMin: 465, efficiency: 0.94, latencyMin: 10, awakenings: 1, wasoMin: 8,
    movementsPerHour: 6, deepPct: 18, remPct: 22, snorePct: 0,
  };
  const s = computeScore(good);
  assert.ok(s.total >= 95, `good night ${s.total}`);
  const short = computeScore({ ...good, asleepMin: 240 });
  assert.ok(short.total < s.total - 20, `short night ${short.total}`);
  const snorer = computeScore({ ...good, snorePct: 40 });
  assert.equal(snorer.parts.find((p) => p.key === 'snoring').score, 0);
  assert.equal(computeScore({ ...good, asleepMin: 0 }).total, 0);
});

test('empty night does not crash', () => {
  const r = analyzeNight({ start: 0, end: 0, epochs: [], events: [] });
  assert.equal(r.score.total, 0);
  assert.equal(r.metrics.asleepMin, 0);
});

test('bass-only room sounds are not body movement (lesson from a real night)', async () => {
  const { eventKind } = await import('../web/core/analyzer.js');
  const ev = (o) => ({ t: 0, dur: 1, peak: 10, lowFrac: 0.3, flat: 0.3, type: 'movement', ...o });
  assert.equal(eventKind(ev({})), 'movement'); // broadband rustle
  assert.equal(eventKind(ev({ lowFrac: 0.99 })), 'sound'); // rumble, ventilation, traffic
  assert.equal(eventKind(ev({ lowFrac: 0.99, peak: 30 })), 'movement'); // a loud thump on the bed
  assert.equal(eventKind(ev({ type: 'snore', lowFrac: 0.99 })), 'snore');
});
