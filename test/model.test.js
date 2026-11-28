import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { predictProba, viterbi, stageWithModel } from '../web/core/model.js';
import { epochFeatures } from '../web/core/features.js';
import { analyzeNight } from '../web/core/night.js';
import { SoundAnalyzer } from '../web/core/analyzer.js';
import { plan, synthesize, SR } from './synth.js';

// A tiny model trained by ml/train.py on synthetic nights. It only exists to
// check that JS inference matches Python exactly; it is NOT a real stager.
const FIXTURE = new URL('./fixtures/tiny-model.json', import.meta.url);
const model = existsSync(FIXTURE) ? JSON.parse(readFileSync(FIXTURE, 'utf8')) : null;

test('JS tree inference matches LightGBM (parity samples)', { skip: !model && 'no fixture model' }, () => {
  for (const { x, p } of model.parity) {
    const q = predictProba(model, x.map((v) => (v === null ? NaN : v)));
    q.forEach((v, c) => assert.ok(Math.abs(v - p[c]) < 1e-4, `class ${c}: ${v} vs ${p[c]}`));
  }
});

test('viterbi follows strong evidence and smooths single-epoch flicker', () => {
  const hmm = {
    start: [0.97, 0.01, 0.01, 0.01],
    trans: [
      [0.9, 0.08, 0.01, 0.01],
      [0.03, 0.9, 0.04, 0.03],
      [0.01, 0.07, 0.92, 0.0001],
      [0.03, 0.06, 0.0001, 0.91],
    ],
    prior: [0.25, 0.25, 0.25, 0.25],
    alpha: 1,
  };
  const P = (c, conf = 0.7) => [0, 1, 2, 3].map((k) => (k === c ? conf : (1 - conf) / 3));
  const seq = [P(0), P(0), P(1), P(1), P(1), P(0, 0.4), P(1), P(1), P(2), P(2), P(2), P(2)];
  const path = viterbi(seq, hmm);
  assert.deepEqual(path, [0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]);
  // Gaps (null) get bridged by the surrounding evidence.
  const flat = { ...hmm, start: [0.25, 0.25, 0.25, 0.25] };
  assert.deepEqual(viterbi([P(1), P(1), null, P(1), P(1)], flat), [1, 1, 1, 1, 1]);
  // A strong prior to start awake outweighs one uncertain epoch.
  assert.deepEqual(viterbi([P(1), null, P(1)], hmm), [0, 0, 0]);
});

test('features have a fixed layout and survive gaps', () => {
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  const p = plan([['light', 3]], 3);
  synthesize(p, (b) => a.push(b));
  a.resync(5 * 60 * 1000);
  synthesize(plan([['light', 2]], 4), (b) => a.push(b));
  const log = a.finish();
  const { names, rows, gap } = epochFeatures(log);
  assert.equal(new Set(names).size, names.length);
  assert.ok(rows.every((r) => r.length === names.length));
  assert.ok(gap.some(Boolean) && !gap.every(Boolean));
});

test('analyzeNight uses a model when given one', { skip: !model && 'no fixture model' }, () => {
  const p = plan([['wake', 10], ['light', 20], ['deep', 20], ['light', 10], ['rem', 15], ['wake', 5]], 11);
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  synthesize(p, (b) => a.push(b));
  const log = a.finish();
  const r = analyzeNight(log, { model });
  assert.equal(r.staging.method, 'model');
  assert.equal(r.epochs.length, log.epochs.length);
  assert.ok(r.epochs.every((e) => ['wake', 'light', 'deep', 'rem', 'gap'].includes(e.stage)));
  const { stages } = stageWithModel(log, model);
  assert.equal(stages.length, log.epochs.length);
  assert.equal(analyzeNight(log).staging.method, 'rules');
});

test('a sleep/wake model (use: wake) lets the rules split sleep into stages', { skip: !model && 'no fixture model' }, () => {
  const p = plan([['wake', 10], ['light', 20], ['deep', 30], ['light', 10], ['rem', 20], ['wake', 5]], 12);
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  synthesize(p, (b) => a.push(b));
  const log = a.finish();
  const r = analyzeNight(log, { model: { ...model, use: 'wake', wakeThreshold: 0.4 } });
  assert.equal(r.staging.method, 'hybrid');
  assert.equal(r.epochs.length, log.epochs.length);
  assert.ok(r.epochs.every((e) => ['wake', 'light', 'deep', 'rem', 'gap'].includes(e.stage)));
});

// The model the app ships, if there is one: JS must give the same probabilities as Python.
const SHIPPED = new URL('../web/models/stager.json', import.meta.url);
const shipped = existsSync(SHIPPED) ? JSON.parse(readFileSync(SHIPPED, 'utf8')) : null;
test('shipped model: JS inference matches LightGBM', { skip: !shipped && 'no shipped model' }, () => {
  assert.equal(shipped.meta.synthetic, false);
  for (const { x, p } of shipped.parity) {
    const q = predictProba(shipped, x.map((v) => (v === null ? NaN : v)));
    q.forEach((v, c) => assert.ok(Math.abs(v - p[c]) < 1e-4, `class ${c}: ${v} vs ${p[c]}`));
  }
});

test('sound fingerprints: fixed layout, classifier runs inside the analyzer', async () => {
  const { SOUND_FEATURES } = await import('../web/core/sounds.js');
  const SOUNDS = new URL('../web/models/sounds.json', import.meta.url);
  const sm = existsSync(SOUNDS) ? JSON.parse(readFileSync(SOUNDS, 'utf8')) : null;
  const fps = [];
  const p = plan([['light', 3], ['deep', 3, { snore: true }]], 3);
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0, soundModel: sm, onSecond: (fp) => fps.push(fp) });
  synthesize(p, (b) => a.push(b));
  const log = a.finish();
  assert.ok(fps.length >= 350, `${fps.length} seconds`);
  assert.ok(fps.every((fp) => fp.length === SOUND_FEATURES.length && fp.every(Number.isFinite)));
  if (!sm) return;
  assert.deepEqual(sm.features, SOUND_FEATURES);
  for (const { x, p: q } of sm.parity) {
    const r = predictProba(sm, x.map((v) => (v === null ? NaN : v)));
    r.forEach((v, c) => assert.ok(Math.abs(v - q[c]) < 1e-4, `class ${c}: ${v} vs ${q[c]}`));
  }
  assert.ok(log.soundModel);
  assert.ok(log.epochs.every((e) => e.gap || Number.isFinite(e.sn)));
  const r = analyzeNight(log);
  assert.ok(Number.isFinite(r.metrics.talkMin) && Number.isFinite(r.metrics.coughSec));
});
