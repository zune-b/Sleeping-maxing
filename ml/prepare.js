#!/usr/bin/env node
// Turn nights of audio + expert sleep-stage labels into training rows, using
// the app's own analyzer and feature code (so training and inference match).
//
//   Real data (one JSON object per line in the manifest):
//     {"id": "tao-01", "audio": "data/tao/01/phone.wav", "labels": "data/tao/01/stages.csv", "offsetSec": 0}
//   labels CSV: "start_sec,stage" rows; stage is W/N1/N2/N3/N4/R (or wake/light/deep/rem).
//   offsetSec = how many seconds after the labels' time zero the audio starts.
//   Audio stored in EDF (e.g. PSG-Audio): give "audio" as an array of consecutive
//   .edf files and "channel" as the signal label (or a /regex/), e.g. "Mic".
//
//     node ml/prepare.js manifest data/tao/manifest.jsonl --out ml/work/tao [--jobs 4]
//
//   Synthetic nights (to test the pipeline end to end; NOT for a real model):
//     node ml/prepare.js synth --nights 24 --out ml/work/synth [--jobs 4]
//
//   After changing web/core/features.js, recompute features from the stored
//   night logs (no audio needed):
//     node ml/prepare.js refeature ml/work/tao
//
// Output: one <id>.json per night with { log, y, names, X, rules, ... }.

import { fork } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SoundAnalyzer, EPOCH_SEC } from '../web/core/analyzer.js';
import { epochFeatures, FEATURE_VERSION } from '../web/core/features.js';
import { analyzeNight } from '../web/core/night.js';
import { analyzeFile } from '../cli/analyze.js';
import { plan, synthesize, SR, randomScript, randomConditions } from '../test/synth.js';
import { readEdfHeader, edfChannel } from './edf.js';

export const CLASSES = ['wake', 'light', 'deep', 'rem'];

const STAGE_MAP = {
  w: 'wake', wake: 'wake', '0': 'wake', awake: 'wake',
  n1: 'light', n2: 'light', s1: 'light', s2: 'light', '1': 'light', '2': 'light',
  nonrem1: 'light', nonrem2: 'light', light: 'light',
  n3: 'deep', n4: 'deep', s3: 'deep', s4: 'deep', '3': 'deep', '4': 'deep',
  nonrem3: 'deep', nonrem4: 'deep', deep: 'deep',
  r: 'rem', rem: 'rem', '5': 'rem',
};

export function normStage(s) {
  return STAGE_MAP[String(s).trim().toLowerCase().replace(/[\s_-]/g, '')] || null;
}

/** Read "start_sec,stage" rows; returns sorted [{t, stage}] (unknown stages dropped). */
export function readLabels(file) {
  const rows = [];
  for (const line of readFileSync(file, 'utf8').split(/\r?\n/)) {
    const [a, b] = line.split(/[,;\t]/);
    const t = Number(a);
    if (!Number.isFinite(t)) continue; // header or blank
    rows.push({ t, stage: normStage(b) });
  }
  return rows.sort((x, y) => x.t - y.t);
}

/** Label for each analyzer epoch, taken at the epoch's midpoint. -1 = unknown. */
export function alignLabels(labels, nEpochs, offsetSec) {
  const y = new Array(nEpochs).fill(-1);
  let k = 0;
  for (let i = 0; i < nEpochs; i++) {
    const t = offsetSec + (i + 0.5) * EPOCH_SEC;
    while (k + 1 < labels.length && labels[k + 1].t <= t) k++;
    const lab = labels[k];
    // Only trust a label for up to 2 label-epochs after its start.
    if (lab && lab.t <= t && t - lab.t < 2 * EPOCH_SEC + 1e-6 && lab.stage) y[i] = CLASSES.indexOf(lab.stage);
  }
  return y;
}

export function toRecord(id, source, log, y) {
  const { names, rows, gap } = epochFeatures(log);
  const rules = analyzeNight(log).epochs.map((e) => CLASSES.indexOf(e.stage));
  return {
    id,
    source,
    featureVersion: FEATURE_VERSION,
    names,
    X: rows.map((r) => r.map((v) => (Number.isFinite(v) ? Math.round(v * 1000) / 1000 : null))),
    y: y.map((c, i) => (gap[i] ? -1 : c)),
    rules,
    hours: (log.epochs.length * EPOCH_SEC) / 3600,
    log, // kept so features can be recomputed without the audio
  };
}

function refeature(dir) {
  for (const f of readdirSync(dir).filter((x) => x.endsWith('.json'))) {
    const r = JSON.parse(readFileSync(join(dir, f), 'utf8'));
    if (!r.log) { console.error(`${f}: no stored log, re-run prepare on the audio`); continue; }
    writeFileSync(join(dir, f), JSON.stringify(toRecord(r.id, r.source, r.log, r.y)));
    console.log(`${r.id}: features v${FEATURE_VERSION}`);
  }
}

/** Run the analyzer over one channel of consecutive EDF files. */
export async function analyzeEdf(files, channel, opts = {}) {
  const match = /^\/.*\/$/.test(channel) ? new RegExp(channel.slice(1, -1), 'i') : channel;
  let analyzer = null;
  for (const file of files) {
    const h = await readEdfHeader(file);
    for await (const chunk of edfChannel(file, match, h)) {
      if (!analyzer) {
        const sig = h.signals.find((s) => (match instanceof RegExp ? match.test(s.label) : s.label === match));
        analyzer = new SoundAnalyzer({ sampleRate: sig.sampleRate, startTime: 0, ...opts });
      }
      analyzer.push(chunk);
    }
  }
  if (!analyzer) throw new Error(`no audio in ${files.join(', ')}`);
  return analyzer.finish();
}

async function prepareReal(night, outDir) {
  const out = join(outDir, `${night.id}.json`);
  if (existsSync(out)) return `skip ${night.id} (exists)`;
  const files = [].concat(night.audio);
  const log = files[0].toLowerCase().endsWith('.edf')
    ? await analyzeEdf(files, night.channel || '/mic/')
    : await analyzeFile(files[0], { startTime: 0 });
  const labels = readLabels(night.labels);
  const y = alignLabels(labels, log.epochs.length, night.offsetSec || 0);
  const known = y.filter((c) => c >= 0).length;
  if (known < 60) throw new Error(`${night.id}: only ${known} labeled epochs; check offsetSec/labels`);
  writeFileSync(out, JSON.stringify(toRecord(night.id, night.source || 'real', log, y)));
  return `${night.id}: ${log.epochs.length} epochs, ${known} labeled`;
}

function prepareSynth(seed, outDir) {
  const id = `synth-${String(seed).padStart(3, '0')}`;
  const out = join(outDir, `${id}.json`);
  if (existsSync(out)) return `skip ${id} (exists)`;
  const cond = randomConditions(seed);
  const p = plan(randomScript(seed), seed, { moveRate: cond.moveRate });
  const a = new SoundAnalyzer({ sampleRate: SR, startTime: 0 });
  synthesize(p, (b) => a.push(b), seed + 1000, cond.audio);
  const log = a.finish();
  const y = log.epochs.map((_, i) => CLASSES.indexOf(p.truth[i] ?? 'wake'));
  writeFileSync(out, JSON.stringify(toRecord(id, 'synthetic', log, y)));
  return `${id}: ${log.epochs.length} epochs`;
}

function parseArgs(argv) {
  const a = { mode: argv[0], input: null, out: null, jobs: 1, nights: 24, from: 0, step: 1 };
  for (let i = 1; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--out') a.out = argv[++i];
    else if (k === '--jobs') a.jobs = Number(argv[++i]);
    else if (k === '--nights') a.nights = Number(argv[++i]);
    else if (k === '--from') a.from = Number(argv[++i]);
    else if (k === '--step') a.step = Number(argv[++i]);
    else if (!a.input) a.input = k;
  }
  return a;
}

async function runShare(a) {
  if (a.mode === 'synth') {
    for (let s = a.from; s < a.nights; s += a.step) console.log(prepareSynth(s + 1, a.out));
  } else {
    const nights = readFileSync(a.input, 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
    for (let i = a.from; i < nights.length; i += a.step) {
      try { console.log(await prepareReal(nights[i], a.out)); }
      catch (err) { console.error(`FAILED ${nights[i].id}: ${err.message}`); }
    }
  }
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  if (a.mode === 'refeature' && a.input) return refeature(a.input);
  if (!['synth', 'manifest'].includes(a.mode) || !a.out || (a.mode === 'manifest' && !a.input)) {
    console.log([
      'Usage: node ml/prepare.js manifest <manifest.jsonl> --out <dir> [--jobs N]',
      '       node ml/prepare.js synth --nights N --out <dir> [--jobs N]',
      '       node ml/prepare.js refeature <dir>',
    ].join('\n'));
    process.exit(1);
  }
  mkdirSync(a.out, { recursive: true });
  if (a.jobs <= 1 || process.env.SM_WORKER) return runShare(a);
  const self = fileURLToPath(import.meta.url);
  const kids = [];
  for (let j = 0; j < a.jobs; j++) {
    const args = [...process.argv.slice(2), '--from', String(j), '--step', String(a.jobs)];
    kids.push(new Promise((resolve) => {
      fork(self, args, { env: { ...process.env, SM_WORKER: '1' } }).on('exit', resolve);
    }));
  }
  await Promise.all(kids);
}

if (import.meta.url === `file://${process.argv[1]}`) main();
