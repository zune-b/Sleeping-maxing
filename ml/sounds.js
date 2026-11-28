#!/usr/bin/env node
// Training rows for the sound classifier, made with the app's own analyzer.
//
//   python3 -I ml/datasets/extract_clips.py ml/data/esc50/*.parquet ml/data/speech/*.parquet --out ml/data/clips
//   node ml/sounds.js ml/data/clips --out ml/work/sounds.json
//
// Each labeled clip is mixed into a stretch of synthetic bedroom background at a
// random loudness, resampled to 16 kHz and to 48 kHz (the CLI and iPhones use
// different rates, so the model must not depend on it), and run through
// SoundAnalyzer. Every second inside the clip that has sound above the floor
// becomes one row: the second's fingerprint (web/core/sounds.js) + the label.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { SoundAnalyzer } from '../web/core/analyzer.js';
import { SOUND_FEATURES, SOUND_VERSION } from '../web/core/sounds.js';

export const CLASSES = ['breath', 'snore', 'cough', 'talk', 'other'];
const LABEL = {
  breathing: 'breath',
  snoring: 'snore',
  coughing: 'cough', sneezing: 'cough',
  speech: 'talk', laughing: 'talk', crying_baby: 'talk',
};
const LEAD_SEC = 14; // background before the clip (the floor settles in ~10 s)
const TAIL_SEC = 3;

function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

/** Linear-interpolation resampler with a moving-average anti-alias filter. */
function resample(x, from, to) {
  if (from === to) return x;
  let y = x;
  if (to < from) {
    const w = Math.max(1, Math.round(from / to));
    y = new Float32Array(x.length);
    let acc = 0;
    for (let i = 0; i < x.length; i++) {
      acc += x[i];
      if (i >= w) acc -= x[i - w];
      y[i] = acc / Math.min(i + 1, w);
    }
  }
  const n = Math.floor((y.length * to) / from);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i * from) / to;
    const k = Math.floor(p);
    const f = p - k;
    out[i] = (y[k] ?? 0) * (1 - f) + (y[k + 1] ?? y[k] ?? 0) * f;
  }
  return out;
}

/** Room background: brown/pink-ish noise with a random tilt and an optional mains hum. */
function background(n, sr, rand) {
  const out = new Float32Array(n);
  const a = 0.9 + rand() * 0.099; // low-pass amount (higher = more rumble)
  const mixWhite = rand() * 0.5;
  const hum = rand() < 0.3 ? (rand() * 0.3) : 0;
  const humHz = rand() < 0.5 ? 50 : 100;
  let b = 0;
  for (let i = 0; i < n; i++) {
    const w = rand() * 2 - 1;
    b = a * b + (1 - a) * w;
    out[i] = b * 4 + w * mixWhite * 0.2 + hum * 0.05 * Math.sin((2 * Math.PI * humHz * i) / sr);
  }
  return out;
}

const rms = (x) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / Math.max(1, x.length));

function rowsForClip(clip, sr, seed, label) {
  const rand = rng(seed);
  const x = resample(clip.data, clip.sr, sr);
  const lead = Math.round(LEAD_SEC * sr);
  const n = lead + x.length + Math.round(TAIL_SEC * sr);
  const bg = background(n, sr, rand);
  const bgLevel = 10 ** (-(45 + rand() * 25) / 20); // -45..-70 dBFS
  const bgr = rms(bg) || 1;
  // Loudness of the clip's active part, relative to the background: 3-30 dB.
  const active = x.filter((v) => Math.abs(v) > 1e-4);
  const xr = rms(active.length ? active : x) || 1;
  const snr = 3 + rand() * 27;
  const gain = (bgLevel * 10 ** (snr / 20)) / xr;
  const sig = new Float32Array(n);
  for (let i = 0; i < n; i++) sig[i] = (bg[i] / bgr) * bgLevel;
  for (let i = 0; i < x.length; i++) sig[lead + i] += x[i] * gain;

  const rows = [];
  const t0 = LEAD_SEC, t1 = LEAD_SEC + x.length / sr;
  const a = new SoundAnalyzer({
    sampleRate: sr,
    startTime: 0,
    onSecond: (fp, sec) => {
      if (sec.t >= t0 - 0.2 && sec.t + 1 <= t1 + 0.2 && sec.active >= 0.15) rows.push(fp);
    },
  });
  for (let i = 0; i < n; i += 4096) a.push(sig.subarray(i, Math.min(n, i + 4096)));
  return rows.map((fp) => ({ fp, label }));
}

function main() {
  const [dir, , out] = process.argv.slice(2);
  if (!dir || !out) {
    console.log('Usage: node ml/sounds.js <clips dir> --out <rows.json>');
    process.exit(1);
  }
  const index = readFileSync(join(dir, 'index.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  const X = [], y = [], group = [], sr = [];
  const counts = {};
  index.forEach((c, k) => {
    const label = LABEL[c.category] || 'other';
    const buf = readFileSync(join(dir, c.file));
    const data = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    for (const rate of [16000, 48000]) {
      for (const { fp } of rowsForClip({ data, sr: c.sr }, rate, k * 7 + rate, label)) {
        X.push(fp.map((v) => Math.round(v * 1000) / 1000));
        y.push(CLASSES.indexOf(label));
        group.push(c.group);
        sr.push(rate);
        counts[label] = (counts[label] || 0) + 1;
      }
    }
    if (k % 200 === 0) console.log(`${k}/${index.length} clips`, JSON.stringify(counts));
  });
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify({ soundVersion: SOUND_VERSION, names: SOUND_FEATURES, classes: CLASSES, X, y, group, sr }));
  console.log(`wrote ${out}: ${X.length} seconds`, JSON.stringify(counts));
}

main();
