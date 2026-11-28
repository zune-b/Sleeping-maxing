#!/usr/bin/env node
// Download PSG-Audio from its public Hugging Face mirror one patient at a time,
// run the app's analyzer on the bedside microphone ("Mic", 48 kHz), keep only
// the compact night log + expert stages (ml/work/psgaudio/<id>.json) and delete
// the audio. ~3 GB download per patient; nothing large stays on disk.
//
//   node ml/datasets/psgaudio.js [--limit 40] [--jobs 2]
//
// With --sounds, collects training seconds for the sound classifier instead
// (ml/work/psgsounds/<id>.json): seconds inside the hospital's snore events are
// "snore", sounds >= 15 s away from any snore event are "other" (subsampled).
//
// Skips patients whose night is incomplete in the mirror and patients on the
// split-night CPAP protocol (a CPAP machine changes the room's sound).

import { spawn } from 'node:child_process';
import { mkdirSync, existsSync, rmSync, writeFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { analyzeEdf, readLabels, alignLabels, toRecord } from '../prepare.js';
import { rmlToCsv, rmlEvents } from '../rml.js';
import { SOUND_FEATURES, SOUND_VERSION } from '../../web/core/sounds.js';

const REPO = 'https://huggingface.co/datasets/dust-systems/psg-audio';
const SOUNDS = process.argv.includes('--sounds');
const OUT = SOUNDS ? 'ml/work/psgsounds' : 'ml/work/psgaudio';
const TMP = 'ml/data/psgaudio/tmp';

function curl(url, file) {
  return new Promise((resolve, reject) => {
    const p = spawn('curl', ['-sfL', '--retry', '4', '--retry-delay', '5', '-m', '3600', '-o', file, url]);
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`curl ${code} for ${url}`))));
  });
}

async function json(url) {
  const tmp = join(TMP, `list-${process.pid}.json`);
  await curl(url, tmp);
  return JSON.parse(readFileSync(tmp, 'utf8'));
}

const enc = (path) => path.split('/').map(encodeURIComponent).join('/');

async function listPatients() {
  const files = [];
  // The tree API pages its results; walk subdirectories instead of one huge listing.
  for (const dir of ['V3/APNEA_EDF', 'V3/APNEA_RML', 'V2/APNEA_RML', 'V1/APNEA_RML']) {
    const entries = await json(`https://huggingface.co/api/datasets/dust-systems/psg-audio/tree/main/${dir}`);
    for (const e of entries) {
      if (e.type === 'directory') {
        for (const f of await json(`https://huggingface.co/api/datasets/dust-systems/psg-audio/tree/main/${enc(e.path)}`)) files.push(f);
      } else files.push(e);
    }
  }
  const cpap = new Set();
  await curl(`${REPO}/resolve/main/CPAP_pressure.txt`, join(TMP, 'cpap.txt'));
  for (const line of readFileSync(join(TMP, 'cpap.txt'), 'utf8').split('\n')) {
    const n = Number(line.split(/\s+/)[0]);
    if (Number.isInteger(n) && n > 0) cpap.add(n);
  }
  const edf = new Map();
  const rml = new Map();
  for (const f of files) {
    let m = f.path.match(/APNEA_EDF\/(\d+-\d+)\/.*?(\d{3})(?:%5D|\])\.edf$/i);
    if (m) { if (!edf.has(m[1])) edf.set(m[1], []); edf.get(m[1]).push({ n: Number(m[2]), path: f.path }); continue; }
    m = f.path.match(/APNEA_RML\/(\d+-\d+)\.rml$/);
    if (m && !rml.has(m[1])) rml.set(m[1], f.path); // V3 listed first, so it wins
  }
  const out = [];
  for (const [id, segs] of edf) {
    if (!rml.has(id) || cpap.has(Number(id.split('-')[0]))) continue;
    segs.sort((a, b) => a.n - b.n);
    if (segs[0].n !== 1 || segs.some((s, i) => s.n !== i + 1)) continue; // gaps in the night
    out.push({ id, segs: segs.map((s) => s.path), rml: rml.get(id) });
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
}

async function processPatient(p) {
  const out = join(OUT, `psg-${p.id}.json`);
  if (existsSync(out)) return `skip ${p.id}`;
  const dir = join(TMP, p.id);
  mkdirSync(dir, { recursive: true });
  try {
    const t0 = Date.now();
    const files = [];
    for (const [i, seg] of p.segs.entries()) {
      const f = join(dir, `${i + 1}.edf`);
      await curl(`${REPO}/resolve/main/${enc(seg)}`, f);
      files.push(f);
    }
    await curl(`${REPO}/resolve/main/${enc(p.rml)}`, join(dir, 'stages.rml'));
    writeFileSync(join(dir, 'stages.csv'), rmlToCsv(readFileSync(join(dir, 'stages.rml'), 'utf8')));
    const t1 = Date.now();
    if (SOUNDS) return await soundRows(p, files, readFileSync(join(dir, 'stages.rml'), 'utf8'), out, t1 - t0);
    const log = await analyzeEdf(files, 'Mic');
    const y = alignLabels(readLabels(join(dir, 'stages.csv')), log.epochs.length, 0);
    const known = y.filter((c) => c >= 0).length;
    if (known < 120) throw new Error(`only ${known} labeled epochs`);
    writeFileSync(out, JSON.stringify(toRecord(`psg-${p.id}`, 'psg-audio', log, y)));
    return `${p.id}: ${(log.epochs.length / 120).toFixed(1)} h, ${known} labeled epochs (download ${Math.round((t1 - t0) / 1000)} s, analysis ${Math.round((Date.now() - t1) / 1000)} s)`;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

async function soundRows(p, files, xml, out, dlMs) {
  const snores = rmlEvents(xml, ['Snore']);
  const near = (t, margin) => snores.some((e) => t + 1 > e.t - margin && t < e.t + e.dur + margin);
  const inside = (t) => snores.some((e) => t >= e.t + 0.25 && t + 1 <= e.t + e.dur - 0.25);
  const snore = [], other = [];
  await analyzeEdf(files, 'Mic', {
    onSecond: (fp, sec) => {
      if (sec.active < 0.15) return;
      const row = fp.map((v) => Math.round(v * 1000) / 1000);
      if (inside(sec.t)) snore.push(row);
      else if (!near(sec.t, 15)) other.push(row);
    },
  });
  // Keep "other" roughly in proportion so one patient doesn't dominate.
  const keep = Math.min(other.length, 2 * snore.length + 100);
  const step = other.length / Math.max(1, keep);
  const otherKept = Array.from({ length: keep }, (_, i) => other[Math.floor(i * step)]);
  writeFileSync(out, JSON.stringify({ id: p.id, soundVersion: SOUND_VERSION, names: SOUND_FEATURES, snore, other: otherKept }));
  return `${p.id}: ${snore.length} snore s, ${otherKept.length} other s (download ${Math.round(dlMs / 1000)} s)`;
}

async function main() {
  const args = process.argv.slice(2);
  const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? Number(args[i + 1]) : d; };
  const limit = opt('--limit', 40);
  const jobs = opt('--jobs', 2);
  mkdirSync(OUT, { recursive: true });
  mkdirSync(TMP, { recursive: true });
  const patients = (await listPatients()).slice(0, limit);
  console.log(`${patients.length} complete, non-CPAP patients queued`);
  let next = 0;
  const worker = async () => {
    while (next < patients.length) {
      const p = patients[next++];
      try { console.log(await processPatient(p)); }
      catch (err) { console.log(`FAILED ${p.id}: ${err.message}`); }
    }
  };
  await Promise.all(Array.from({ length: jobs }, worker));
  console.log('done');
}

main();
