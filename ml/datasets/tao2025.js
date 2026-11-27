#!/usr/bin/env node
// Adapter for Tao et al. 2025 (Science Data Bank, DOI 10.57760/sciencedb.19070).
//
// Expected layout after downloading (only these two files per patient are needed):
//   ml/data/tao/01/01_phone.wav
//   ml/data/tao/01/01_sleep_stage.csv   columns: epoch, clock time (hh:mm:ss.ms), stage (W/N1/N2/N3/R)
//
//   node ml/datasets/tao2025.js ml/data/tao     -> writes stages CSVs + manifest.jsonl
//
// The phone recording is assumed to start with the first scored epoch (the
// dataset describes the recordings as synchronized with the PSG). If a night
// needs a shift, add "offsetSec" to its manifest line.

import { readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

/** Clock times -> seconds from the first row, handling the midnight rollover. */
export function stageCsvToRows(text) {
  const rows = [];
  let first = null, prev = null, dayShift = 0;
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(/(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)\s*[,;\t]\s*"?([A-Za-z0-9]+)"?\s*$/);
    if (!m) continue;
    let t = Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
    if (prev !== null && t + dayShift < prev - 12 * 3600) dayShift += 24 * 3600;
    t += dayShift;
    prev = t;
    if (first === null) first = t;
    rows.push({ t: t - first, stage: m[4] });
  }
  return rows;
}

function main(dir) {
  const lines = [];
  for (const id of readdirSync(dir).filter((d) => /^\d+$/.test(d)).sort()) {
    const audio = join(dir, id, `${id}_phone.wav`);
    const stages = join(dir, id, `${id}_sleep_stage.csv`);
    if (!existsSync(audio) || !existsSync(stages)) { console.error(`skip ${id}: missing phone.wav or sleep_stage.csv`); continue; }
    const rows = stageCsvToRows(readFileSync(stages, 'utf8'));
    if (rows.length < 60) { console.error(`skip ${id}: only ${rows.length} stage rows`); continue; }
    const labels = join(dir, id, `${id}_labels.csv`);
    writeFileSync(labels, ['start_sec,stage', ...rows.map((r) => `${r.t},${r.stage}`)].join('\n') + '\n');
    lines.push(JSON.stringify({ id: `tao-${id}`, audio, labels, offsetSec: 0, source: 'tao2025' }));
  }
  writeFileSync(join(dir, 'manifest.jsonl'), lines.join('\n') + '\n');
  console.log(`${lines.length} nights -> ${join(dir, 'manifest.jsonl')}`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  if (!process.argv[2]) { console.error('Usage: node ml/datasets/tao2025.js <dataset dir>'); process.exit(1); }
  main(process.argv[2]);
}
