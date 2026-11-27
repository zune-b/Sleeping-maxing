#!/usr/bin/env node
// Score an overnight audio recording (e.g. an iPhone Voice Memo) from the
// command line. Requires ffmpeg on PATH.
//
//   node cli/analyze.js night.m4a [--start 2026-11-26T23:10] [--target 8] [--json out.json]

import { spawn, execFileSync } from 'node:child_process';
import { statSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { SoundAnalyzer } from '../web/core/analyzer.js';
import { analyzeNight } from '../web/core/night.js';
import { renderReport } from './report.js';

const SAMPLE_RATE = 16000;
const DEFAULT_MODEL = new URL('../web/models/stager.json', import.meta.url);

function loadModelFile(path) {
  const file = path || (existsSync(DEFAULT_MODEL) ? DEFAULT_MODEL : null);
  if (!file) return null;
  const m = JSON.parse(readFileSync(file, 'utf8'));
  if (m.meta?.synthetic && !path) return null; // never use a synthetic test model by default
  return m;
}

function parseArgs(argv) {
  const args = { file: null, start: null, target: 8, json: null, model: null, rules: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--start') args.start = argv[++i];
    else if (a === '--target') args.target = Number(argv[++i]);
    else if (a === '--json') args.json = argv[++i];
    else if (a === '--model') args.model = argv[++i];
    else if (a === '--rules') args.rules = true;
    else if (a === '-h' || a === '--help') args.help = true;
    else if (!args.file) args.file = a;
    else throw new Error(`Unexpected argument: ${a}`);
  }
  return args;
}

function probe(file) {
  try {
    const out = execFileSync('ffprobe', [
      '-v', 'error', '-show_entries', 'format=duration:format_tags=creation_time',
      '-of', 'json', file,
    ]).toString();
    const f = JSON.parse(out).format || {};
    return { duration: Number(f.duration) || null, created: f.tags?.creation_time || null };
  } catch {
    return { duration: null, created: null };
  }
}

function startTimeFor(file, args) {
  if (args.start) {
    const t = Date.parse(args.start);
    if (Number.isNaN(t)) throw new Error(`Could not parse --start ${args.start}`);
    return t;
  }
  const { duration, created } = probe(file);
  if (created && !Number.isNaN(Date.parse(created))) return Date.parse(created);
  // Fall back to: file was last written when the recording ended.
  const end = statSync(file).mtimeMs;
  return duration ? end - duration * 1000 : end;
}

export function analyzeFile(file, { startTime, onProgress } = {}) {
  return new Promise((resolve, reject) => {
    const analyzer = new SoundAnalyzer({ sampleRate: SAMPLE_RATE, startTime });
    const ff = spawn('ffmpeg', [
      '-v', 'error', '-i', file, '-vn', '-ac', '1', '-ar', String(SAMPLE_RATE), '-f', 'f32le', '-',
    ]);
    let rest = Buffer.alloc(0);
    let lastReport = 0;
    let stderr = '';
    ff.stdout.on('data', (chunk) => {
      const buf = rest.length ? Buffer.concat([rest, chunk]) : chunk;
      const usable = buf.length - (buf.length % 4);
      const copy = new Float32Array(usable / 4);
      Buffer.from(copy.buffer).set(buf.subarray(0, usable));
      rest = buf.subarray(usable);
      analyzer.push(copy);
      if (onProgress && analyzer.t - lastReport >= 600) {
        lastReport = analyzer.t;
        onProgress(analyzer.t);
      }
    });
    ff.stderr.on('data', (d) => { stderr += d; });
    ff.on('error', (err) => reject(new Error(`Could not start ffmpeg (${err.message}). Is it installed?`)));
    ff.on('close', (code) => {
      if (code !== 0) return reject(new Error(`ffmpeg failed: ${stderr.trim()}`));
      resolve(analyzer.finish());
    });
  });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help || !args.file) {
    console.log('Usage: node cli/analyze.js <recording> [--start ISO-time] [--target hours] [--json out.json] [--model model.json | --rules]');
    process.exit(args.file ? 0 : 1);
  }
  const startTime = startTimeFor(args.file, args);
  const t0 = Date.now();
  const log = await analyzeFile(args.file, {
    startTime,
    onProgress: (sec) => process.stderr.write(`\r  analyzed ${(sec / 3600).toFixed(1)} h of audio…`),
  });
  process.stderr.write(`\r  analyzed ${((log.end - log.start) / 3.6e6).toFixed(2)} h in ${((Date.now() - t0) / 1000).toFixed(0)} s\n`);
  const model = args.rules ? null : loadModelFile(args.model);
  const result = analyzeNight(log, { targetSleepHours: args.target, model });
  console.log(renderReport(result));
  if (args.json) {
    writeFileSync(args.json, JSON.stringify({ log, result }));
    console.log(`\nSaved ${args.json}. Import it in the web app to see the full charts.`);
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((err) => {
    console.error(err.message);
    process.exit(1);
  });
}
