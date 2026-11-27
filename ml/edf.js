// Minimal streaming reader for EDF/EDF+ files (the standard format for
// polysomnography). Used to pull a microphone channel out of PSG recordings
// (e.g. PSG-Audio stores its ambient and tracheal mics as EDF signals) and
// feed it to SoundAnalyzer without loading hours of audio into memory.
//
// Spec: https://www.edfplus.info/specs/edf.html

import { open } from 'node:fs/promises';

const ascii = (buf, a, n) => buf.toString('latin1', a, a + n).trim();

/** Parse the fixed header and per-signal headers. */
export async function readEdfHeader(file) {
  const fh = await open(file, 'r');
  try {
    const head = Buffer.alloc(256);
    await fh.read(head, 0, 256, 0);
    const ns = Number(ascii(head, 252, 4));
    const sig = Buffer.alloc(ns * 256);
    await fh.read(sig, 0, sig.length, 256);
    const field = (offset, width) => Array.from({ length: ns }, (_, i) => ascii(sig, ns * offset + i * width, width));
    const labels = field(0, 16);
    const physMin = field(104, 8).map(Number);
    const physMax = field(112, 8).map(Number);
    const digMin = field(120, 8).map(Number);
    const digMax = field(128, 8).map(Number);
    const spr = field(216, 8).map(Number);
    const recordSec = Number(ascii(head, 244, 8)) || 1;
    const [dd, mm, yy] = ascii(head, 168, 8).split('.').map(Number);
    const [hh, mi, ss] = ascii(head, 176, 8).split('.').map(Number);
    const year = yy >= 85 ? 1900 + yy : 2000 + yy; // EDF's 1985-2084 clipping rule
    return {
      headerBytes: Number(ascii(head, 184, 8)),
      numRecords: Number(ascii(head, 236, 8)),
      recordSec,
      start: new Date(year, mm - 1, dd, hh, mi, ss), // local wall-clock time, as in the file
      signals: labels.map((label, i) => ({
        label,
        samplesPerRecord: spr[i],
        sampleRate: spr[i] / recordSec,
        physMin: physMin[i], physMax: physMax[i], digMin: digMin[i], digMax: digMax[i],
      })),
    };
  } finally {
    await fh.close();
  }
}

/**
 * Yield one channel as Float32Array chunks (one per data record), scaled to
 * roughly [-1, 1] from the digital range. `match` is a label string or RegExp.
 */
export async function* edfChannel(file, match, header = null) {
  const h = header || await readEdfHeader(file);
  const idx = h.signals.findIndex((s) => (match instanceof RegExp ? match.test(s.label) : s.label === match));
  if (idx < 0) throw new Error(`${file}: no signal matching ${match} (have: ${h.signals.map((s) => s.label).join(', ')})`);
  const before = h.signals.slice(0, idx).reduce((a, s) => a + s.samplesPerRecord, 0);
  const recordSamples = h.signals.reduce((a, s) => a + s.samplesPerRecord, 0);
  const recordBytes = recordSamples * 2;
  const n = h.signals[idx].samplesPerRecord;
  const { digMin, digMax } = h.signals[idx];
  const mid = (digMax + digMin) / 2;
  const half = (digMax - digMin) / 2 || 32768;

  const fh = await open(file, 'r');
  try {
    const perRead = Math.max(1, Math.floor((8 << 20) / recordBytes)); // ~8 MB reads
    const buf = Buffer.alloc(perRead * recordBytes);
    let pos = h.headerBytes;
    let rec = 0;
    const total = h.numRecords > 0 ? h.numRecords : Infinity; // -1 = unknown (still recording)
    while (rec < total) {
      const want = Math.min(perRead, total - rec);
      const { bytesRead } = await fh.read(buf, 0, want * recordBytes, pos);
      const got = Math.floor(bytesRead / recordBytes);
      if (got === 0) break;
      for (let r = 0; r < got; r++) {
        const out = new Float32Array(n);
        const base = r * recordBytes + before * 2;
        for (let k = 0; k < n; k++) out[k] = (buf.readInt16LE(base + 2 * k) - mid) / half;
        yield out;
      }
      rec += got;
      pos += got * recordBytes;
    }
  } finally {
    await fh.close();
  }
}

/** Write a simple EDF file (used by tests and for converting data). */
export function buildEdf({ start = new Date(2020, 0, 1, 22, 0, 0), recordSec = 1, signals }) {
  // signals: [{ label, sampleRate, data: Float32Array in [-1, 1] }]
  const ns = signals.length;
  const pad = (s, w) => String(s).padEnd(w, ' ').slice(0, w);
  const two = (x) => String(x).padStart(2, '0');
  const spr = signals.map((s) => Math.round(s.sampleRate * recordSec));
  const numRecords = Math.min(...signals.map((s, i) => Math.floor(s.data.length / spr[i])));
  let head = pad('0', 8) + pad('X X X X', 80) + pad('Startdate X X X X', 80)
    + `${two(start.getDate())}.${two(start.getMonth() + 1)}.${two(start.getFullYear() % 100)}`
    + `${two(start.getHours())}.${two(start.getMinutes())}.${two(start.getSeconds())}`
    + pad(256 * (ns + 1), 8) + pad('', 44) + pad(numRecords, 8) + pad(recordSec, 8) + pad(ns, 4);
  const cols = [
    (s) => pad(s.label, 16), () => pad('', 80), () => pad('', 8), () => pad(-1, 8), () => pad(1, 8),
    () => pad(-32768, 8), () => pad(32767, 8), () => pad('', 80), (s, i) => pad(spr[i], 8), () => pad('', 32),
  ];
  for (const col of cols) head += signals.map(col).join('');
  const body = Buffer.alloc(numRecords * spr.reduce((a, b) => a + b, 0) * 2);
  let o = 0;
  for (let r = 0; r < numRecords; r++) {
    signals.forEach((s, i) => {
      for (let k = 0; k < spr[i]; k++) {
        const v = Math.max(-1, Math.min(1, s.data[r * spr[i] + k]));
        body.writeInt16LE(Math.round(v * 32767 - 0.5), o);
        o += 2;
      }
    });
  }
  return Buffer.concat([Buffer.from(head, 'latin1'), body]);
}
