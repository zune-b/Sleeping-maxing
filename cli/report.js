// Plain-text sleep report for the terminal.

import { fmtH } from '../web/core/night.js';

const ROW = { wake: 0, rem: 1, light: 2, deep: 3 };
const LABEL = ['Awake', 'REM  ', 'Light', 'Deep '];

function time(ms) {
  return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function hypnogram(epochs, width = 72) {
  if (!epochs.length) return '';
  const per = Math.max(1, Math.ceil(epochs.length / width));
  const cols = Math.ceil(epochs.length / per);
  const grid = LABEL.map(() => new Array(cols).fill(' '));
  for (let c = 0; c < cols; c++) {
    const slice = epochs.slice(c * per, (c + 1) * per);
    const counts = {};
    for (const e of slice) counts[e.stage] = (counts[e.stage] || 0) + 1;
    const stage = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
    if (stage === 'gap') { for (const g of grid) g[c] = '·'; continue; }
    grid[ROW[stage]][c] = '█';
  }
  const snore = new Array(cols).fill(' ');
  for (let c = 0; c < cols; c++) {
    const s = epochs.slice(c * per, (c + 1) * per).reduce((a, e) => a + e.snoreSec, 0);
    if (s > 3 * per) snore[c] = '~';
  }
  const lines = grid.map((g, r) => `  ${LABEL[r]} │${g.join('')}`);
  lines.push(`  Snore │${snore.join('')}`);
  const first = time(epochs[0].t);
  const last = time(epochs[epochs.length - 1].t);
  lines.push(`        └${'─'.repeat(cols)}`);
  lines.push(`         ${first}${' '.repeat(Math.max(1, cols - first.length - last.length))}${last}`);
  return lines.join('\n');
}

function bar(score, width = 20) {
  const n = Math.round((score / 100) * width);
  return '█'.repeat(n) + '░'.repeat(width - n);
}

export function renderReport(r) {
  const m = r.metrics;
  const out = [];
  out.push('');
  out.push(`  SLEEP SCORE  ${r.score.total}/100  (${r.score.rating})`);
  out.push(`  ${new Date(r.start).toDateString()}  ${time(r.start)} → ${time(r.end)}`);
  out.push('');
  out.push(hypnogram(r.epochs));
  out.push('');
  out.push(`  Asleep        ${fmtH(m.asleepMin)}   (in bed ${fmtH(m.inBedMin)}, efficiency ${Math.round(m.efficiency * 100)}%)`);
  if (m.sleepOnset) out.push(`  Fell asleep   ${time(m.sleepOnset)}  after ${Math.round(m.latencyMin)} min; woke ${time(m.wakeUp)}`);
  out.push(`  Stages        deep ${fmtH(m.deepMin)} (${m.deepPct}%) · light ${fmtH(m.lightMin)} (${m.lightPct}%) · REM ${fmtH(m.remMin)} (${m.remPct}%)`);
  out.push(`  Awakenings    ${m.awakenings}  (${Math.round(m.wasoMin)} min awake after falling asleep)`);
  out.push(`  Movements     ${m.movementsPerHour} per hour asleep · ${m.cycles} sleep cycles`);
  out.push(`  Snoring       ${m.snoreMin} min (${m.snorePct}% of sleep)`);
  if (m.breathRate) out.push(`  Breathing     ~${m.breathRate} breaths/min`);
  out.push(`  Room          median ${m.roomDb} dBFS, ${m.noiseEvents} long noises${m.gapMin ? `, ${m.gapMin} min not recorded` : ''}`);
  out.push('');
  out.push('  Score breakdown');
  for (const p of r.score.parts) {
    out.push(`    ${p.label.padEnd(20)} ${bar(p.score)} ${String(p.score).padStart(3)}  ×${p.weight}%`);
  }
  out.push('');
  for (const tip of r.insights) out.push(`  • ${tip}`);
  out.push('');
  out.push(r.staging?.method === 'model'
    ? `  Stages: ML model (${r.staging.trainedOn})`
    : '  Stages: built-in rules (no trained model found)');
  return out.join('\n');
}
