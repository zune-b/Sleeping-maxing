// Canvas charts: hypnogram and the night's sound timeline.

import { eventKind } from './core/analyzer.js';

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export const STAGE_ROWS = ['wake', 'rem', 'light', 'deep'];
export const STAGE_LABELS = { wake: 'Awake', rem: 'REM', light: 'Light', deep: 'Deep' };

function setup(canvas, height) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const g = canvas.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, height);
  return { g, w, h: height };
}

function hourTicks(g, start, end, x0, x1, y, color) {
  const span = end - start;
  if (span <= 0) return;
  g.fillStyle = color;
  g.font = '11px system-ui, -apple-system, sans-serif';
  g.textBaseline = 'top';
  const first = new Date(start);
  first.setMinutes(0, 0, 0);
  let t = first.getTime() + 3600e3;
  const stepH = span > 9 * 3600e3 ? 2 : 1;
  let lastX = -Infinity;
  while (t < end) {
    const x = x0 + ((t - start) / span) * (x1 - x0);
    const label = new Date(t).toLocaleTimeString([], { hour: 'numeric' });
    const tw = g.measureText(label).width;
    if (x - tw / 2 > lastX + 8 && x + tw / 2 < x1) {
      g.fillText(label, x - tw / 2, y);
      lastX = x + tw / 2;
    }
    t += stepH * 3600e3;
  }
}

export function drawHypnogram(canvas, result) {
  const { g, w, h } = setup(canvas, 168);
  const ep = result.epochs;
  if (!ep.length) return;
  const left = 48, right = w - 4, top = 6, axis = 18;
  const rowH = (h - top - axis) / STAGE_ROWS.length;
  const span = result.end - result.start;
  const xOf = (t) => left + ((t - result.start) / span) * (right - left);
  const epochMs = ep.length > 1 ? ep[1].t - ep[0].t : 30000;

  g.font = '12px system-ui, -apple-system, sans-serif';
  g.textBaseline = 'middle';
  STAGE_ROWS.forEach((s, r) => {
    const y = top + r * rowH;
    g.fillStyle = css('--grid');
    g.fillRect(left, y + rowH - 1, right - left, 1);
    g.fillStyle = css('--muted');
    g.fillText(STAGE_LABELS[s], 0, y + rowH / 2);
  });

  // Runs of the same stage as rounded blocks, joined by thin connectors.
  let prev = null;
  for (let i = 0; i < ep.length;) {
    let j = i;
    while (j + 1 < ep.length && ep[j + 1].stage === ep[i].stage) j++;
    const s = ep[i].stage;
    const x = xOf(ep[i].t);
    const x2 = xOf(ep[j].t + epochMs);
    if (s === 'gap') {
      g.fillStyle = css('--grid');
      g.fillRect(x, top, Math.max(1, x2 - x), h - top - axis);
      prev = null;
    } else {
      const r = STAGE_ROWS.indexOf(s);
      const y = top + r * rowH + rowH * 0.18;
      const bh = rowH * 0.64;
      g.fillStyle = css(`--stage-${s}`);
      roundRect(g, x, y, Math.max(1.5, x2 - x), bh, Math.min(4, (x2 - x) / 2));
      if (prev) {
        const py = top + prev.r * rowH + rowH / 2;
        const cy = top + r * rowH + rowH / 2;
        g.fillStyle = css('--connector');
        g.fillRect(x - 0.5, Math.min(py, cy), 1, Math.abs(cy - py));
      }
      prev = { r };
    }
    i = j + 1;
  }
  hourTicks(g, result.start, result.end, left, right, h - axis + 4, css('--muted'));
}

export function drawSound(canvas, result, log) {
  const { g, w, h } = setup(canvas, 120);
  const ep = result.epochs;
  if (!ep.length) return;
  const left = 48, right = w - 4, top = 14, axis = 18;
  const span = result.end - result.start;
  const xOf = (t) => left + ((t - result.start) / span) * (right - left);
  const dbs = ep.map((e) => e.db).filter((x) => x !== null);
  if (!dbs.length) return;
  const lo = Math.min(...dbs), hi = Math.max(lo + 12, Math.max(...dbs));
  const base = h - axis;
  const bw = Math.max(1, (right - left) / ep.length);

  g.fillStyle = css('--muted');
  g.font = '12px system-ui, -apple-system, sans-serif';
  g.textBaseline = 'middle';
  g.fillText('Sound', 0, top + (base - top) / 2);

  for (const e of ep) {
    if (e.db === null) continue;
    const v = (e.db - lo) / (hi - lo);
    const bh = Math.max(1, v * (base - top - 8));
    g.fillStyle = e.snoreSec >= 3 ? css('--snore') : css('--sound');
    g.fillRect(xOf(e.t), base - bh, Math.max(1, bw - 0.5), bh);
  }
  // Movement ticks along the top.
  g.fillStyle = css('--stage-wake');
  for (const ev of log.events) {
    if (eventKind(ev) !== 'movement') continue;
    const x = xOf(result.start + ev.t * 1000);
    g.fillRect(x, 2, 1.5, 6);
  }
  hourTicks(g, result.start, result.end, left, right, h - axis + 4, css('--muted'));
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  if (g.roundRect) g.roundRect(x, y, w, h, Math.max(0, r));
  else g.rect(x, y, w, h);
  g.fill();
}
