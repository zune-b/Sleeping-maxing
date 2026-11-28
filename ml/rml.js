#!/usr/bin/env node
// Sleep stages from Philips Sleepware RML annotation files (used by PSG-Audio).
//
// RML is XML. Expert staging lives under <StagingData><UserStaging>, as stage
// *changes*:  <Stage Type="NonREM2" Start="1230" />  (Start in seconds from the
// start of the recording). This expands them into one row per 30-s epoch.
//
//   node ml/rml.js patient.rml > stages.csv

import { readFileSync } from 'node:fs';

/** @returns {{t: number, type: string}[]} stage changes, sorted */
export function rmlStageChanges(xml, which = 'UserStaging') {
  const block = xml.match(new RegExp(`<${which}[\\s\\S]*?</${which}>`));
  const scope = block ? block[0] : xml;
  const out = [];
  for (const m of scope.matchAll(/<Stage\b([^>]*)\/?>/g)) {
    const type = m[1].match(/Type="([^"]+)"/)?.[1];
    const start = Number(m[1].match(/Start="([^"]+)"/)?.[1]);
    if (type && Number.isFinite(start)) out.push({ t: start, type });
  }
  return out.sort((a, b) => a.t - b.t);
}

/** Scored events of the given types, e.g. ['Snore'] -> [{type, t, dur}] sorted by start. */
export function rmlEvents(xml, types) {
  const out = [];
  for (const m of xml.matchAll(/<Event\b([^>]*)>/g)) {
    const type = m[1].match(/Type="([^"]+)"/)?.[1];
    if (!types.includes(type)) continue;
    const t = Number(m[1].match(/Start="([^"]+)"/)?.[1]);
    const dur = Number(m[1].match(/Duration="([^"]+)"/)?.[1]);
    if (Number.isFinite(t) && Number.isFinite(dur)) out.push({ type, t, dur });
  }
  return out.sort((a, b) => a.t - b.t);
}

/** Recording length in seconds (sum of <Segment><Duration>), or null. */
export function rmlDuration(xml) {
  const ds = [...xml.matchAll(/<Segment>[\s\S]*?<Duration>([\d.]+)<\/Duration>[\s\S]*?<\/Segment>/g)].map((m) => Number(m[1]));
  return ds.length ? ds.reduce((a, b) => a + b, 0) : null;
}

/** One "start_sec,stage" row per 30-s epoch (format read by ml/prepare.js). */
export function rmlToCsv(xml, epochSec = 30) {
  const changes = rmlStageChanges(xml);
  if (!changes.length) throw new Error('no <Stage> elements found');
  const end = rmlDuration(xml) ?? changes[changes.length - 1].t + epochSec;
  const rows = ['start_sec,stage'];
  let k = 0;
  for (let t = changes[0].t; t < end; t += epochSec) {
    while (k + 1 < changes.length && changes[k + 1].t <= t) k++;
    rows.push(`${t},${changes[k].type}`);
  }
  return rows.join('\n') + '\n';
}

if (import.meta.url === `file://${process.argv[1]}`) {
  if (!process.argv[2]) {
    console.error('Usage: node ml/rml.js <file.rml> > stages.csv');
    process.exit(1);
  }
  process.stdout.write(rmlToCsv(readFileSync(process.argv[2], 'utf8')));
}
