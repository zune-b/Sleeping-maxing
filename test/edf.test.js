import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { buildEdf, readEdfHeader, edfChannel } from '../ml/edf.js';
import { analyzeEdf } from '../ml/prepare.js';
import { plan, synthesize, SR } from './synth.js';

test('EDF round trip: header, channel selection and scaling', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'edf-'));
  const n = 3 * 100;
  const tone = Float32Array.from({ length: n }, (_, i) => 0.5 * Math.sin(i / 5));
  const ramp = Float32Array.from({ length: 3 * 10 }, (_, i) => i / 30);
  const file = join(dir, 'a.edf');
  writeFileSync(file, buildEdf({ signals: [{ label: 'SpO2', sampleRate: 10, data: ramp }, { label: 'Mic', sampleRate: 100, data: tone }] }));
  const h = await readEdfHeader(file);
  assert.equal(h.numRecords, 3);
  assert.deepEqual(h.signals.map((s) => s.label), ['SpO2', 'Mic']);
  assert.equal(h.signals[1].sampleRate, 100);
  assert.equal(h.start.getHours(), 22);
  const out = [];
  for await (const c of edfChannel(file, /mic/i, h)) out.push(...c);
  assert.equal(out.length, n);
  out.forEach((v, i) => assert.ok(Math.abs(v - tone[i]) < 1e-4));
});

test('analyzer runs on audio stored across several EDF files', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'edf-'));
  const chunks = [];
  synthesize(plan([['light', 2]], 5), (b) => chunks.push(Float32Array.from(b)));
  const half = chunks.length / 2;
  const files = [0, 1].map((k) => {
    const data = Float32Array.from(chunks.slice(k * half, (k + 1) * half).flatMap((c) => Array.from(c)));
    const f = join(dir, `night[00${k + 1}].edf`);
    writeFileSync(f, buildEdf({ signals: [{ label: 'Mic', sampleRate: SR, data }] }));
    return f;
  });
  const log = await analyzeEdf(files, 'Mic');
  assert.equal(log.epochs.length, 4); // 2 minutes = 4 epochs, continuous across files
  assert.ok(log.epochs.every((e) => !e.gap));
});

test('RML staging becomes one row per 30-s epoch', async () => {
  const { rmlToCsv } = await import('../ml/rml.js');
  const { normStage } = await import('../ml/prepare.js');
  const xml = `<PatientStudy><Acquisition><Sessions><Session><Segments>
    <Segment><StartTime>2020-01-01T22:00:00</StartTime><Duration>150</Duration></Segment>
    </Segments></Session></Sessions></Acquisition>
    <ScoringData><Events><Event Type="ObstructiveApnea" Start="40" Duration="12"/></Events></ScoringData>
    <StagingData><UserStaging><NeuroAdultAASMStaging>
      <Stage Type="Wake" Start="0" /><Stage Type="NonREM2" Start="60" /><Stage Type="REM" Start="120" />
    </NeuroAdultAASMStaging></UserStaging><MachineStaging><Stage Type="Wake" Start="0" /></MachineStaging></StagingData>
  </PatientStudy>`;
  const rows = rmlToCsv(xml).trim().split('\n');
  assert.deepEqual(rows, ['start_sec,stage', '0,Wake', '30,Wake', '60,NonREM2', '90,NonREM2', '120,REM']);
  assert.deepEqual(['Wake', 'NonREM1', 'NonREM2', 'NonREM3', 'REM', 'Unscored'].map(normStage),
    ['wake', 'light', 'light', 'deep', 'rem', null]);
});

test('Tao 2025 stage file: clock times become seconds, across midnight', async () => {
  const { stageCsvToRows } = await import('../ml/datasets/tao2025.js');
  const csv = 'position (epoch),absolute position (hh:mm:ss.ms),Default Staging Set ("stage")\n'
    + '1,23:59:00.000,W\n2,23:59:30.000,N1\n3,00:00:00.000,N2\n4,00:00:30.000,R\n';
  assert.deepEqual(stageCsvToRows(csv), [
    { t: 0, stage: 'W' }, { t: 30, stage: 'N1' }, { t: 60, stage: 'N2' }, { t: 90, stage: 'R' },
  ]);
});
