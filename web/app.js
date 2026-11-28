import { analyzeNight, fmtH } from './core/night.js';
import { loadModel } from './core/model.js';
import { eventKind } from './core/analyzer.js';
import { SOUND_VERSION } from './core/sounds.js';
import { NightRecorder, Chime } from './recorder.js';
import { drawHypnogram, drawSound, STAGE_ROWS, STAGE_LABELS } from './charts.js';
import * as store from './store.js';

const $ = (id) => document.getElementById(id);

// Trained sleep-stage model (see ml/). If the file isn't there, the app uses
// its built-in rules. Synthetic test models are never used.
let model = null;
const modelReady = loadModel('models/stager.json').then((m) => {
  model = m && !m.meta?.synthetic ? m : null;
  return model;
});
// Sound classifier (snore / cough / talk), run live while recording.
let soundModel = null;
loadModel('models/sounds.json').then((m) => {
  soundModel = m && m.kind === 'sounds' && m.soundVersion === SOUND_VERSION ? m : null;
});
const analyze = (log, goal) => analyzeNight(log, { targetSleepHours: goal, model });
const views = ['home', 'night', 'alarm', 'result'];

function show(view) {
  for (const v of views) $(v).hidden = v !== view;
  document.body.style.background = view === 'night' ? '#000' : '';
  window.scrollTo(0, 0);
}

// Big night clock: no AM/PM so it fits on one line.
const clockFmt = (ms) => new Intl.DateTimeFormat([], { hour: 'numeric', minute: '2-digit' })
  .formatToParts(new Date(ms)).filter((p) => p.type !== 'dayPeriod').map((p) => p.value).join('').trim();
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const timeFmt = (ms) => new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const dateFmt = (ms) => {
  // A night belongs to the evening it started (before 4 am counts as the previous day).
  const d = new Date(ms - 4 * 3600e3);
  return d.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' });
};
const scoreColor = (s) => (s >= 85 ? 'var(--good)' : s >= 70 ? 'var(--accent)' : s >= 55 ? 'var(--ok)' : 'var(--bad)');

// ------------------------------------------------------------------ settings

const settings = {
  get goal() { return Number($('goal').value); },
  get alarmOn() { return $('alarm-on').checked; },
  get alarmTime() { return $('alarm-time').value; },
  get alarmWindow() { return Number($('alarm-window').value); },
};

function loadSettings() {
  $('goal').value = String(store.getSetting('goal', 8));
  $('alarm-on').checked = store.getSetting('alarmOn', false);
  $('alarm-time').value = store.getSetting('alarmTime', '07:00');
  $('alarm-window').value = String(store.getSetting('alarmWindow', 30));
  $('alarm-fields').hidden = !$('alarm-on').checked;
  const save = () => {
    store.setSetting('goal', settings.goal);
    store.setSetting('alarmOn', settings.alarmOn);
    store.setSetting('alarmTime', settings.alarmTime);
    store.setSetting('alarmWindow', settings.alarmWindow);
    $('alarm-fields').hidden = !settings.alarmOn;
  };
  for (const id of ['goal', 'alarm-on', 'alarm-time', 'alarm-window']) $(id).addEventListener('change', save);
}

// ------------------------------------------------------------------ home

async function renderHome() {
  const nights = await store.listNights();
  const list = $('history');
  list.replaceChildren();
  if (!nights.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = 'Your nights will show up here.';
    list.append(li);
  }
  for (const n of nights) {
    const li = document.createElement('li');
    li.innerHTML = `
      <span class="pill" style="color:${scoreColor(n.score)}">${n.score}</span>
      <span class="h-main">
        <div class="h-date"></div>
        <div class="h-sub"></div>
      </span>
      <span class="chev" aria-hidden="true">›</span>`;
    li.querySelector('.h-date').textContent = dateFmt(n.start);
    li.querySelector('.h-sub').textContent = `${fmtH(n.asleepMin)} asleep · ${timeFmt(n.start)}–${timeFmt(n.end)}`;
    li.addEventListener('click', () => openNight(n.id));
    list.append(li);
  }

  const hero = $('last-night');
  if (nights.length) {
    const n = nights[0];
    hero.hidden = false;
    hero.innerHTML = `
      <div class="ring">${ringSvg(n.score)}</div>
      <div class="hero-text">
        <div class="label">Last night · ${dateFmt(n.start)}</div>
        <div class="big"></div>
        <div class="label">${fmtH(n.asleepMin)} asleep</div>
      </div>
      <span class="chev" aria-hidden="true">›</span>`;
    hero.querySelector('.big').textContent = n.rating;
    hero.onclick = () => openNight(n.id);
  } else {
    hero.hidden = true;
  }

  const current = await store.kvGet('current').catch(() => null);
  if (current && !recorder?.running) {
    const log = current.log;
    $('resume').hidden = false;
    const mins = Math.round((log.end - log.start) / 60000);
    $('resume-text').textContent =
      `A recording started at ${timeFmt(log.start)} stopped after ${fmtH(mins)}, probably because the page was closed or reloaded.`;
  } else {
    $('resume').hidden = true;
  }
}

function ringSvg(score) {
  const r = 52, c = 2 * Math.PI * r;
  const frac = Math.max(0, Math.min(1, score / 100));
  return `<svg viewBox="0 0 132 132" role="img" aria-label="Sleep score ${score} of 100">
    <circle cx="66" cy="66" r="${r}" fill="none" stroke="var(--surface-2)" stroke-width="12"/>
    <circle cx="66" cy="66" r="${r}" fill="none" stroke="${scoreColor(score)}" stroke-width="12"
      stroke-linecap="round" stroke-dasharray="${c * frac} ${c}" transform="rotate(-90 66 66)"/>
    <text x="66" y="70" text-anchor="middle" class="num">${score}</text>
    <text x="66" y="90" text-anchor="middle" class="of">of 100</text>
  </svg>`;
}

// ------------------------------------------------------------------ night

let recorder = null;
let uiTimer = null;
let alarmPlan = null;
let dimTimer = null;

function planAlarm(startMs) {
  if (!settings.alarmOn) return null;
  const [h, m] = settings.alarmTime.split(':').map(Number);
  const t = new Date(startMs);
  t.setHours(h, m, 0, 0);
  if (t.getTime() <= startMs + 30 * 60e3) t.setDate(t.getDate() + 1);
  return { at: t.getTime(), from: t.getTime() - settings.alarmWindow * 60e3 };
}

async function startNight(resumeFrom = null) {
  $('btn-start').disabled = true;
  recorder = new NightRecorder({
    soundModel,
    onEpoch: (_ep, _i, analyzer) => {
      store.kvSet('current', { log: analyzer.snapshot(), goal: settings.goal, alarm: alarmPlan }).catch(() => {});
    },
    onStatus: (s) => {
      const el = $('status');
      el.classList.toggle('warn', s === 'interrupted');
      el.textContent = s === 'interrupted' ? 'Microphone paused, trying to resume…' : '';
    },
  });
  try {
    await recorder.start({ resumeFrom });
  } catch (err) {
    recorder = null;
    $('btn-start').disabled = false;
    alert(err.name === 'NotAllowedError'
      ? 'Microphone access was blocked. Allow it for this site (Settings › Safari › Microphone, or the aA menu) and try again.'
      : `Could not start recording: ${err.message}`);
    return;
  }
  alarmPlan = resumeFrom ? null : planAlarm(Date.now());
  $('resume').hidden = true;
  show('night');
  $('night').classList.remove('dim');
  scheduleDim();
  if (!recorder.hasWakeLock) {
    $('status').textContent = 'Screen may auto-lock. Set Settings › Display & Brightness › Auto-Lock to Never tonight.';
  }
  $('alarm-info').textContent = alarmPlan
    ? `Alarm ${timeFmt(alarmPlan.from)}–${timeFmt(alarmPlan.at)}`
    : '';
  tick();
  uiTimer = setInterval(tick, 1000);
}

function tick() {
  if (!recorder?.running) return;
  const a = recorder.analyzer;
  const s = a.stats();
  $('clock').textContent = clockFmt(Date.now());
  $('elapsed').textContent = s.elapsedSec < 10
    ? 'Calibrating to your room…'
    : `Recording · ${fmtH(s.elapsedSec / 60)}`;
  const lvl = Math.max(0, Math.min(1, (s.level - (s.floor ?? -90) + 3) / 30));
  $('meter-fill').style.width = `${lvl * 100}%`;
  $('c-counts').textContent = s.soundSec
    ? `${plural(s.counts.movement, 'movement')} · snoring ${fmtH(s.soundSec.snore / 60)} · talking ${fmtH(s.soundSec.talk / 60)}`
    : `${plural(s.counts.movement, 'movement')} · ${plural(s.counts.snore, 'snore')}`;
  checkAlarm(a);
}

function checkAlarm(a) {
  if (!alarmPlan) return;
  const now = Date.now();
  if (now >= alarmPlan.at) return fireAlarm('Your wake-up time.');
  if (now < alarmPlan.from) return;
  // Inside the window: ring when you stir (movement in the last minute, no snoring).
  const since = a.t - 60;
  const recent = a.events.filter((e) => e.t >= since);
  const moved = recent.some((e) => eventKind(e) === 'movement');
  const snoring = recent.some((e) => e.type === 'snore');
  if (moved && !snoring) fireAlarm('You were stirring in light sleep, so we woke you a little early.');
}

async function fireAlarm(reason) {
  alarmPlan = null;
  const log = await finishNight();
  show('alarm');
  $('alarm-reason').textContent = reason;
  $('alarm-clock').textContent = clockFmt(Date.now());
  const chime = new Chime();
  await chime.start().catch(() => {});
  $('btn-alarm-stop').onclick = async () => {
    await chime.stop();
    if (log) openNight(String(log.start));
    else { show('home'); renderHome(); }
  };
}

async function finishNight() {
  clearInterval(uiTimer);
  clearTimeout(dimTimer);
  const log = await recorder.stop();
  recorder = null;
  $('btn-start').disabled = false;
  const short = log && log.end - log.start < 15 * 60e3;
  if (short && !confirm('That recording was under 15 minutes. Save it anyway?')) {
    await store.kvDelete('current').catch(() => {});
    return null;
  }
  if (log) await saveLog(log, settings.goal);
  await store.kvDelete('current').catch(() => {});
  return log;
}

async function saveLog(log, goal) {
  await modelReady;
  const r = analyze(log, goal);
  const night = {
    id: String(log.start),
    log,
    goal,
    summary: {
      start: log.start,
      end: log.end,
      score: r.score.total,
      rating: r.score.rating,
      asleepMin: r.metrics.asleepMin,
    },
  };
  await store.saveNight(night);
  return night;
}

function scheduleDim() {
  clearTimeout(dimTimer);
  dimTimer = setTimeout(() => $('night').classList.add('dim'), 20000);
}

function setupHoldToStop() {
  const btn = $('btn-stop');
  let timer = null;
  const cancel = () => { clearTimeout(timer); btn.classList.remove('holding'); };
  btn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    btn.classList.add('holding');
    timer = setTimeout(async () => {
      cancel();
      const log = await finishNight();
      if (log) openNight(String(log.start));
      else { show('home'); renderHome(); }
    }, 1200);
  });
  for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) btn.addEventListener(ev, cancel);
  btn.addEventListener('contextmenu', (e) => e.preventDefault());

  $('night').addEventListener('click', (e) => {
    if (e.target.closest('#btn-stop')) return;
    $('night').classList.toggle('dim');
    if (!$('night').classList.contains('dim')) scheduleDim();
  });
}

// ------------------------------------------------------------------ result

let currentNight = null;

async function openNight(id) {
  const night = await store.getNight(id);
  if (!night) return;
  currentNight = night;
  await modelReady;
  show('result');
  const r = renderResult(night);
  // Scores are recomputed on open (the model or rules may have improved since
  // the night was saved); keep the history list in step.
  if (night.summary.score !== r.score.total || night.summary.asleepMin !== r.metrics.asleepMin) {
    night.summary = { ...night.summary, score: r.score.total, rating: r.score.rating, asleepMin: r.metrics.asleepMin };
    store.saveNight(night).catch(() => {});
  }
}

function renderResult(night) {
  const r = analyze(night.log, night.goal ?? settings.goal);
  const m = r.metrics;
  $('res-date').textContent = dateFmt(r.start);
  $('ring').innerHTML = ringSvg(r.score.total);
  $('res-rating').textContent = r.score.rating;
  $('res-rating').style.color = scoreColor(r.score.total);
  $('res-times').textContent = m.sleepOnset
    ? `Asleep ${timeFmt(m.sleepOnset)} · up ${timeFmt(m.wakeUp)}`
    : `${timeFmt(r.start)}–${timeFmt(r.end)}`;
  $('res-asleep').textContent = `${fmtH(m.asleepMin)} asleep`;

  requestAnimationFrame(() => {
    drawHypnogram($('hypno'), r);
    drawSound($('sound'), r, night.log);
  });

  const mins = { wake: m.wasoMin + m.latencyMin, rem: m.remMin, light: m.lightMin, deep: m.deepMin };
  const pct = { wake: null, rem: m.remPct, light: m.lightPct, deep: m.deepPct };
  $('stage-bars').innerHTML = STAGE_ROWS.map((s) => `
    <div class="sb">
      <div class="sb-top"><i class="sw" style="background:var(--stage-${s})"></i>${STAGE_LABELS[s]}</div>
      <div class="sb-val">${fmtH(mins[s])}</div>
      <div class="sb-pct">${pct[s] === null ? 'in bed' : `${Math.round(pct[s])}% of sleep`}</div>
    </div>`).join('');

  $('parts').innerHTML = r.score.parts.map((p) => `
    <div>
      <div class="part-head"><span>${p.label}<span class="w">${p.weight}%</span></span><span class="v">${p.score}</span></div>
      <div class="bar"><i style="width:${p.score}%;background:${scoreColor(p.score)}"></i></div>
    </div>`).join('');

  const rows = [
    ['Time in bed', fmtH(m.inBedMin)],
    ['Efficiency', `${Math.round(m.efficiency * 100)}%`],
    ['Fell asleep in', `${Math.round(m.latencyMin)} min`],
    ['Awakenings', `${m.awakenings} (${Math.round(m.wasoMin)} min)`],
    ['Movements', `${m.movementsPerHour} / hour`],
    ['Sleep cycles', String(m.cycles)],
    ['Snoring', `${m.snoreMin} min (${m.snorePct}%)`],
    ['Breathing', m.breathRate ? `~${m.breathRate} / min` : '—'],
    ['Long noises', String(m.noiseEvents)],
    ...(m.soundModel ? [
      ['Talking while asleep', m.talkMin ? fmtH(m.talkMin) : 'none'],
      ['Coughing', m.coughSec ? `${m.coughSec} s` : 'none'],
    ] : []),
    ['Not recorded', m.gapMin ? `${Math.round(m.gapMin)} min` : 'none'],
  ];
  $('metrics').innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');

  $('staging-note').textContent = r.staging.method === 'hybrid'
    ? `Asleep vs awake from a model trained on ${r.staging.trainedOn}; light / deep / REM from movement, breathing rhythm and sleep-cycle timing. Treat stages as a trend, not a diagnosis.`
    : r.staging.method === 'model'
    ? `Stages from a model trained on ${r.staging.trainedOn}${model?.meta?.cv
      ? `; it agreed with expert-scored sleep studies ${Math.round(model.meta.cv.accuracy * 100)}% of the time in validation`
      : ''}. Treat them as a trend, not a diagnosis.`
    : 'Stages are estimated from movement, breathing rhythm and typical sleep-cycle timing. Treat them as a trend, not a diagnosis.';

  const ul = $('insights');
  ul.replaceChildren(...r.insights.map((t) => Object.assign(document.createElement('li'), { textContent: t })));
  return r;
}

// ------------------------------------------------------------------ import / export

function download(name, data) {
  const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

async function importFile(file) {
  try {
    const data = JSON.parse(await file.text());
    const log = data.log || data;
    if (!Array.isArray(log.epochs) || !Array.isArray(log.events) || !log.start) throw new Error('not a night file');
    const night = await saveLog(log, settings.goal);
    await renderHome();
    openNight(night.id);
  } catch (err) {
    alert(`Could not import that file (${err.message}). Use a .json exported from this app or from cli/analyze.js --json.`);
  }
}

// ------------------------------------------------------------------ wiring

function init() {
  loadSettings();
  setupHoldToStop();

  $('btn-start').addEventListener('click', () => startNight());
  $('btn-about').addEventListener('click', () => $('about').showModal());
  $('btn-back').addEventListener('click', () => { show('home'); renderHome(); });
  $('import').addEventListener('change', (e) => { if (e.target.files[0]) importFile(e.target.files[0]); e.target.value = ''; });

  $('btn-export').addEventListener('click', () => {
    if (!currentNight) return;
    download(`sleep-${new Date(currentNight.log.start).toISOString().slice(0, 10)}.json`, { log: currentNight.log });
  });
  $('btn-delete').addEventListener('click', async () => {
    if (!currentNight || !confirm('Delete this night? This cannot be undone.')) return;
    await store.deleteNight(currentNight.id);
    currentNight = null;
    show('home');
    renderHome();
  });

  $('btn-resume').addEventListener('click', async () => {
    const cur = await store.kvGet('current');
    if (cur) startNight(cur.log);
  });
  $('btn-resume-score').addEventListener('click', async () => {
    const cur = await store.kvGet('current');
    if (!cur) return;
    const night = await saveLog(cur.log, cur.goal ?? settings.goal);
    await store.kvDelete('current');
    await renderHome();
    openNight(night.id);
  });
  $('btn-resume-discard').addEventListener('click', async () => {
    if (!confirm('Discard the unfinished recording?')) return;
    await store.kvDelete('current');
    renderHome();
  });

  window.addEventListener('resize', () => {
    if (!$('result').hidden && currentNight) renderResult(currentNight);
  });
  window.addEventListener('beforeunload', (e) => {
    if (recorder?.running) { e.preventDefault(); e.returnValue = ''; }
  });

  if (!navigator.mediaDevices?.getUserMedia) {
    $('btn-start').disabled = true;
    $('btn-start').textContent = window.isSecureContext ? 'Microphone not supported here' : 'Open over HTTPS to record';
  }

  show('home');
  renderHome();
}

init();
