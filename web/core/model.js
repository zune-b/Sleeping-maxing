// Runs a trained sleep-stage model (exported by ml/train.py) on a night log.
//
//   1. epochFeatures(log)        same features the model was trained on
//   2. gradient-boosted trees    per-epoch stage probabilities
//   3. hidden Markov model       Viterbi smoothing with learned stage
//                                transition probabilities (stages don't flicker)
//
// Model JSON (compact LightGBM export):
//   { format: 'sm-gbdt-1', featureVersion, features: [...], classes: [...],
//     numClass, trees: [{ f, t, l, r, d, m, v }], hmm: { start, trans, prior, alpha },
//     meta: {...} }
// Tree arrays: internal node k splits on feature f[k] at threshold t[k]; a child
// index >= 0 is another internal node, < 0 is leaf ~child with value v[~child].
// d[k] = 1 if missing values go left; m[k] = missing type (0 none, 1 zero, 2 NaN).

import { epochFeatures, FEATURE_VERSION } from './features.js';

const MISSING_NONE = 0, MISSING_ZERO = 1, MISSING_NAN = 2;

function treeValue(tree, x) {
  if (!tree.f.length) return tree.v[0];
  let k = 0;
  for (;;) {
    let val = x[tree.f[k]];
    const mt = tree.m[k];
    let left;
    if (Number.isNaN(val)) {
      if (mt === MISSING_NAN) left = tree.d[k] === 1;
      else { val = 0; left = mt === MISSING_ZERO ? tree.d[k] === 1 : val <= tree.t[k]; }
    } else if (mt === MISSING_ZERO && Math.abs(val) <= 1e-35) {
      left = tree.d[k] === 1;
    } else {
      left = val <= tree.t[k];
    }
    const child = left ? tree.l[k] : tree.r[k];
    if (child < 0) return tree.v[~child];
    k = child;
  }
}

/** Class probabilities for one feature row. */
export function predictProba(model, x) {
  const K = model.numClass;
  const raw = new Float64Array(K);
  model.trees.forEach((tree, i) => { raw[i % K] += treeValue(tree, x); });
  let mx = -Infinity;
  for (const r of raw) mx = Math.max(mx, r);
  let s = 0;
  const p = new Array(K);
  for (let c = 0; c < K; c++) { p[c] = Math.exp(raw[c] - mx); s += p[c]; }
  for (let c = 0; c < K; c++) p[c] /= s;
  return p;
}

/**
 * Most likely stage sequence. Emissions use the classifier's posterior divided
 * by the class prior (the standard hybrid HMM trick), raised to `alpha`.
 * Gap epochs (null rows) get uniform emissions, so the HMM bridges them.
 */
export function viterbi(probs, hmm) {
  const K = hmm.start.length;
  const n = probs.length;
  if (!n) return [];
  const logT = hmm.trans.map((row) => row.map((p) => Math.log(p)));
  const alpha = hmm.alpha ?? 1;
  const emit = (p) => (p ? p.map((q, c) => alpha * (Math.log(q + 1e-9) - Math.log(hmm.prior[c]))) : new Array(K).fill(0));
  let score = emit(probs[0]).map((e, c) => e + Math.log(hmm.start[c]));
  const back = [];
  for (let i = 1; i < n; i++) {
    const e = emit(probs[i]);
    const next = new Array(K);
    const bp = new Array(K);
    for (let c = 0; c < K; c++) {
      let best = -Infinity, arg = 0;
      for (let p = 0; p < K; p++) {
        const s = score[p] + logT[p][c];
        if (s > best) { best = s; arg = p; }
      }
      next[c] = best + e[c];
      bp[c] = arg;
    }
    back.push(bp);
    score = next;
  }
  let c = score.indexOf(Math.max(...score));
  const path = new Array(n);
  path[n - 1] = c;
  for (let i = n - 2; i >= 0; i--) { c = back[i][c]; path[i] = c; }
  return path;
}

/**
 * Stage every epoch of a night log.
 * @returns {{ stages: string[], probs: (number[]|null)[] }} stages use model.classes names, 'gap' for gaps
 */
export function stageWithModel(log, model) {
  if (model.featureVersion !== FEATURE_VERSION) {
    throw new Error(`Model expects features v${model.featureVersion}, app computes v${FEATURE_VERSION}`);
  }
  const { rows, gap } = epochFeatures(log);
  const probs = rows.map((x, i) => (gap[i] ? null : predictProba(model, x)));
  const path = viterbi(probs, model.hmm);
  const stages = path.map((c, i) => (gap[i] ? 'gap' : model.classes[c]));
  return { stages, probs };
}

/**
 * Probability of being awake for every epoch (null for gaps), averaged over
 * the epoch and its two neighbours. Used when model.use === 'wake': the model
 * decides asleep vs awake and the rules split sleep into stages.
 */
export function wakeProbs(log, model) {
  if (model.featureVersion !== FEATURE_VERSION) {
    throw new Error(`Model expects features v${model.featureVersion}, app computes v${FEATURE_VERSION}`);
  }
  const w = model.classes.indexOf('wake');
  const { rows, gap } = epochFeatures(log);
  const raw = rows.map((x, i) => (gap[i] ? null : predictProba(model, x)[w]));
  return raw.map((p, i) => {
    if (p === null) return null;
    let s = 0, c = 0;
    for (let j = i - 1; j <= i + 1; j++) if (j >= 0 && j < raw.length && raw[j] !== null) { s += raw[j]; c++; }
    return s / c;
  });
}

/** Fetch a model JSON; resolves to null if there is none (the app then uses rules). */
export async function loadModel(url) {
  try {
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) return null;
    const m = await res.json();
    return m && m.format === 'sm-gbdt-1' ? m : null;
  } catch {
    return null;
  }
}
