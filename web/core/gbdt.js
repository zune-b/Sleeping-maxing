// Gradient-boosted tree inference for models exported by ml/train.py and
// ml/train_sounds.py (format 'sm-gbdt-1'). No dependencies, so the streaming
// analyzer can use it too.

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

