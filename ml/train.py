#!/usr/bin/env python3
"""Train the sleep-stage model on prepared nights and export it for the app.

    python3 ml/train.py ml/work/tao [ml/work/psgaudio ...] \
        --out web/models/stager.json --report ml/reports/stager.md

Steps
  1. Load nights written by ml/prepare.js (features from web/core/features.js).
  2. Night-wise cross-validation (no night appears in both train and test):
     gradient-boosted trees (LightGBM) -> per-epoch stage probabilities ->
     HMM/Viterbi smoothing with transitions learned from the training nights.
     Compared against the app's rule-based staging on the same nights.
  3. Train on all nights, export compact trees + HMM to JSON for
     web/core/model.js, with parity samples so JS can verify it matches.
"""

import argparse
import datetime as dt
import glob
import json
import math
import os
import sys

import numpy as np
import lightgbm as lgb
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

CLASSES = ["wake", "light", "deep", "rem"]
K = len(CLASSES)
EPOCH_MIN = 0.5


# --------------------------------------------------------------------- data

def load(dirs):
    nights = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = json.load(open(f))
            X = np.array([[np.nan if v is None else v for v in row] for row in r["X"]], dtype=np.float64)
            nights.append({
                "id": r["id"], "source": r["source"], "names": r["names"], "fv": r["featureVersion"],
                "X": X, "y": np.array(r["y"], dtype=int), "rules": np.array(r["rules"], dtype=int),
            })
    if not nights:
        sys.exit(f"No prepared nights found in {dirs}")
    names = nights[0]["names"]
    for n in nights:
        if n["names"] != names or n["fv"] != nights[0]["fv"]:
            sys.exit(f"{n['id']} was prepared with different features; re-run ml/prepare.js")
    return nights, names


def stack(nights):
    X = np.concatenate([n["X"] for n in nights])
    y = np.concatenate([n["y"] for n in nights])
    keep = y >= 0
    return X[keep], y[keep]


# --------------------------------------------------------------------- HMM

def fit_hmm(nights, smoothing=1.0):
    trans = np.full((K, K), smoothing)
    start = np.full(K, smoothing)
    prior = np.full(K, smoothing)
    for n in nights:
        y = n["y"]
        lab = y[y >= 0]
        if len(lab):
            start[lab[0]] += 1
        for c in lab:
            prior[c] += 1
        for a, b in zip(y[:-1], y[1:]):
            if a >= 0 and b >= 0:
                trans[a, b] += 1
    return {
        "start": (start / start.sum()).tolist(),
        "trans": (trans / trans.sum(axis=1, keepdims=True)).tolist(),
        "prior": (prior / prior.sum()).tolist(),
    }


def viterbi(P, hmm, alpha):
    """Same algorithm as web/core/model.js viterbi()."""
    logT = np.log(np.array(hmm["trans"]))
    prior = np.log(np.array(hmm["prior"]))
    E = alpha * (np.log(P + 1e-9) - prior)
    n = len(P)
    score = E[0] + np.log(np.array(hmm["start"]))
    back = np.zeros((n, K), dtype=int)
    for i in range(1, n):
        cand = score[:, None] + logT
        back[i] = cand.argmax(axis=0)
        score = cand.max(axis=0) + E[i]
    path = np.zeros(n, dtype=int)
    path[-1] = int(score.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def model_prior(booster, nights, it=None):
    """Average class probability the trees give on their own training data.

    The HMM divides the trees' output by this to get a scaled likelihood. It
    must be the *model's* prior, not the label frequencies: the trees were
    trained with class weights, so their outputs are already partly
    rebalanced, and dividing by raw label frequencies again would wildly
    over-boost rare stages (REM is ~2% of epochs in PSG-Audio).
    """
    X, _ = stack(nights)
    p = booster.predict(X, num_iteration=it).mean(axis=0)
    return (p / p.sum()).tolist()


# --------------------------------------------------------------------- model

PARAMS = {
    "objective": "multiclass", "num_class": K, "learning_rate": 0.05,
    "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "num_threads": os.cpu_count() or 4, "seed": 7,
}


def class_weights(y):
    counts = np.bincount(y, minlength=K).astype(float)
    w = (len(y) / (K * np.maximum(counts, 1))) ** 0.5  # soften the imbalance, don't erase it
    return w[y]


def train_booster(train_nights, rounds=None, params=None):
    params = {**PARAMS, **(params or {})}
    if rounds is not None:
        X, y = stack(train_nights)
        return lgb.train(params, lgb.Dataset(X, y, weight=class_weights(y)), num_boost_round=rounds), rounds
    # Early stopping on ~20% of the training nights.
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(train_nights))
    nval = max(1, len(idx) // 5)
    val = [train_nights[i] for i in idx[:nval]]
    tr = [train_nights[i] for i in idx[nval:]]
    Xt, yt = stack(tr)
    Xv, yv = stack(val)
    b = lgb.train(
        params, lgb.Dataset(Xt, yt, weight=class_weights(yt)), num_boost_round=1500,
        valid_sets=[lgb.Dataset(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return b, b.best_iteration


# --------------------------------------------------------------------- metrics

def night_stats(stages):
    s = stages[stages >= 0]
    asleep = (s != 0).sum() * EPOCH_MIN
    return {
        "tst": asleep,
        "deep": (s == 2).sum() / max(1, (s != 0).sum()) * 100,
        "rem": (s == 3).sum() / max(1, (s != 0).sum()) * 100,
    }


def evaluate(pairs):
    """pairs: list of (true, pred) arrays per night (true = -1 is ignored)."""
    t = np.concatenate([a for a, _ in pairs])
    p = np.concatenate([b for _, b in pairs])
    keep = (t >= 0) & (p >= 0)
    t, p = t[keep], p[keep]
    out = {
        "epochs": int(len(t)),
        "accuracy": float((t == p).mean()),
        "kappa": float(cohen_kappa_score(t, p)),
        "f1": {c: float(f) for c, f in zip(CLASSES, f1_score(t, p, labels=range(K), average=None, zero_division=0))},
        "sleep_wake_accuracy": float(((t == 0) == (p == 0)).mean()),
        "confusion": confusion_matrix(t, p, labels=range(K)).tolist(),
    }
    errs = {"tst": [], "deep": [], "rem": []}
    for a, b in pairs:
        m = (a >= 0) & (b >= 0)
        sa, sb = night_stats(a[m]), night_stats(b[m])
        for k in errs:
            errs[k].append(abs(sa[k] - sb[k]))
    out["night_mae"] = {k: float(np.mean(v)) for k, v in errs.items()}
    return out


def cross_validate(nights, folds, alphas, rounds=None):
    hmm_by_fold, probs, iters = [], {}, []
    gkf = GroupKFold(n_splits=folds)
    ids = [n["id"] for n in nights]
    for f, (tr_i, te_i) in enumerate(gkf.split(np.zeros(len(nights)), groups=ids)):
        tr = [nights[i] for i in tr_i]
        te = [nights[i] for i in te_i]
        b, it = train_booster(tr, rounds=rounds)
        iters.append(it)
        hmm = fit_hmm(tr)
        hmm["prior"] = model_prior(b, tr, it)
        for n in te:
            probs[n["id"]] = (b.predict(n["X"], num_iteration=it), hmm)
        print(f"  fold {f + 1}/{folds}: {len(tr)} train nights, {len(te)} test nights, {it} rounds", flush=True)

    results = {
        "rules": evaluate([(n["y"], n["rules"]) for n in nights]),
        "trees": evaluate([(n["y"], probs[n["id"]][0].argmax(axis=1)) for n in nights]),
    }
    best = None
    for a in alphas:
        r = evaluate([(n["y"], viterbi(probs[n["id"]][0], probs[n["id"]][1], a)) for n in nights])
        results[f"trees+hmm(alpha={a})"] = r
        if best is None or r["kappa"] > results[best]["kappa"]:
            best = f"trees+hmm(alpha={a})"
    return results, best, int(np.median(iters)), probs


def smooth3(a):
    """3-epoch moving average, same as wakeProbs() in web/core/model.js."""
    s = np.convolve(a, np.ones(3), mode="same")
    c = np.convolve(np.ones(len(a)), np.ones(3), mode="same")
    return s / c


def wake_eval(nights, probs, threshold):
    """Sleep vs wake only: model (smoothed wake probability > threshold) vs rules."""
    out = {}
    for name in ("rules", "model"):
        T_, P_, err = [], [], []
        for n in nights:
            y = n["y"]
            m = y >= 0
            pred = n["rules"] == 0 if name == "rules" else smooth3(probs[n["id"]][0][:, 0]) > threshold
            t, p = y[m] == 0, pred[m]
            T_.append(t); P_.append(p)
            err.append(abs((~t).sum() - (~p).sum()) * EPOCH_MIN)
        t, p = np.concatenate(T_), np.concatenate(P_)
        out[name] = {
            "accuracy": float((t == p).mean()),
            "kappa": float(cohen_kappa_score(t, p)),
            "wake_found": float(p[t].mean()),
            "sleep_found": float((~p[~t]).mean()),
            "tst_error_min": float(np.mean(err)),
        }
    return out


# --------------------------------------------------------------------- export

MISSING = {"None": 0, "Zero": 1, "NaN": 2}


def export_trees(booster):
    dump = booster.dump_model()
    trees = []
    for info in dump["tree_info"]:
        f, t, l, r, d, m, v = [], [], [], [], [], [], []

        def walk(node):
            if "leaf_value" in node:
                v.append(round(node["leaf_value"], 7))
                return ~(len(v) - 1)
            if node["decision_type"] != "<=":
                raise ValueError(f"unsupported split {node['decision_type']}")
            k = len(f)
            f.append(node["split_feature"])
            t.append(node["threshold"])
            d.append(1 if node["default_left"] else 0)
            m.append(MISSING[node["missing_type"]])
            l.append(0)
            r.append(0)
            l[k] = walk(node["left_child"])
            r[k] = walk(node["right_child"])
            return k

        root = info["tree_structure"]
        if "leaf_value" in root:
            v.append(round(root["leaf_value"], 7))
        else:
            walk(root)
        trees.append({"f": f, "t": t, "l": l, "r": r, "d": d, "m": m, "v": v})
    return trees, dump["num_class"]


def softmax(raw):
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------- report

def pct(x):
    return f"{100 * x:.1f}%"


def report_md(name, nights, results, best, cv_folds, wake=None, threshold=None):
    srcs = sorted({n["source"] for n in nights})
    hours = sum(len(n["y"]) for n in nights) * EPOCH_MIN / 60
    lines = [
        f"# {name}",
        "",
        f"Trained {dt.date.today().isoformat()} on {len(nights)} nights ({hours:.0f} h) from: {', '.join(srcs)}.",
        f"Validation: {cv_folds}-fold cross-validation by night (a night is never in both training and test).",
        "",
        "| Method | Accuracy | Cohen's κ | Sleep/wake acc. | F1 wake | F1 light | F1 deep | F1 REM | Sleep-time error | Deep % error | REM % error |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in results.items():
        mark = " **(exported)**" if k == best else ""
        f1 = r["f1"]
        mae = r["night_mae"]
        lines.append(
            f"| {k}{mark} | {pct(r['accuracy'])} | {r['kappa']:.2f} | {pct(r['sleep_wake_accuracy'])} | "
            f"{f1['wake']:.2f} | {f1['light']:.2f} | {f1['deep']:.2f} | {f1['rem']:.2f} | "
            f"{mae['tst']:.0f} min | {mae['deep']:.1f} pts | {mae['rem']:.1f} pts |"
        )
    cm = results[best]["confusion"]
    lines += [
        "",
        f"Confusion matrix for the exported method (rows = expert label, columns = model):",
        "",
        "| | " + " | ".join(CLASSES) + " |",
        "|---|" + "---|" * K,
    ]
    for c, row in zip(CLASSES, cm):
        lines.append(f"| **{c}** | " + " | ".join(str(x) for x in row) + " |")
    lines += [
        "",
        "Sleep-time / deep % / REM % errors are mean absolute differences per night between the",
        "method and the expert hypnogram, i.e. how far off the app's numbers would be.",
    ]
    if wake:
        lines += [
            "",
            f"## Sleep vs wake (what the app uses this model for)",
            "",
            f"The app uses the model only to decide asleep vs awake (3-epoch smoothed wake",
            f"probability > {threshold}); the rules then split sleep into light / deep / REM.",
            "",
            "| Method | Accuracy | Cohen's κ | Wake epochs found | Sleep epochs found | Sleep-time error |",
            "|---|---|---|---|---|---|",
        ]
        for k, r in wake.items():
            lines.append(
                f"| {k} | {pct(r['accuracy'])} | {r['kappa']:.2f} | {pct(r['wake_found'])} | "
                f"{pct(r['sleep_found'])} | {r['tst_error_min']:.0f} min |"
            )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="directories of prepared nights (ml/prepare.js output)")
    ap.add_argument("--out", required=True, help="model JSON to write")
    ap.add_argument("--report", help="markdown report to write")
    ap.add_argument("--name", default="Sleep stager")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, help="fixed boosting rounds, also used in CV (default: early stopping)")
    ap.add_argument("--leaves", type=int, help="override num_leaves (e.g. small test models)")
    ap.add_argument("--no-cv", action="store_true", help="skip cross-validation (needs --rounds)")
    ap.add_argument("--use", choices=["stages", "wake"], default="stages",
                    help="what the app uses the model for: all stages, or only sleep vs wake (rules split sleep into stages)")
    ap.add_argument("--wake-threshold", type=float, default=0.4,
                    help="with --use wake: an epoch is wake when its smoothed wake probability is above this")
    ap.add_argument("--parity", type=int, default=20, help="rows stored for the JS parity check")
    args = ap.parse_args()

    nights, names = load(args.dirs)
    if args.leaves:
        PARAMS["num_leaves"] = args.leaves
    hours = sum(len(n["y"]) for n in nights) * EPOCH_MIN / 60
    print(f"{len(nights)} nights, {hours:.0f} h, {len(names)} features", flush=True)

    alpha, results, best, rounds = 1.0, None, None, args.rounds
    if not args.no_cv:
        folds = min(args.folds, len(nights))
        results, best, cv_rounds, cv_probs = cross_validate(nights, folds, alphas=[0.5, 0.75, 1.0], rounds=args.rounds)
        alpha = float(best.split("alpha=")[1].rstrip(")"))
        rounds = rounds or cv_rounds
        for k, r in results.items():
            print(f"  {k:24s} acc {pct(r['accuracy'])}  kappa {r['kappa']:.2f}  sleep/wake {pct(r['sleep_wake_accuracy'])}")
    elif rounds is None:
        sys.exit("--no-cv needs --rounds")

    booster, _ = train_booster(nights, rounds=rounds)
    trees, num_class = export_trees(booster)
    hmm = fit_hmm(nights)
    hmm["prior"] = model_prior(booster, nights)
    hmm["alpha"] = alpha

    # Parity samples: JS must reproduce these probabilities (test/model.test.js).
    rng = np.random.default_rng(1)
    Xall = np.concatenate([n["X"] for n in nights])
    rows = Xall[rng.choice(len(Xall), size=min(args.parity, len(Xall)), replace=False)]
    raw = booster.predict(rows, raw_score=True)
    parity = [{"x": [None if math.isnan(v) else v for v in r], "p": [round(float(q), 6) for q in p]}
              for r, p in zip(rows, softmax(raw))]

    sources = sorted({n["source"] for n in nights})
    model = {
        "format": "sm-gbdt-1",
        "featureVersion": nights[0]["fv"],
        "features": names,
        "classes": CLASSES,
        "numClass": num_class,
        "trees": trees,
        "hmm": hmm,
        "use": args.use,
        "wakeThreshold": args.wake_threshold,
        "meta": {
            "name": args.name,
            "created": dt.date.today().isoformat(),
            "trainedOn": f"{len(nights)} nights ({hours:.0f} h): {', '.join(sources)}",
            "synthetic": sources == ["synthetic"],
            "rounds": rounds,
            "cv": None if results is None else {
                "method": best,
                "accuracy": round(results[best]["accuracy"], 4),
                "kappa": round(results[best]["kappa"], 4),
                "rulesAccuracy": round(results["rules"]["accuracy"], 4),
                "rulesKappa": round(results["rules"]["kappa"], 4),
            },
        },
        "parity": parity,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB, {len(trees)} trees)")

    if args.report and results is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as fh:
            wake = wake_eval(nights, cv_probs, args.wake_threshold) if args.use == "wake" else None
            fh.write(report_md(args.name, nights, results, best, min(args.folds, len(nights)), wake, args.wake_threshold))
        print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
