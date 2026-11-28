#!/usr/bin/env python3
"""Train the sound classifier (snore / cough / talk / breath / other).

    node ml/sounds.js ml/data/clips --out ml/work/sounds.json
    python3 ml/train_sounds.py ml/work/sounds.json --out web/models/sounds.json --report ml/reports/sounds.md

Cross-validation keeps whole groups apart (ESC-50 folds, LibriSpeech speakers),
so clips cut from the same recording are never in both training and test.
The model runs every second inside the app's analyzer (web/core/sounds.js).
"""

import argparse
import datetime as dt
import json
import math
import os
import sys

import numpy as np
import lightgbm as lgb
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import export_trees, softmax  # noqa: E402

PARAMS = {
    "objective": "multiclass", "learning_rate": 0.05, "num_leaves": 15,
    "min_data_in_leaf": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8,
    "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": 7,
    "num_threads": os.cpu_count() or 4,
}


def weights(y, k):
    counts = np.bincount(y, minlength=k).astype(float)
    return ((len(y) / (k * np.maximum(counts, 1))) ** 0.75)[y]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--psg", help="dir of real-bedroom snore rows (node ml/datasets/psgaudio.js --sounds)")
    a = ap.parse_args()

    d = json.load(open(a.rows))
    classes = d["classes"]
    rows, labels, groups, psg = list(d["X"]), list(d["y"]), list(d["group"]), [False] * len(d["y"])
    n_psg = 0
    if a.psg:
        import glob
        for f in sorted(glob.glob(os.path.join(a.psg, "*.json"))):
            r = json.load(open(f))
            if r["soundVersion"] != d["soundVersion"] or r["names"] != d["names"]:
                sys.exit(f"{f} has different sound features; re-run psgaudio.js --sounds")
            n_psg += 1
            for key, cls in (("snore", "snore"), ("other", "other")):
                for row in r[key]:
                    rows.append(row); labels.append(classes.index(cls)); groups.append(f"psg{n_psg % 5}"); psg.append(True)
    X = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=np.float64)
    y = np.array(labels, dtype=int)
    groups = np.array(groups)
    psg = np.array(psg)
    K = len(classes)
    params = {**PARAMS, "num_class": K}
    print(f"{len(y)} seconds, {X.shape[1]} features, classes {dict(zip(classes, np.bincount(y, minlength=K).tolist()))}")

    pred = np.zeros(len(y), dtype=int)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        b = lgb.train(params, lgb.Dataset(X[tr], y[tr], weight=weights(y[tr], K)), a.rounds)
        pred[te] = b.predict(X[te]).argmax(axis=1)
        print(f"  fold {f + 1}/5: acc {(pred[te] == y[te]).mean():.3f}")
    f1 = f1_score(y, pred, labels=range(K), average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(K))
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(axis=0), 1)
    for c, f, r, p in zip(classes, f1, recall, precision):
        print(f"  {c:7s} F1 {f:.2f}  found {r:.0%}  correct when said {p:.0%}")
    psg_eval = None
    if psg.any():
        sn = classes.index("snore")
        t, q = y[psg] == sn, pred[psg] == sn
        psg_eval = {"patients": n_psg, "snore_found": float(q[t].mean()), "other_called_snore": float(q[~t].mean()),
                    "snore_s": int(t.sum()), "other_s": int((~t).sum())}
        print(f"  real bedrooms ({n_psg} patients): snoring found {psg_eval['snore_found']:.0%}, "
              f"other sounds called snoring {psg_eval['other_called_snore']:.0%}")

    b = lgb.train(params, lgb.Dataset(X, y, weight=weights(y, K)), a.rounds)
    trees, num_class = export_trees(b)
    rng = np.random.default_rng(1)
    rows = X[rng.choice(len(X), size=20, replace=False)]
    parity = [{"x": [None if math.isnan(v) else v for v in r], "p": [round(float(q), 6) for q in p]}
              for r, p in zip(rows, softmax(b.predict(rows, raw_score=True)))]
    model = {
        "format": "sm-gbdt-1",
        "kind": "sounds",
        "soundVersion": d["soundVersion"],
        "features": d["names"],
        "classes": classes,
        "numClass": num_class,
        "trees": trees,
        "meta": {
            "name": "Sound classifier",
            "created": dt.date.today().isoformat(),
            "trainedOn": f"{len(y)} one-second windows from ESC-50 (CC BY-NC 3.0), MINDS-14 speech (CC BY 4.0)"
                         + (f" and {n_psg} PSG-Audio nights (CC BY 4.0)" if n_psg else ""),
            "synthetic": False,
            "cv": {c: {"f1": round(float(f), 3), "recall": round(float(r), 3), "precision": round(float(p), 3)}
                   for c, f, r, p in zip(classes, f1, recall, precision)},
        },
        "parity": parity,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1024:.0f} KB, {len(trees)} trees)")

    if a.report:
        lines = [
            "# Sound classifier", "",
            f"Trained {dt.date.today().isoformat()} on {len(y)} one-second windows: ESC-50 clips",
            "(snoring, coughing, sneezing, breathing, laughing, crying, and 44 other everyday sounds)",
            "and MINDS-14 phone speech, mixed into synthetic bedroom background at 3-30 dB above it,",
            "at 16 kHz and 48 kHz" + (f"; plus real snoring and other sounds from {n_psg} PSG-Audio sleep-lab nights" if n_psg else "") + ".",
            "5-fold cross-validation by recording group (clip fold, speaker, patient).", "",
            "| Sound | Seconds | F1 | Found (recall) | Correct when it says so (precision) |",
            "|---|---|---|---|---|",
        ]
        for c, n, f, r, p in zip(classes, np.bincount(y, minlength=K), f1, recall, precision):
            lines.append(f"| {c} | {n} | {f:.2f} | {r:.0%} | {p:.0%} |")
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                  "| | " + " | ".join(classes) + " |", "|---|" + "---|" * K]
        for c, row in zip(classes, cm):
            lines.append(f"| **{c}** | " + " | ".join(str(v) for v in row) + " |")
        if psg_eval:
            lines += ["", f"**Real bedrooms** (PSG-Audio, {psg_eval['patients']} patients, bedside mic, snoring marked by the sleep lab):",
                      f"snoring found {psg_eval['snore_found']:.0%} of {psg_eval['snore_s']} s; "
                      f"other sounds wrongly called snoring {psg_eval['other_called_snore']:.0%} of {psg_eval['other_s']} s."]
        lines += ["", "Caveat: these are clean, close-up clips. Real bedrooms are messier, so expect",
                  "lower numbers at night. ESC-50 is licensed for non-commercial use only."]
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        open(a.report, "w").write("\n".join(lines) + "\n")
        print(f"wrote {a.report}")


if __name__ == "__main__":
    main()
