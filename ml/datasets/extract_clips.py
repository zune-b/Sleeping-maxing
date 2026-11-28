#!/usr/bin/env python3
"""Unpack labeled sound clips from Hugging Face parquet files into raw audio.

    python3 -I ml/datasets/extract_clips.py ml/data/esc50/*.parquet ml/data/speech/*.parquet --out ml/data/clips

Writes <out>/<n>.f32 (mono float32, native sample rate) and <out>/index.jsonl with
{file, sr, category, group, source}. Sources:
  ESC-50 (ashraq/esc50 mirror, CC BY-NC 3.0): 2000 5-s clips in 50 classes, 5 folds.
  MINDS-14 (PolyAI/minds14, CC BY 4.0): people speaking into phones, many speakers.
    Use --max-per-file to keep speech from swamping the other classes.
"""
import argparse, io, json, os
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--max-per-file", type=int, default=0, help="cap clips taken from each speech file")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
n = 0
with open(os.path.join(a.out, "index.jsonl"), "w") as idx:
    for f in a.files:
        t = pq.read_table(f)
        cols = t.schema.names
        rows = t.to_pylist()
        if "category" not in cols and a.max_per_file:
            rows = rows[:: max(1, len(rows) // a.max_per_file)][: a.max_per_file]
        for row in rows:
            audio = row["audio"]
            x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(axis=1).astype(np.float32)
            if "category" in cols:  # ESC-50
                meta = {"category": row["category"], "group": f"esc-fold{row['fold']}", "source": "esc50"}
            else:  # MINDS-14: one caller per clip, so any split keeps voices apart
                meta = {"category": "speech", "group": f"speech{n % 5}", "source": "minds14"}
            name = f"{n:05d}.f32"
            x.tofile(os.path.join(a.out, name))
            idx.write(json.dumps({"file": name, "sr": int(sr), **meta}) + "\n")
            n += 1
print(f"{n} clips -> {a.out}")
