import argparse
import io
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, ".")
from strokes import save_strokes, to_strokes

URL = "https://raw.githubusercontent.com/greydanus/cursivetransformer/main/data/bigbank_3500.json.zip"
BASELINE = 0.65
ABOUT = "Sam's 3,500 trackpad words from the Cursive Transformer, one word a row, x-height near 0.123 and the baseline at y = 0, y down."


def load(path):
    raw = open(path, "rb").read()
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(next(n for n in z.namelist() if n.endswith(".json") and not n.startswith("__MACOSX")))
    return json.loads(raw)


def record(k, word):
    points = np.array(word["points"], float)
    points[:, 0] = (points[:, 0] - points[0, 0]) * word["metadata"]["aspectRatio"]
    points[:, 1] -= BASELINE
    return {"id": f"bigbank/{k}", "label": word["metadata"]["asciiSequence"], "writer": word["metadata"]["author"].lower(),
            "strokes": to_strokes(points)}


def main():
    p = argparse.ArgumentParser(description="the Cursive Transformer's public words as a .hand.parquet file")
    p.add_argument("--words", type=str, required=True, help=f"bigbank_3500.json or its zip, from {URL}")
    p.add_argument("--out", type=str, default="data/bigbank.hand.parquet")
    args = p.parse_args()
    rows = [record(k, w) for k, w in enumerate(load(args.words))]
    kept = [r for r in rows if r["strokes"]]
    save_strokes(kept, args.out, about=ABOUT)
    print(f"{len(kept)} of {len(rows)} words, {os.path.getsize(args.out) / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
