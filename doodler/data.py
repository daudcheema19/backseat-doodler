"""Download a slice of Quick, Draw! and pack it into flat arrays.

  uv run python -m doodler.data

Takes the first SLICE bytes of each category's simplified file. Every drawing is kept, including the ones Google's
own model failed to recognise: dropping those would make the test easier than real life.
"""

import json
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("data")
SLICE = 12_000_000
MAX_POINTS = 200
N_VAL, N_TEST = 100, 150  # per category
CATEGORIES = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
FILES = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"


def fetch(word):
    path = ROOT / f"raw-{SLICE // 10**6}mb" / f"{word}.ndjson"
    if not path.exists():
        req = urllib.request.Request(FILES + urllib.parse.quote(word) + ".ndjson", headers={"Range": f"bytes=0-{SLICE - 1}"})
        raw = urllib.request.urlopen(req, timeout=120).read()
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])  # the last line is cut short
    return path


def points(drawing):
    """Strokes to an (n, 3) array of x, y and whether the point starts a new stroke."""
    return np.concatenate([np.stack([x, y, np.arange(len(x)) == 0], 1) for x, y in drawing]).astype(np.int16)


def pack(path):
    """One category as flat arrays: points, the length of each drawing, and whether Google recognised it."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    p = [points(r["drawing"])[:MAX_POINTS] for r in rows]
    return np.concatenate(p), np.array([len(q) for q in p]), np.array([r["recognized"] for r in rows])


def main():
    (ROOT / f"raw-{SLICE // 10**6}mb").mkdir(parents=True, exist_ok=True)
    words = urllib.request.urlopen(CATEGORIES, timeout=60).read().decode().split("\n")
    words = sorted(w.strip() for w in words if w.strip())
    with ThreadPoolExecutor(12) as pool:
        files = list(pool.map(fetch, words))
    with ProcessPoolExecutor(8) as pool:
        packed = list(pool.map(pack, files))
    (ROOT / "words.json").write_text(json.dumps(words))
    # The first drawings of each file are the test set, so it stays the same whatever SLICE is.
    for s, lo, hi in (("test", 0, N_TEST), ("val", N_TEST, N_TEST + N_VAL), ("train", N_TEST + N_VAL, None)):
        p, length, seen, label = [], [], [], []
        for c, (q, n, r) in enumerate(packed):
            at = np.r_[0, np.cumsum(n)]
            stop = len(n) if hi is None else hi
            p.append(q[at[lo] : at[stop]])
            length.append(n[lo:stop])
            seen.append(r[lo:stop])
            label.append(np.full(stop - lo, c, np.int16))
        length, label, seen = map(np.concatenate, (length, label, seen))
        np.savez(ROOT / f"{s}.npz", points=np.concatenate(p), start=np.r_[0, np.cumsum(length)], label=label, recognized=seen)
        print(s, len(length), "drawings,", "points: median", int(np.median(length)), "p95", int(np.quantile(length, 0.95)),
              "recognised by Google", round(float(seen.mean()), 3), "fewest per category", np.bincount(label).min())


if __name__ == "__main__":
    main()
