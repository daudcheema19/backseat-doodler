"""An outside test: 20,000 sketches by other people, made without a time limit (Eitz et al. 2012, CC BY 4.0).

  uv run python -m doodler.tuberlin pack                 # needs the parquet copy in data/tuberlin
  uv run python -m doodler.tuberlin evaluate --name full

Never used for training. Things both datasets know test whether the model travels; things only TU-Berlin has test
whether it can tell that it doesn't know.
"""

import argparse
import glob
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from doodler.data import ROOT, points

ALIASES = {
    "bear (animal)": "bear", "car (sedan)": "car", "computer monitor": "computer", "flower with stem": "flower", "frying-pan": "frying pan",
    "head-phones": "headphones", "hot-dog": "hot dog", "ice-cream-cone": "ice cream", "lightbulb": "light bulb", "mouse (animal)": "mouse",
    "potted plant": "house plant", "socks": "sock", "speed-boat": "speedboat", "tennis-racket": "tennis racquet", "trousers": "pants",
    "tv": "television", "wine-bottle": "wine bottle", "wineglass": "wine glass", "wrist-watch": "wristwatch", "flying bird": "bird", "standing bird": "bird",
}
UNKNOWN = ["ashtray", "bottle opener", "cigarette", "comb", "computer-mouse", "grenade", "ipod", "microscope", "parking meter", "pipe (for smoking)", "pretzel",
           "pumpkin", "revolver", "santa claus", "satellite", "satellite dish", "snowboard", "space shuttle", "sponge bob", "stapler", "tomato",
           "walkie talkie", "wheelbarrow"]


def simplify(p, eps=2.0):
    """Ramer-Douglas-Peucker, as Quick, Draw! was cleaned up."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d, mid = p[b] - p[a], p[a + 1 : b] - p[a]
        n = np.hypot(*d)
        far = np.abs(mid[:, 0] * d[1] - mid[:, 1] * d[0]) / n if n else np.hypot(*mid.T)
        k = int(far.argmax())
        if far[k] > eps:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[sorted(keep)]


def strokes(svg):
    out, t = [], np.linspace(0, 1, 13)[1:, None]
    for d in re.findall(r'<path id="\d+" d="([^"]*)"', svg):
        pen = []
        for cmd, args in re.findall(r"([MLC])([^MLC]*)", d):
            q = np.array(re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", args), float).reshape(-1, 2)
            if cmd == "C":
                for a, b, c in q.reshape(-1, 3, 2):
                    pen.extend((1 - t) ** 3 * pen[-1] + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * c)
            else:
                pen.extend(q)
        if pen:
            out.append(np.array(pen))
    return out


def convert(svg):
    s = strokes(svg)
    every = np.concatenate(s)
    lo, size = every.min(0), max(np.ptp(every, axis=0).max(), 1e-6)
    return points([np.rint(simplify((q - lo) * 255 / size)).T for q in s])


def pack():
    import pyarrow.parquet as pq

    d = ROOT / "tuberlin"
    names = json.loads((d / "names.json").read_text())
    rows = [r for f in sorted(glob.glob(str(d / "*.parquet"))) for r in pq.read_table(f).to_pylist()]
    with ProcessPoolExecutor(8) as pool:
        p = list(pool.map(convert, [r["svg"] for r in rows], chunksize=100))
    n = [len(q) for q in p]
    print(len(p), "sketches, points: median", np.median(n), "p95", np.quantile(n, 0.95))
    np.savez(ROOT / "tuberlin.npz", points=np.concatenate(p), start=np.r_[0, np.cumsum(n)], name=np.array([names[r["label"]] for r in rows]))


def evaluate(name, threads=8):
    import torch

    from doodler.evaluate import SHARES, SIZE, cut, load, probabilities, scores, split_else

    torch.set_num_threads(threads)
    words = json.loads((ROOT / "words.json").read_text())
    z = np.load(ROOT / "tuberlin.npz")
    named, start, pts = [ALIASES.get(n, n) for n in z["name"]], z["start"], z["points"].astype(np.float32)
    pts[:, :2] *= SIZE / 255
    get = lambda keep: [pts[start[i] : start[i + 1]] for i in keep]
    known = [i for i, n in enumerate(named) if n in words]
    y = np.array([words.index(named[i]) for i in known])
    model, res = load(Path("runs") / name / "model.pt"), {"known": len(known), "categories": len(set(y)), "share_drawn": {}}
    for s in SHARES:
        p, other = split_else(probabilities(model, [cut(d, s) for d in get(known)]))
        res["share_drawn"][str(s)] = r = scores(p, y)
        print("TU-Berlin", s, {k: v for k, v in r.items() if k != "by_confidence"}, flush=True)
    auc = lambda know, dont: round(float(np.searchsorted(np.sort(dont), know).mean() / len(dont)), 3)
    strange, strange_other = split_else(probabilities(model, get([i for i, n in enumerate(named) if n in UNKNOWN])))
    # known_beats_unknown: how often a finished drawing of something it knows looks more familiar than one of something it doesn't.
    res["never_seen"] = {"drawings": len(strange), "average_confidence": round(float(strange.max(1).mean()), 3),
                         "says_90_or_more": round(float((strange.max(1) >= 0.9).mean()), 3), "known_beats_unknown": auc(p.max(1), strange.max(1))}
    if other is not None:
        res["never_seen"] |= {"known_beats_unknown_by_something_else": auc(-other, -strange_other),
                              "says_something_else": {"never_seen": round(float((strange_other > 0.5).mean()), 3), "known": round(float((other > 0.5).mean()), 3)}}
    print("never seen", res["never_seen"])
    (Path("results") / f"{name}-tuberlin.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=["pack", "evaluate"])
    a.add_argument("--name", default="full")
    a = a.parse_args()
    pack() if a.step == "pack" else evaluate(a.name)
