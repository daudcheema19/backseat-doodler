"""How early does it know, and can you trust the percentages? uv run python -m doodler.evaluate --name rough

Each test drawing is cut at an exact share of its total line length, so "25% drawn" means the same for all of them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from doodler.model import Doodler, features
from doodler.train import ROOT, Drawings

SHARES = (0.1, 0.25, 0.5, 0.75, 1.0)
SIZE = 0.7  # test drawings fill 70% of the canvas


def cut(p, share):
    """The first `share` of a drawing by line length, ending partway along a line if need be."""
    seg = np.r_[0, np.hypot(*np.diff(p[:, :2], axis=0).T)] * (p[:, 2] == 0)
    along = np.cumsum(seg)
    goal = share * along[-1]
    k = int(np.searchsorted(along, goal))  # first point at or past the goal
    if share >= 1 or k == 0:
        return p if share >= 1 else p[:1]
    q = p[: k + 1].copy()
    q[k, :2] = p[k - 1, :2] + (goal - along[k - 1]) / seg[k] * (p[k, :2] - p[k - 1, :2])
    return q


def load(path):
    c = torch.load(path, weights_only=True)
    m = Doodler(**c["config"])
    m.load_state_dict(c["state"])
    return m.eval()


@torch.no_grad()
def probabilities(model, drawings, size=512):
    """One row per drawing, one column per category; newer models have a last column for "something else"."""
    out = np.zeros((len(drawings), model.config["classes"]), np.float32)
    order = np.argsort([len(d) for d in drawings])
    for i in range(0, len(order), size):
        idx = order[i : i + size]
        n = np.array([len(drawings[j]) for j in idx])
        x = np.zeros((len(idx), n.max(), 3), np.float32)
        for row, j in enumerate(idx):
            x[row, : n[row]] = drawings[j]
        x = torch.from_numpy(x)
        h = model.gru(features(x))[0]
        out[idx] = model.head(h[torch.arange(len(idx)), torch.from_numpy(n - 1)]).softmax(-1).numpy()
    return out


def split_else(p, classes=345):
    """Percentages over the known categories, and the chance it is something else (None for models without it)."""
    if p.shape[1] == classes:
        return p, None
    return p[:, :classes] / p[:, :classes].sum(1, keepdims=True), p[:, classes]


def scores(p, y):
    order = np.argsort(-p, axis=1)[:, :5]
    top, right = p.max(1), order[:, 0] == y
    bins = np.minimum((top * 10).astype(int), 9)
    table = [{"says": round(float(top[bins == b].mean()), 3), "right": round(float(right[bins == b].mean()), 3), "drawings": int((bins == b).sum())}
             for b in range(10) if (bins == b).any()]
    gap = sum(r["drawings"] * abs(r["says"] - r["right"]) for r in table) / len(y)
    return {"top1": round(float(right.mean()), 4), "top5": round(float((order == y[:, None]).any(1).mean()), 4),
            "average_confidence": round(float(top.mean()), 4), "calibration_gap": round(gap, 4), "by_confidence": table}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="rough")
    a.add_argument("--split", default="test")
    a.add_argument("--per-class", type=int, default=150)
    a.add_argument("--threads", type=int, default=8)
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    model, data = load(Path("runs") / a.name / "model.pt"), Drawings(a.split)
    words = json.loads((ROOT / "words.json").read_text())
    idx = np.concatenate([c[: a.per_class] for c in data.by_class])
    y = data.label[idx]
    whole = []
    for i in idx:
        p = data.points[data.start[i] : data.start[i + 1]].astype(np.float32)
        p[:, :2] *= SIZE / 255
        whole.append(p)
    res = {"drawings": len(idx), "share_drawn": {}}
    for s in SHARES:
        p, other = split_else(probabilities(model, [cut(d, s) for d in whole]))
        res["share_drawn"][str(s)] = r = scores(p, y)
        if other is not None:
            r["says_something_else"] = round(float((other > 0.5).mean()), 4)
        print(s, {k: v for k, v in r.items() if k != "by_confidence"}, flush=True)
    right = np.bincount(y, p.argmax(1) == y) / np.bincount(y)
    rank = np.argsort(right)
    res["hardest"] = {words[c]: round(float(right[c]), 3) for c in rank[:10]}
    res["easiest"] = {words[c]: round(float(right[c]), 3) for c in rank[::-1][:10]}
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{a.name}-{a.split}.json").write_text(json.dumps(res, indent=2) + "\n")
    print("hardest", res["hardest"], "\neasiest", res["easiest"])


if __name__ == "__main__":
    main()
