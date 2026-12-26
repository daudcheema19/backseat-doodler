"""Train on CPU: uv run python -m doodler.train --minutes 45 --name rough"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from doodler.model import Doodler

ROOT = Path("data")


class Drawings:
    def __init__(self, split):
        z = np.load(ROOT / f"{split}.npz")
        self.points, self.start, self.label = z["points"], z["start"], z["label"].astype(np.int64)
        self.length = np.diff(self.start)
        self.by_class = np.split(np.argsort(self.label, kind="stable"), np.cumsum(np.bincount(self.label))[:-1])

    def __len__(self):
        return len(self.label)

    def batch(self, idx, rng=None):
        """Padded points (canvas units), labels and a mask. With rng, drawings are resized, stretched, tilted and cut mid-line."""
        n = self.length[idx]
        out = np.zeros((len(idx), n.max(), 3), np.float32)
        for row, i in enumerate(idx):
            out[row, : n[row]] = self.points[self.start[i] : self.start[i + 1]]
        out[..., :2] /= 255
        if rng is not None:
            b = len(idx)
            # Visitors draw at any size, and a half-finished drawing doesn't reveal how big it will end up.
            size = np.exp(rng.uniform(math.log(0.3), math.log(1.1), (b, 1, 1))) * np.exp(rng.normal(0, 0.08, (b, 1, 2)))
            a = rng.normal(0, 0.08, b)
            turn = np.stack([np.cos(a), -np.sin(a), np.sin(a), np.cos(a)], -1).reshape(b, 2, 2)
            out[..., :2] = (out[..., :2] @ turn) * size
            # Live, the pen is usually partway along a line: show some points early.
            early = (rng.random(out.shape[:2]) < 0.1) & (out[..., 2] == 0)
            early[:, 0] = False
            t = rng.random(out.shape[:2]).astype(np.float32)[..., None]
            prev = np.roll(out[..., :2], 1, axis=1)
            out[..., :2] = np.where(early[..., None], prev + t * (out[..., :2] - prev), out[..., :2])
        mask = np.arange(n.max()) < n[:, None]
        return torch.from_numpy(out), torch.from_numpy(self.label[idx]), torch.from_numpy(mask)

    def sample(self, rng, size):
        """Every category equally often, grouped by length so little is spent on padding."""
        pool = np.array([rng.choice(self.by_class[c]) for c in rng.integers(0, len(self.by_class), size * 16)])
        pool = pool[np.argsort(self.length[pool])].reshape(16, size)
        return [pool[k] for k in rng.permutation(16)]


def loss_fn(model, p, y, mask):
    # Every point counts, each drawing equally: the model is scored on its early guesses as much as its late ones.
    w = (mask / mask.sum(1, keepdim=True))[mask]
    target = y[:, None].expand(mask.shape)[mask]
    return (F.cross_entropy(model(p)[mask], target, reduction="none") * w).sum() / len(y)


@torch.no_grad()
def validate(model, data, idx):
    loss, right = 0.0, 0
    for i in np.array_split(idx[np.argsort(data.length[idx])], 20):
        p, y, mask = data.batch(i)
        out = model(p)
        last = out[torch.arange(len(i)), mask.sum(1) - 1]
        right += (last.argmax(-1) == y).sum().item()
        loss += F.cross_entropy(last, y, reduction="sum").item()
    return loss / len(idx), right / len(idx)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--minutes", type=float, default=45)
    a.add_argument("--name", default="rough")
    a.add_argument("--hidden", type=int, default=384)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--batch", type=int, default=256)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--threads", type=int, default=12)
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data, val = Drawings("train"), Drawings("val")
    some = np.random.default_rng(1).permutation(len(val))[:6000]
    model = Doodler(hidden=a.hidden, layers=a.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    start, step, seen, avg, report = time.time(), 0, 0, None, 60.0
    done = 0.0
    while done < 1:
        for idx in data.sample(rng, a.batch):
            done = (time.time() - start) / (60 * a.minutes)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(done, 1))))
            loss = loss_fn(model, *data.batch(idx, rng))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step, seen = step + 1, seen + len(idx)
            avg = loss.item() if avg is None else 0.99 * avg + 0.01 * loss.item()
        if time.time() - start > report or done >= 1:
            report = time.time() - start + 180
            vl, acc = validate(model, val, some)
            print(json.dumps({"min": round((time.time() - start) / 60, 1), "step": step, "drawings": seen, "train_loss": round(avg, 3),
                              "val_loss_finished": round(vl, 3), "val_top1_finished": round(acc, 4)}), flush=True)
            torch.save({"config": model.config, "state": model.state_dict()}, out / "model.pt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
