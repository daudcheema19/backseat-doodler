"""Train on the GPU: .venv-gpu/bin/python -m doodler.train_gpu --minutes 60 --name full

Every drawing is held on the card and prepared there. Saves its place every few minutes and when told to stop;
running it again carries on. With --teacher, the model also learns to match a larger one at every point.

What the model sees besides whole drawings:
- half of them are cut at a random share of their line length, usually mid-line, as when someone is still drawing
- a few start as one thing and turn into another. From partway into the second, the right answer is an extra
  category, "something else"
"""

import argparse
import copy
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from doodler.model import Doodler
from doodler.evaluate import load
from doodler.train import ROOT, Drawings, validate

MIXED = 0.06  # share of drawings that turn into something else


class Pile:
    def __init__(self, split, device):
        z = np.load(ROOT / f"{split}.npz")
        label = z["label"].astype(np.int64)
        assert (np.diff(label) >= 0).all()  # sorted by category, so a category is one range
        self.points = torch.from_numpy(z["points"].astype(np.uint8)).to(device)  # coordinates run from 0 to 255
        self.start = torch.from_numpy(z["start"]).to(device)
        self.label = torch.from_numpy(label).to(device)
        self.count = torch.bincount(self.label)
        self.first = torch.cumsum(self.count, 0) - self.count
        self.device = device

    def sample(self, size, groups=16):
        """Every category equally often, grouped by length so little is spent on padding."""
        c = torch.randint(len(self.count), (size * groups,), device=self.device)
        i = self.first[c] + (torch.rand(len(c), device=self.device, dtype=torch.float64) * self.count[c]).long()
        i = i[torch.argsort(self.start[i + 1] - self.start[i])].view(groups, size)
        return i[torch.randperm(groups, device=self.device)]

    def batch(self, i):
        """Points, the right answer at every point (-100: don't score) and how much each point counts."""
        b, dev = len(i), self.device
        n = self.start[i + 1] - self.start[i]
        T = int(n.max())
        t = torch.arange(T, device=dev)
        # Mixed drawings: the first part of one, then another from the same batch.
        other = torch.roll(i, 1)
        mixed = (torch.rand(b, device=dev) < MIXED) & (self.label[i] != self.label[other])
        turn_at = (n * torch.empty(b, device=dev).uniform_(0.3, 0.8)).long().clamp(min=1)
        n2 = self.start[other + 1] - self.start[other]
        second = mixed[:, None] & (t >= turn_at[:, None])
        at = torch.where(second, self.start[other][:, None] + t - turn_at[:, None], self.start[i][:, None] + t)
        n = torch.where(mixed, (turn_at + n2).clamp(max=T), n)
        mask = t < n[:, None]
        p = self.points[at.clamp(max=len(self.points) - 1)].float() * mask[..., None]
        xy, new = p[..., :2] / 255, p[..., 2:]
        # Cut half of them at a random share of their line length.
        step = torch.diff(xy, dim=1, prepend=xy[:, :1])
        seg = step.norm(dim=-1) * (new[..., 0] == 0) * mask
        along = seg.cumsum(1)
        cut = torch.rand(b, device=dev) < 0.5
        goal = along[:, -1] * torch.empty(b, device=dev).uniform_(0.03, 1)
        k = torch.where(cut, (along < goal[:, None]).sum(1), n - 1).clamp(max=T - 1).minimum(n - 1)
        r = torch.arange(b, device=dev)
        back = ((along[r, k] - goal) / seg[r, k].clamp(min=1e-6)).clamp(0, 1) * (cut & (seg[r, k] > 0))
        xy[r, k] = xy[r, k] - back[:, None] * step[r, k]
        n = k + 1
        mask = t < n[:, None]
        # Any size, a little stretched and tilted: a half-finished drawing doesn't show how big it will end up.
        size = torch.exp(torch.empty(b, 1, 1, device=dev).uniform_(math.log(0.3), math.log(1.1)) + 0.08 * torch.randn(b, 1, 2, device=dev))
        a = 0.08 * torch.randn(b, device=dev)
        turn = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], -1).view(b, 2, 2)
        xy = (xy @ turn) * size
        # Just after the turn, nobody could know yet, so those points aren't scored.
        known = t >= (turn_at + (0.4 * n2).long())[:, None]
        y = torch.where(second, torch.where(known, len(self.count), -100), self.label[i][:, None]).masked_fill(~mask, -100)
        # Each drawing counts equally: half for its last point, half shared by all its points.
        w = 0.5 * mask / n[:, None]
        w[r, k] += 0.5
        return torch.cat([xy, new], -1)[:, : int(n.max())], y[:, : int(n.max())], w[:, : int(n.max())]


def lesson(model, p, y, w, teacher=None, trust=0.7):
    scored = y != -100
    out, w = model(p)[scored], w[scored] / len(y)
    loss = (F.cross_entropy(out, y[scored], reduction="none") * w).sum()
    if teacher is None:
        return loss
    with torch.no_grad():
        want = teacher(p)[scored].softmax(-1)
    return (1 - trust) * loss + trust * (F.cross_entropy(out, want, reduction="none") * w).sum()


def learn(model, data, i, teacher=None, cells=60_000):
    """Add up the gradient over one batch, in smaller groups when the drawings are long. Same result, less memory."""
    longest = int((data.start[i + 1] - data.start[i]).max())
    total = 0.0
    for part in i.split(max(1, cells // longest)):
        loss = lesson(model, *data.batch(part), teacher) * len(part) / len(i)
        loss.backward()
        total += loss.detach()
    return total


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--minutes", type=float, default=60)
    a.add_argument("--name", default="full")
    a.add_argument("--hidden", type=int, default=512)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--batch", type=int, default=1024)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--device", default="cuda")
    a.add_argument("--teacher", help="run to learn from")
    a = a.parse_args()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.8)  # a full card stalls the driver under WSL instead of failing cleanly
    data, val = Pile("train", dev), Drawings("val")
    to_dev, val_batch = lambda xs: tuple(x.to(dev) for x in xs), val.batch
    val.batch = lambda i, rng=None: to_dev(val_batch(i, rng))
    some = np.random.default_rng(1).permutation(len(val))[:20000]
    model = Doodler(classes=len(data.count) + 1, hidden=a.hidden, layers=a.layers)
    model.gru.dropout = 0.1 if a.layers > 1 else 0.0
    model.to(dev)
    steady = copy.deepcopy(model)  # a running average of the weights, which is what gets used
    teacher = load(Path("runs") / a.teacher / "model.pt").to(dev) if a.teacher else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    spent, step, seen = 0.0, 0, 0
    if (out / "resume.pt").exists():
        c = torch.load(out / "resume.pt", map_location=dev, weights_only=True)
        model.load_state_dict(c["model"]), steady.load_state_dict(c["steady"]), opt.load_state_dict(c["opt"])
        spent, step, seen = c["spent"], c["step"], c["seen"]
        print("carrying on from", round(spent / 60, 1), "min", flush=True)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    total, begin, report, losses = 60 * a.minutes, time.time() - spent, spent + 60, []

    def save():
        tmp = out / "resume.tmp"
        torch.save({"model": model.state_dict(), "steady": steady.state_dict(), "opt": opt.state_dict(),
                    "spent": time.time() - begin, "step": step, "seen": seen}, tmp)
        tmp.replace(out / "resume.pt")
        torch.save({"config": model.config, "state": {k: v.cpu() for k, v in steady.state_dict().items()}}, out / "model.pt")

    # The longest drawings first, without learning from them: if they fit, everything does.
    longest = torch.topk(data.start[1:] - data.start[:-1], a.batch)[1]
    learn(model, data, longest, teacher)
    opt.zero_grad(set_to_none=True)
    if dev.type == "cuda":
        print("memory at most", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB", flush=True)
    while not stop and time.time() - begin < total:
        for i in data.sample(a.batch):
            done = min(1, (time.time() - begin) / total)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
            opt.zero_grad(set_to_none=True)
            loss = learn(model, data, i, teacher)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step, seen = step + 1, seen + len(i)
            with torch.no_grad():
                torch._foreach_lerp_(list(steady.parameters()), list(model.parameters()), 1 - min(0.999, step / (step + 10)))
            losses.append(loss)
        now = time.time() - begin
        if now > report or now >= total or stop:
            report = now + 180
            train_loss, losses = torch.stack(losses).mean().item(), []
            if not stop:
                steady.eval()
                vl, acc = validate(steady, val, some)
                print(json.dumps({"min": round(now / 60, 1), "step": step, "drawings": seen, "epochs": round(seen / len(data.label), 2),
                                  "train_loss": round(train_loss, 3), "val_loss_finished": round(vl, 3), "val_top1_finished": round(acc, 4)}), flush=True)
            save()
    print("STOPPED, saved" if stop else "DONE", flush=True)


if __name__ == "__main__":
    main()
