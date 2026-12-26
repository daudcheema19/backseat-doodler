"""Train on the GPU: .venv-gpu/bin/python -m doodler.train_gpu --minutes 60 --name full

The same recipe as doodler.train, with every drawing held on the card and prepared there. Saves its place every
few minutes and when told to stop; running it again carries on.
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

from doodler.model import Doodler
from doodler.train import ROOT, Drawings, loss_fn, validate


class Pile:
    def __init__(self, split, device):
        z = np.load(ROOT / f"{split}.npz")
        label = z["label"].astype(np.int64)
        assert (np.diff(label) >= 0).all()  # sorted by category, so a category is one range
        self.points = torch.from_numpy(z["points"]).to(device)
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
        """As Drawings.batch with rng: resized, stretched, tilted, and some points shown partway along their line."""
        b, dev = len(i), self.device
        n = self.start[i + 1] - self.start[i]
        t = torch.arange(int(n.max()), device=dev)
        mask = t < n[:, None]
        p = self.points[(self.start[i][:, None] + t).clamp(max=len(self.points) - 1)].float() * mask[..., None]
        xy, new = p[..., :2] / 255, p[..., 2:]
        size = torch.exp(torch.empty(b, 1, 1, device=dev).uniform_(math.log(0.3), math.log(1.1)) + 0.08 * torch.randn(b, 1, 2, device=dev))
        a = 0.08 * torch.randn(b, device=dev)
        turn = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], -1).view(b, 2, 2)
        xy = (xy @ turn) * size
        early = (torch.rand(mask.shape, device=dev) < 0.1) & (new[..., 0] == 0) & (t > 0)
        prev = torch.roll(xy, 1, 1)
        xy = torch.where(early[..., None], prev + torch.rand(*mask.shape, 1, device=dev) * (xy - prev), xy)
        return torch.cat([xy, new], -1), self.label[i], mask


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--minutes", type=float, default=60)
    a.add_argument("--name", default="full")
    a.add_argument("--hidden", type=int, default=512)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--batch", type=int, default=1024)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(a.device)
    data, val = Pile("train", dev), Drawings("val")
    to_dev, val_batch = lambda xs: tuple(x.to(dev) for x in xs), val.batch
    val.batch = lambda i, rng=None: to_dev(val_batch(i, rng))
    some = np.random.default_rng(1).permutation(len(val))[:20000]
    model = Doodler(hidden=a.hidden, layers=a.layers)
    model.gru.dropout = 0.1 if a.layers > 1 else 0.0
    model.to(dev)
    steady = copy.deepcopy(model)  # a running average of the weights, which is what gets used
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

    while not stop and time.time() - begin < total:
        for i in data.sample(a.batch):
            done = min(1, (time.time() - begin) / total)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
            loss = loss_fn(model, *data.batch(i))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step, seen = step + 1, seen + len(i)
            with torch.no_grad():
                torch._foreach_lerp_(list(steady.parameters()), list(model.parameters()), 1 - min(0.999, step / (step + 10)))
            losses.append(loss.detach())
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
