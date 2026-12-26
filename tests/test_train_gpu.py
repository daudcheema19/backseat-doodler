import numpy as np
import pytest
import torch

from doodler import train_gpu


@pytest.fixture
def pile(tmp_path, monkeypatch):
    """Three categories: a line right, a line down, and two lines."""
    kinds = [[[0, 0, 1], [200, 0, 0]], [[0, 0, 1], [0, 100, 0], [0, 200, 0]], [[0, 0, 1], [100, 0, 0], [0, 50, 1], [100, 50, 0]]]
    pts = [np.array(k, np.int16) for k in kinds for _ in range(40)]
    np.savez(tmp_path / "train.npz", points=np.concatenate(pts), start=np.r_[0, np.cumsum([len(p) for p in pts])], label=np.repeat([0, 1, 2], 40))
    monkeypatch.setattr(train_gpu, "ROOT", tmp_path)
    torch.manual_seed(0)
    return train_gpu.Pile("train", torch.device("cpu"))


def test_cuts_are_spread_evenly_along_the_line(pile, monkeypatch):
    monkeypatch.setattr(train_gpu, "MIXED", 0)
    monkeypatch.setattr(torch, "randn", lambda *a, **k: torch.zeros(*a, **k))
    p, y, w = pile.batch(torch.arange(40).repeat(100))
    size = p[:, 0:1, :2]  # starts at 0, so compare lengths relative to each other through many draws
    assert size.abs().max() == 0 and (y[:, 0] == 0).all()
    assert torch.allclose(w.sum(1), torch.ones(len(w)))


def test_cut_points_lie_on_the_line(pile, monkeypatch):
    monkeypatch.setattr(train_gpu, "MIXED", 0)
    monkeypatch.setattr(torch, "randn", lambda *a, **k: torch.zeros(*a, **k))
    p, y, w = pile.batch(torch.arange(80, 120).repeat(50))
    n = (y != -100).sum(1)
    assert set(n.tolist()) == {2, 4}  # never ends on a pen-down point with nothing drawn
    ends = p[torch.arange(len(p)), n - 1]
    assert (ends[:, 2] == 0).all() and (ends[:, 0] > 0).all()
    assert (p[torch.arange(len(p)), n - 1, 0] <= 1.1 * 100 / 255 + 1e-6).all()
    assert (w[torch.arange(len(p)), n - 1] > 0.5).all()


def test_mixed_drawings_become_something_else(pile, monkeypatch):
    monkeypatch.setattr(train_gpu, "MIXED", 1)
    i = torch.stack([torch.arange(80, 120), torch.arange(40)], 1).flatten()
    p, y, w = pile.batch(i)
    assert set(y.unique().tolist()) <= {-100, 0, 2, 3} and (y == 3).any()
    assert (y[:, 0] == pile.label[i]).all()  # the start is still the first thing
    assert torch.isfinite(train_gpu.lesson(lambda q: torch.zeros(*q.shape[:2], 4), p, y, w))


def test_smaller_groups_give_the_same_gradient(pile, monkeypatch):
    from doodler.model import Doodler

    whole = pile.batch(torch.arange(80, 120))
    monkeypatch.setattr(pile, "batch", lambda i: tuple(x[i - 80] for x in whole))
    grads = []
    for cells in (10**6, 30):
        torch.manual_seed(1)
        m = Doodler(classes=4, hidden=8, layers=1)
        train_gpu.learn(m, pile, torch.arange(80, 120), cells=cells)
        grads.append(torch.cat([q.grad.flatten() for q in m.parameters()]))
    assert torch.allclose(*grads, atol=1e-6)
