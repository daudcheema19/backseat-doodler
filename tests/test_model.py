import numpy as np
import torch

from doodler.data import points
from doodler.evaluate import cut, probabilities, scores
from doodler.model import Doodler


def test_never_looks_ahead():
    torch.manual_seed(0)
    m, p = Doodler(classes=5, hidden=16, layers=1), torch.rand(2, 12, 3)
    changed = p.clone()
    changed[:, 7:] = torch.rand(2, 5, 3)
    a, b = m(p), m(changed)
    assert torch.allclose(a[:, :7], b[:, :7]) and not torch.allclose(a[:, 7:], b[:, 7:])


def test_points_mark_new_strokes():
    p = points([[[0, 10, 20], [0, 0, 5]], [[7], [8]], [[1, 2], [3, 4]]])
    assert p.tolist() == [[0, 0, 1], [10, 0, 0], [20, 5, 0], [7, 8, 1], [1, 3, 1], [2, 4, 0]]


def test_cut_uses_line_length_and_skips_pen_up_moves():
    p = np.array([[0, 0, 1], [10, 0, 0], [50, 50, 1], [50, 60, 0]], np.float32)  # two lines of 10
    assert cut(p, 0.25).tolist() == [[0, 0, 1], [5, 0, 0]]
    assert cut(p, 0.75).tolist() == [[0, 0, 1], [10, 0, 0], [50, 50, 1], [50, 55, 0]]
    assert len(cut(p, 1.0)) == 4 and p[1, 0] == 10
    assert len(cut(np.array([[3, 3, 1]], np.float32), 0.5)) == 1  # a dot


def test_probabilities_ignore_padding():
    torch.manual_seed(0)
    m, rng = Doodler(classes=5, hidden=16, layers=1).eval(), np.random.default_rng(0)
    d = [rng.random((n, 3)).astype(np.float32) for n in (3, 30, 9)]
    together = probabilities(m, d)
    for i, one in enumerate(d):
        assert np.allclose(together[i], probabilities(m, [one])[0], atol=1e-5)


def test_scores():
    p = np.array([[0.85, 0.05, 0.02, 0.02, 0.03, 0.03], [0.05, 0.85, 0.02, 0.02, 0.03, 0.03]])
    r = scores(p, np.array([0, 2]))
    assert r["top1"] == 0.5 and abs(r["calibration_gap"] - 0.35) < 1e-6
