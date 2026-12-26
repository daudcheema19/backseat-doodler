import json
from pathlib import Path

import numpy as np

from doodler.tuberlin import ALIASES, UNKNOWN, convert, simplify, strokes


def test_simplify_keeps_corners_only():
    p = np.array([[0, 0], [5, 1], [10, 0], [10, 10]], float)
    assert simplify(p, 2).tolist() == [[0, 0], [10, 0], [10, 10]]


def test_svg_strokes():
    svg = '<path id="0" d="M0 0 L10 0 "/><path id="1" d="M0 0 C0 10 10 10 10 0 "/>'
    line, curve = strokes(svg)
    assert line.tolist() == [[0, 0], [10, 0]]
    assert np.allclose(curve[-1], [10, 0]) and np.isclose(curve[:, 1].max(), 7.5)
    p = convert(svg)
    assert p[:, :2].max() == 255 and p[:, 2].sum() == 2


def test_names():
    if Path("data/words.json").exists():
        words = json.loads(Path("data/words.json").read_text())
        assert set(ALIASES.values()) <= set(words) and not set(UNKNOWN) & set(words)
