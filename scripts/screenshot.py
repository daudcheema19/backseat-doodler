"""Draw a real test drawing on the page and take pictures: uv run python -m scripts.screenshot bicycle OUT_DIR"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from doodler.evaluate import SIZE, cut
from doodler.train import ROOT, Drawings
from tests.test_demo import draw

word, out = sys.argv[1], Path(sys.argv[2])
d, words = Drawings("test"), json.loads((ROOT / "words.json").read_text())
i = d.by_class[words.index(word)][int(sys.argv[3]) if len(sys.argv) > 3 else 0]
p = d.points[d.start[i] : d.start[i + 1]].astype(np.float32)
p[:, :2] = p[:, :2] * SIZE / 255 + 0.12
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    for name, w, h, share, scheme in (("part", 1100, 860, 0.4, "light"), ("full", 1100, 860, 1, "dark"), ("phone", 375, 740, 1, "light")):
        pg = b.new_page(viewport={"width": w, "height": h}, color_scheme=scheme)
        pg.goto("http://127.0.0.1:8123/")
        pg.wait_for_selector("body[data-ready=yes]")
        draw(pg, cut(p, share))
        if share == 1:
            pg.locator("#guesses button").first.click()
        pg.screenshot(path=str(out / f"{word}-{name}.png"))
        print(name, pg.locator("#remark").inner_text(), pg.locator("#guesses button").all_inner_texts(), pg.locator("#verdict").inner_text())
