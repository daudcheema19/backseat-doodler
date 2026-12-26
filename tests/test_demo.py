"""Browser tests: JavaScript against Python on real drawings, and the page itself. Needs data/ and an exported model."""

import functools
import http.server
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright

if not (Path("demo/model/model.bin").exists() and Path("data/test.npz").exists()):
    pytest.skip("no exported model or data", allow_module_level=True)

from doodler.evaluate import SIZE
from doodler.train import Drawings


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def url():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory="demo"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))  # CHROMIUM: an installed browser to use instead
        yield b
        b.close()


@pytest.fixture(params=[(1200, 900), (375, 740)], ids=["desktop", "phone"])
def page(browser, url, request):
    pg = browser.new_page(viewport=dict(zip(("width", "height"), request.param)))
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(url)
    pg.wait_for_selector("body[data-ready=yes]")
    yield pg
    assert not errors
    pg.close()


def drawings(n):
    d = Drawings("test")
    out = []
    for i in np.random.default_rng(0).choice(len(d), n, replace=False):
        p = d.points[d.start[i] : d.start[i + 1]].astype(np.float32)
        p[:, :2] = p[:, :2] * SIZE / 255 + 0.1
        out.append(p)
    return out


def draw(page, p):
    box = page.locator("#paper").bounding_box()
    for k, (x, y, new) in enumerate(p.tolist()):
        at = box["x"] + x * box["width"], box["y"] + y * box["height"]
        if new:
            if k:
                page.mouse.up()
            page.mouse.move(*at)
            page.mouse.down()
        else:
            page.mouse.move(*at, steps=3)
    page.mouse.up()


def test_browser_model_matches_python(browser, url):
    import torch

    from doodler.model import Doodler

    info = json.loads(Path("demo/model/model.json").read_text())
    H, C = info["hidden"], len(info["words"])
    m, flat, at = Doodler(C, H, info["layers"]).eval(), np.fromfile("demo/model/model.bin", "<f2").astype(np.float32), 0
    for t in m.parameters():
        t.data = torch.from_numpy(flat[at : at + t.numel()].copy()).view(t.shape)
        at += t.numel()
    assert at == len(flat)
    pg = browser.new_page()
    pg.goto(url)
    pg.wait_for_selector("body[data-ready=yes]")
    for p in drawings(8):
        js = pg.evaluate("p => Array.from(model.guess(model.run(model.start(), p)))", p.tolist())
        with torch.no_grad():
            py = m(torch.from_numpy(p)[None])[0, -1].double().softmax(-1).numpy()
        assert np.abs(np.array(js) - py).max() < 1e-4
    pg.close()


def test_simplify(browser, url):
    pg = browser.new_page()
    pg.goto(url)
    assert pg.evaluate("simplify([[0,0],[1,0.01],[2,0],[2,2]], 0.1)") == [[0, 0], [2, 0], [2, 2]]
    assert pg.evaluate("simplify([[0,0],[1,1],[0,0]], 0.1)") == [[0, 0], [1, 1], [0, 0]]
    pg.close()


def test_draw_undo_replay_clear(page):
    first = page.locator("#guesses .word").first
    draw(page, np.array([[0.2, 0.2, 1], [0.7, 0.2, 0], [0.7, 0.7, 0], [0.4, 0.4, 1], [0.5, 0.6, 0]]))
    assert page.evaluate("strokes.length") == 2
    expect(first).not_to_have_text("–")
    shown = page.locator("#guesses .word").all_inner_texts()
    assert len(set(shown)) == 5
    total = page.evaluate("Array.from(current()).reduce((a, b) => a + b)")
    assert abs(total - 1) < 1e-6
    first.click()
    expect(page.locator("#verdict")).to_contain_text(shown[0], ignore_case=True)
    page.click("#replay")
    expect(page.locator("#replay")).to_be_enabled(timeout=9000)
    assert page.locator("#guesses .word").all_inner_texts() == shown
    page.click("#undo")
    assert page.evaluate("strokes.length") == 1
    page.click("#clear")
    expect(first).to_have_text("–")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_guesses_change_while_the_pen_is_down(page):
    box = page.locator("#paper").bounding_box()
    page.mouse.move(box["x"] + 50, box["y"] + 50)
    page.mouse.down()
    seen = set()
    for x, y in [(200, 50), (200, 200), (50, 200), (50, 60), (150, 150)]:
        page.mouse.move(box["x"] + x, box["y"] + y, steps=4)
        page.wait_for_timeout(60)
        seen.add(tuple(page.locator("#guesses .pct").all_inner_texts() + page.locator("#guesses .word").all_inner_texts()))
    page.mouse.up()
    assert len(seen) >= 3


def test_all_guesses_visible_while_drawing(page):
    box = page.locator("#guesses").bounding_box()
    assert box["y"] + box["height"] <= page.viewport_size["height"]


def test_reused_work_gives_the_same_answer(page):
    draw(page, drawings(3)[2])
    again = page.evaluate("""() => { let s = model.start(); strokes.forEach((k, i) => {
        s = model.run(s, toPoints(k, sizeOf(strokes.slice(0, i + 1)))); }); return Array.from(model.guess(s)); }""")
    assert np.abs(np.array(again) - np.array(page.evaluate("Array.from(current())"))).max() < 1e-9
