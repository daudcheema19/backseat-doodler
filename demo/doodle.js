// The model and the line clean-up, without any page code. Matches doodler/model.py.
"use strict";

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  return e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15);
}

class Doodler {
  constructor(info, buffer) {
    this.words = info.words;
    const H = (this.H = info.hidden), C = info.words.length;
    const half = new Uint16Array(buffer), all = Float32Array.from(half, halfToFloat);
    let at = 0;
    const take = (n) => all.subarray(at, (at += n));
    this.layers = Array.from({ length: info.layers }, (_, l) => {
      const F = l ? H : 5;
      return { F, wi: take(3 * H * F), wh: take(3 * H * H), bi: take(3 * H), bh: take(3 * H) };
    });
    this.wo = take(C * H); this.bo = take(C);
    if (at !== all.length) throw new Error("model file has the wrong size");
  }
  start() { return { h: this.layers.map(() => new Float32Array(this.H)), first: null, last: null }; }

  // One more point; returns a new state, so earlier ones can be kept for undo.
  step(state, [x, y, fresh]) {
    const first = state.first || [x, y], last = state.last || [x, y];
    let f = [4 * (x - last[0]), 4 * (y - last[1]), 2 * (x - first[0]), 2 * (y - first[1]), fresh];
    const h = this.layers.map((layer, l) => (f = this.layerStep(layer, f, state.h[l])));
    return { h, first, last: [x, y] };
  }
  layerStep({ F, wi, wh, bi, bh }, f, h) {
    const H = this.H, a = new Float32Array(3 * H), b = new Float32Array(3 * H);
    for (let i = 0; i < 3 * H; i++) {
      let s = bi[i], t = bh[i];
      for (let j = 0, r = i * F; j < F; j++) s += wi[r + j] * f[j];
      for (let j = 0, r = i * H; j < H; j++) t += wh[r + j] * h[j];
      a[i] = s; b[i] = t;
    }
    const next = new Float32Array(H), sig = (v) => 1 / (1 + Math.exp(-v));
    for (let i = 0; i < H; i++) {
      const reset = sig(a[i] + b[i]), keep = sig(a[H + i] + b[H + i]);
      next[i] = (1 - keep) * Math.tanh(a[2 * H + i] + reset * b[2 * H + i]) + keep * h[i];
    }
    return next;
  }
  run(state, points) { for (const p of points) state = this.step(state, p); return state; }

  guess(state) {
    const { H, wo, bo } = this, h = state.h[state.h.length - 1], out = new Float64Array(bo.length);
    let max = -Infinity, sum = 0;
    for (let c = 0; c < out.length; c++) {
      let s = bo[c];
      for (let j = 0; j < H; j++) s += wo[c * H + j] * h[j];
      out[c] = s; if (s > max) max = s;
    }
    for (let c = 0; c < out.length; c++) sum += out[c] = Math.exp(out[c] - max);
    return out.map((v) => v / sum);
  }
  top(p, n = 5) {
    return Array.from(p, (v, i) => ({ word: this.words[i], p: v })).sort((a, b) => b.p - a.p).slice(0, n);
  }
}

// Ramer-Douglas-Peucker: the clean-up Quick, Draw! applied to its drawings.
function simplify(pts, eps) {
  if (pts.length < 3) return pts.slice();
  const keep = new Uint8Array(pts.length), todo = [[0, pts.length - 1]];
  keep[0] = keep[pts.length - 1] = 1;
  while (todo.length) {
    const [a, b] = todo.pop(), [ax, ay] = pts[a], dx = pts[b][0] - ax, dy = pts[b][1] - ay, len = Math.hypot(dx, dy);
    let far = 0, at = -1;
    for (let i = a + 1; i < b; i++) {
      const px = pts[i][0] - ax, py = pts[i][1] - ay;
      const d = len ? Math.abs(px * dy - py * dx) / len : Math.hypot(px, py);
      if (d > far) { far = d; at = i; }
    }
    if (far > eps) { keep[at] = 1; todo.push([a, at], [at, b]); }
  }
  return pts.filter((_, i) => keep[i]);
}

// Raw strokes to model points, cleaned up relative to the size of the drawing so far.
function toPoints(stroke, size) {
  return simplify(stroke, (2 / 255) * size).map(([x, y], i) => [x, y, i === 0 ? 1 : 0]);
}
function sizeOf(strokes) {
  let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
  for (const s of strokes) for (const [x, y] of s) { a = Math.min(a, x); b = Math.max(b, x); c = Math.min(c, y); d = Math.max(d, y); }
  return Math.max(b - a, d - c, 0);
}
