"use strict";
const $ = (id) => document.getElementById(id), canvas = $("paper"), ctx = canvas.getContext("2d");
let model = null, strokes = [], states = [], drawing = null, answer = null, replaying = 0, queued = false;

const colour = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function paint(list) {
  const w = canvas.width;
  ctx.clearRect(0, 0, w, w);
  ctx.strokeStyle = ctx.fillStyle = colour("--ink");
  ctx.lineWidth = w / 110; ctx.lineCap = ctx.lineJoin = "round";
  for (const s of list) {
    ctx.beginPath();
    s.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * w) : ctx.moveTo(x * w, y * w)));
    if (s.length === 1) ctx.lineTo(s[0][0] * w, s[0][1] * w);
    ctx.stroke();
  }
}
function fit() {
  canvas.width = canvas.height = Math.round(canvas.clientWidth * (window.devicePixelRatio || 1));
  paint(strokes);
}

const article = (w) => (/^the |s$|^(animal migration|camouflage|lightning|rain|yoga|broccoli|bread|grass)$/i.test(w) ? w : (/^[aeiou]/i.test(w) ? "an " : "a ") + w);
function remark(top) {
  const w = article(top.word);
  if (top.p >= 0.9) return `That's ${w}. Obviously.`;
  if (top.p >= 0.6) return `I'm pretty sure that's ${w}.`;
  if (top.p >= 0.3) return `Is that ${w}?`;
  if (top.p >= 0.12) return `Could be ${w}…`;
  return "No idea yet. Keep going.";
}
const percent = (p) => (p < 0.01 ? "<1%" : Math.round(p * 100) + "%");
function show(p, say) {
  const top = p ? model.top(p) : [];
  $("guesses").querySelectorAll("button").forEach((b, i) => {
    const g = top[i];
    b.disabled = !g || !!drawing || !!replaying;
    b.querySelector(".word").textContent = g ? g.word : "–";
    b.querySelector(".pct").textContent = g ? percent(g.p) : "";
    b.querySelector("i").style.width = g ? g.p * 100 + "%" : "0";
    b.classList.toggle("yes", !!g && g.word === answer);
  });
  $("remark").textContent = say || (top.length ? remark(top[0]) : "Draw something. I'll tell you what it is.");
}
function buttons() {
  const none = !strokes.length || !!drawing;
  $("undo").disabled = none || !!replaying; $("clear").disabled = none; $("replay").disabled = none || !!replaying;
}

// Finished strokes keep their state, so only the line being drawn is read again.
const before = () => (states.length ? states[states.length - 1] : model.start());
// The start of a line rarely changes as it grows, so it isn't read again either.
let read = [];
function readLine(line) {
  const points = toPoints(line, sizeOf([...strokes, line])), same = (a, b) => a[0] === b[0] && a[1] === b[1];
  let k = 0;
  while (k < points.length && k < read.length && same(points[k], read[k].at)) k++;
  read.length = k;
  for (; k < points.length; k++) read.push({ at: points[k], state: model.step(k ? read[k - 1].state : before(), points[k]) });
  return read[read.length - 1].state;
}
function look() {
  queued = false;
  if (model && drawing) show(model.guess(readLine(drawing)));
}
const current = () => (strokes.length ? model.guess(before()) : null);

const place = (e) => {
  const r = canvas.getBoundingClientRect(), c = (v) => Math.min(1, Math.max(0, v));
  return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)];
};
canvas.addEventListener("pointerdown", (e) => {
  if (!model || drawing || replaying || e.button) return;
  canvas.setPointerCapture(e.pointerId);
  answer = null; $("verdict").textContent = "";
  read = []; drawing = [place(e)]; drawing.id = e.pointerId;
  paint([...strokes, drawing]); buttons(); look();
});
canvas.addEventListener("pointermove", (e) => {
  if (!drawing || e.pointerId !== drawing.id) return;
  const many = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const m of many.length ? many : [e]) drawing.push(place(m));
  paint([...strokes, drawing]);
  if (!queued) { queued = true; requestAnimationFrame(look); }
});
function lift(e) {
  if (!drawing || e.pointerId !== drawing.id) return;
  const s = drawing, state = readLine(s);
  strokes.push(s); states.push(state); drawing = null;
  show(current()); buttons();
}
canvas.addEventListener("pointerup", lift);
canvas.addEventListener("pointercancel", lift);

$("undo").onclick = () => { strokes.pop(); states.pop(); answer = null; $("verdict").textContent = ""; paint(strokes); show(current()); buttons(); };
$("clear").onclick = () => { replaying = 0; strokes = []; states = []; answer = null; $("verdict").textContent = ""; paint(strokes); show(null); buttons(); };

// The drawing cut at a share of its length, and what the model made of it then.
function upTo(share) {
  const length = (s) => s.reduce((t, p, i) => (i ? t + Math.hypot(p[0] - s[i - 1][0], p[1] - s[i - 1][1]) : 0), 0);
  let left = share * strokes.reduce((t, s) => t + length(s), 0), state = model.start(), seen = [];
  for (let k = 0; k < strokes.length; k++) {
    const s = strokes[k], n = length(s);
    if (n <= left || share >= 1) { seen.push(s); state = states[k]; left -= n; continue; }
    const part = [s[0]];
    for (let i = 1; i < s.length; i++) {
      left -= Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]);
      if (left < 0) break;
      part.push(s[i]);
    }
    seen.push(part); state = model.run(state, toPoints(part, sizeOf(seen)));
    break;
  }
  return { seen, p: model.guess(state) };
}
$("guesses").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || b.disabled) return;
  answer = b.querySelector(".word").textContent;
  const at = Array.from({ length: 51 }, (_, i) => i / 50).find((s) => model.top(upTo(s).p, 1)[0].word === answer);
  $("verdict").textContent = at === undefined ? `Fine, ${article(answer)}. It was on my list.`
    : `Knew it. ${article(answer)[0].toUpperCase() + article(answer).slice(1)} was my top guess ${Math.round(at * 100)}% of the way in.`;
  show(current());
});
$("replay").onclick = () => {
  const run = (replaying = performance.now()), time = Math.min(8000, 2500 + 700 * strokes.length);
  buttons();
  requestAnimationFrame(function frame(now) {
    if (replaying !== run) return;
    const share = Math.min(1, Math.max(0, now - run) / time), { seen, p } = upTo(share);
    if (share >= 1) { replaying = 0; paint(strokes); show(current()); buttons(); return; }
    paint(seen); show(p);
    requestAnimationFrame(frame);
  });
};

addEventListener("resize", fit);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => paint(strokes));
fit(); buttons();
(async () => {
  try {
    const get = async (f) => { const r = await fetch("model/" + f); if (!r.ok) throw new Error(r.status); return r; };
    const [info, bin] = await Promise.all([get("model.json").then((r) => r.json()), get("model.bin").then((r) => r.arrayBuffer())]);
    model = new Doodler(info, bin);
    $("known").textContent = info.words.join(", ");
    $("count").textContent = info.words.length;
    show(null);
    document.body.dataset.ready = "yes";
  } catch (err) {
    console.error(err);
    $("remark").textContent = "The model didn't load. Try refreshing the page.";
  }
})();
