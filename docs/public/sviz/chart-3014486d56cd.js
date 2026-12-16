// sviz, the charts: curves and measures over two axes.
//
//   1. numbers    texts, graduations, scales
//   2. Samples    the columns of one state of an item, and what is drawn of them
//   3. open       the window

const WORDS = {
  en: { log: "log", table: "table", whole: "whole", out: "values ≤ 0 not shown", display: "display", low: "low", high: "high",
    help: "drag sideways: zoom · double click: the whole · with the navigation on, pinch or ctrl + wheel: zoom, wheel: move", rows: (a, b) => `the last ${a} rows of ${b}`, at: "at" },
  fr: { log: "log", table: "tableau", whole: "tout voir", out: "valeurs ≤ 0 non affichées", display: "affichage", low: "bas", high: "haut",
    help: "glisser de côté : zoomer · double clic : tout voir · navigation allumée, pincer ou ctrl + molette : zoomer, molette : déplacer", rows: (a, b) => `les ${a} dernières lignes sur ${b}`, at: "à" },
};

const CSS = `
.sviz-legend{margin-left:4px} .sviz-chart{position:absolute;inset:0;display:flex;flex-direction:column} .sviz-chart.fixed{position:relative}
.sviz-legend{display:flex;flex-wrap:wrap;gap:2px 12px;flex:1;min-width:0}
.sviz-window .sviz-legend button{border:0;padding:0;color:var(--sviz-fg);font-size:13px;display:inline-flex;align-items:center;gap:6px} .sviz-window .sviz-legend button[aria-pressed=false]{color:var(--sviz-dim);text-decoration:line-through}
.sviz-key{width:14px;height:0;border-top:3px solid;flex:none} .sviz-key.dash{border-top-style:dashed} .sviz-key.points{width:9px;height:9px;border:0;border-radius:50%}
.sviz-ylabel,.sviz-xlabel,.sviz-note{color:var(--sviz-dim);font-size:12px} .sviz-ylabel{padding:0 10px} .sviz-xlabel{text-align:center;padding:0 10px 6px} .sviz-note{padding:0 10px 4px} .sviz-ylabel:empty,.sviz-xlabel:empty,.sviz-note:empty{display:none}
.sviz-plot{flex:1;min-height:0;position:relative} .sviz-plot svg{position:absolute;inset:0;display:block;touch-action:pan-y;cursor:crosshair;overflow:hidden}
.sviz-plot text{fill:var(--sviz-dim);font:12px -apple-system,system-ui,sans-serif;font-variant-numeric:tabular-nums}
.sviz-tip{position:absolute;z-index:2;display:none;pointer-events:none;white-space:nowrap;background:var(--sviz-panel);border:1px solid var(--sviz-edge);border-radius:6px;padding:5px 9px;color:var(--sviz-fg);font-size:12px}
.sviz-tip div{display:flex;align-items:center;gap:6px} .sviz-tip b{color:var(--sviz-strong);font-variant-numeric:tabular-nums} .sviz-tip .dim{color:var(--sviz-dim)}
.sviz-table{position:absolute;inset:0;overflow:auto} .sviz-table table{border-collapse:collapse;margin:0;width:auto;min-width:50%;font-size:12px;font-variant-numeric:tabular-nums}
.sviz-table th,.sviz-table td{text-align:right;padding:3px 12px;border-bottom:1px solid var(--sviz-line);color:var(--sviz-fg)} .sviz-table th{position:sticky;top:0;background:var(--sviz-bg);color:var(--sviz-dim);font-weight:500}
`;
let styled = false;

const L = 58, R = 16, T = 10, B = 24, ROWS = 1000, SVG = "http://www.w3.org/2000/svg";

// ── 1. numbers ───────────────────────────────────────────────────────────────

const text = (v, p = 5) => { const a = Math.abs(v); return v === 0 ? "0" : a >= 1e7 || a < 1e-4 ? (+v.toPrecision(p)).toExponential() : String(+v.toPrecision(p)); };

// the same number of digits for all of them, the smallest that says each one exactly
function labels(ticks) {
  for (let p = 1; p < 16; p++) if (ticks.every(v => Math.abs(+v.toPrecision(p) - v) <= 1e-9 * Math.abs(v))) return ticks.map(v => text(v, p));
  return ticks.map(v => text(v, 15));
}

function even(a, b, n) {                     // graduations at 1, 2 or 5 times a power of ten
  const r = (b - a) / Math.max(1, n), p = 10 ** Math.floor(Math.log10(r)), m = r / p, s = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p, t = [];
  if (!(s > 0) || !isFinite(s)) return [a];
  for (let k = Math.ceil(a / s - 1e-9); k * s <= b + 1e-9 * s; k++) t.push(+(k * s).toPrecision(12));
  return t;
}

function decades(a, b, n) {                  // a and b are exponents
  const span = b - a, every = Math.max(1, Math.ceil(span / Math.max(1, n))), t = [];
  for (let e = Math.floor(a); e <= b; e++) for (const m of span > 3 ? [1] : [1, 2, 5]) {
    const x = e + Math.log10(m);
    if (x >= a && x <= b && (span <= 3 || e % every === 0)) t.push(+`${m}e${e}`);
  }
  return t.length > 1 ? t : even(10 ** a, 10 ** b, n).filter(v => v > 0);
}

// ── 2. Samples ───────────────────────────────────────────────────────────────

class Samples {
  constructor(view) { for (const c of ["x", "y", "low", "high"]) this[c] = view.column(); this.view = view; this.done = 0; this.begun = false; this.sorted = true; this.errors = false; }

  // what the journal said since the last time; false while a file is on its way
  fold(state) {
    if (!this.begun) { if (state.set && !this.extend(state.set)) return false; this.begun = true; }
    for (; this.done < state.added.length; this.done++) {
      const a = state.added[this.done];
      if (!Array.isArray(a)) { if (!this.extend(a)) return false; } else this.push(...a.map(v => v === null ? NaN : v));
      state.added[this.done] = null;
    }
    return true;
  }
  push(x, y, low = y, high = y) {
    if (this.x.n && !(x >= this.x.a[this.x.n - 1])) this.sorted = false;
    if (low !== high) this.errors = true;
    this.x.push(x); this.y.push(y); this.low.push(low); this.high.push(high);
  }
  extend(set) {
    const c = {}; let missing = false;
    for (const k in set) if (!(c[k] = this.view.numbers(set[k]))) missing = true;      // ( all are asked at once )
    if (missing) return false;
    for (let i = 0; i < c.x.length; i++) if (this.x.n + i && !(c.x[i] >= (i ? c.x[i - 1] : this.x.a[this.x.n - 1]))) { this.sorted = false; break; }
    if (c.low) this.errors = true;
    this.x.extend(c.x); this.y.extend(c.y); this.low.extend(c.low || c.y); this.high.extend(c.high || c.y);
    for (const k in set) this.view.forget(set[k]);
    return true;
  }
  get n() { return this.x.n; }

  below(x) { let a = 0, b = this.n; const X = this.x.a; while (a < b) { const m = (a + b) >> 1; if (X[m] < x) a = m + 1; else b = m; } return a; }      // ( sorted )
  range(x0, x1) { return this.sorted ? [Math.max(0, this.below(x0) - 1), Math.min(this.n, this.below(x1) + 2)] : [0, this.n]; }

  // the line through one column; where there are many more samples than pixels, only what each pixel shows: first, lowest, highest, last
  path(c, X, Y, x0, x1, reverse) {
    const [a, b] = this.range(x0, x1), x = this.x.a, v = c.a, out = []; let pen = false;
    const point = i => { const px = X(x[i]), py = Y(v[i]); if (isFinite(px) && isFinite(py)) { out.push((pen ? "L" : "M") + px.toFixed(1) + " " + py.toFixed(1)); pen = true; } else pen = false; };
    if (reverse) { for (const i of this.thin(c, X, a, b).reverse()) point(i); return out.join(""); }
    for (const i of this.thin(c, X, a, b)) point(i);
    return out.join("");
  }
  thin(c, X, a, b) {
    const x = this.x.a, v = c.a, all = [];
    if (!this.sorted || b - a < 4000) { for (let i = a; i < b; i++) all.push(i); return all; }
    for (let i = a; i < b;) {
      const px = Math.round(X(x[i])); let j = i, low = -1, high = -1, hole = -1;
      do {
        if (v[j] !== v[j]) hole = j;
        else { if (low < 0 || v[j] < v[low]) low = j; if (high < 0 || v[j] > v[high]) high = j; }
        j++;
      } while (j < b && Math.round(X(x[j])) === px);
      all.push(...[...new Set([i, low, high, hole, j - 1])].filter(k => k >= 0).sort((p, q) => p - q));
      i = j;
    }
    return all;
  }
  nearest(x) {
    if (!this.n) return -1;
    if (this.sorted) { const i = this.below(x); return i === this.n ? i - 1 : i && x - this.x.a[i - 1] <= this.x.a[i] - x ? i - 1 : i; }
    let b = 0; for (let i = 1; i < this.n; i++) if (Math.abs(this.x.a[i] - x) < Math.abs(this.x.a[b] - x)) b = i;
    return b;
  }
}

// ── 3. open ──────────────────────────────────────────────────────────────────

export function open(w) {
  const { view, clock } = w, words = WORDS[view.lang], o = { ...w.settings, ...w.options }, series = [], built = new WeakMap();
  if (!styled) { styled = true; view.element("style", "", document.head, CSS); }
  const svg = (tag, a, parent, t) => { const e = document.createElementNS(SVG, tag); for (const k in a) e.setAttribute(k, a[k]); if (t !== undefined) e.textContent = t; parent.append(e); return e; };
  const toggle = (b, on) => b.setAttribute("aria-pressed", on);

  const legend = view.element("div", "sviz-legend", w.tools);
  const box = view.element("div", "sviz-chart", w.body), height = o.height || (view.pin.embedded ? 280 : 0);
  if (height) { box.classList.add("fixed"); box.style.height = height + "px"; }
  view.write(view.element("div", "sviz-ylabel", box), o.ylabel);
  const plot = view.element("div", "sviz-plot", box), note = view.element("div", "sviz-note", box); view.write(view.element("div", "sviz-xlabel", box), o.xlabel);
  const root = svg("svg", { role: "img" }, plot), tip = view.element("div", "sviz-tip", plot), sheet = view.element("div", "sviz-table", plot);
  root.setAttribute("aria-label", w.name);

  const axis = typeof o.x_is_instant === "string" ? clock.axes.indexOf(o.x_is_instant) : clock.axes.length - 1;
  let log = !!o.log, zoom = null, table = false, scale = null, marks = null, from = null, over = null;

  w.panel.section(words.display, kit => {
    const row = kit.buttons(); kit.button(words.log, () => { log = !log; kit.again(); view.redraw(); }, row, log); kit.button(words.table, () => { table = !table; kit.again(); view.redraw(); }, row, table);
    kit.button(words.whole, () => { zoom = null; view.redraw(); }, row); kit.text(words.help);
  });

  // the samples seen now, one entry per visible series that has some
  const seen = () => series.flatMap(s => {
    if (s.hidden) return [];
    const state = s.item.state(clock.now);
    if (!state) return [];
    if (!built.has(state)) built.set(state, new Samples(view));
    const d = built.get(state);
    if (d.fold(state)) s.shown = d;          // while a file is on its way, what was there stays
    return s.shown && s.shown.n ? [{ s, d: s.shown }] : [];
  });

  function extent(list) {
    let x0 = Infinity, x1 = -Infinity, out = 0; const fx = o.xlog ? Math.log10 : v => v, fy = log ? Math.log10 : v => v;
    for (const { d } of list) for (let i = 0; i < d.n; i++) { const v = fx(d.x.a[i]); if (isFinite(v)) { if (v < x0) x0 = v; if (v > x1) x1 = v; } }
    if (x0 === x1) { x0 -= .5; x1 += .5; }
    const [a, b] = zoom || [x0, x1]; let y0 = Infinity, y1 = -Infinity;
    for (const { d } of list) {
      const [i0, i1] = o.xlog ? [0, d.n] : d.range(a, b);
      for (let i = i0; i < i1; i++) {
        const x = fx(d.x.a[i]); if (!(x >= a && x <= b)) continue;
        if (log && d.y.a[i] <= 0 || o.xlog && d.x.a[i] <= 0) out++;
        for (const c of d.errors ? [d.low, d.high, d.y] : [d.y]) { const v = fy(c.a[i]); if (isFinite(v)) { if (v < y0) y0 = v; if (v > y1) y1 = v; } }
      }
    }
    if (y0 > y1) { y0 = 0; y1 = 1; }
    const pad = .06 * (y1 - y0) || Math.abs(y0) * .05 || .5;
    return { x0: a, x1: b, y0: y0 - pad, y1: y1 + pad, fx, fy, out, empty: x0 > x1 };
  }

  function draw() {
    const list = seen();
    root.style.display = table ? "none" : ""; sheet.style.display = table ? "" : "none"; note.textContent = ""; if (table) { tip.style.display = "none"; return rows(list); }
    const W = plot.clientWidth, H = plot.clientHeight; root.setAttribute("width", W); root.setAttribute("height", H);
    const e = extent(list); root.textContent = ""; scale = null;
    if (W < 80 || H < 60 || e.empty) { tip.style.display = "none"; return; }
    if (e.out) note.textContent = `${e.out} ${words.out}`;
    const X = v => L + (e.fx(v) - e.x0) / (e.x1 - e.x0) * (W - L - R), Y = v => T + (e.y1 - e.fy(v)) / (e.y1 - e.y0) * (H - T - B);
    scale = { X, Y, W, H, e, list };

    const ty = log ? decades(e.y0, e.y1, H / 45) : even(e.y0, e.y1, H / 50), tx = o.xlog ? decades(e.x0, e.x1, W / 80) : even(e.x0, e.x1, Math.min(10, W / 90));
    labels(ty).forEach((t, i) => { const y = Y(ty[i]); svg("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: "var(--sviz-line)" }, root); svg("text", { x: L - 8, y: y + 4, "text-anchor": "end" }, root, t); });
    labels(tx).forEach((t, i) => { const x = X(tx[i]); svg("line", { x1: x, x2: x, y1: H - B, y2: H - B + 4, stroke: "var(--sviz-dim)" }, root); svg("text", { x, y: H - B + 17, "text-anchor": "middle" }, root, t); });

    const inner = svg("svg", { x: L, y: 0, width: W - L - R, height: H - B, viewBox: `${L} 0 ${W - L - R} ${H - B}` }, root), a = o.xlog ? 10 ** e.x0 : e.x0, b = o.xlog ? 10 ** e.x1 : e.x1;
    for (const { s, d } of list) if (s.item.kind === "line") {
      if (d.errors) band(d, X, Y, a, b, s, inner);
      svg("path", { d: d.path(d.y, X, Y, a, b), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", ...(s.dash ? { "stroke-dasharray": "7 5" } : {}) }, inner);
      if (d.n === 1) svg("circle", { cx: X(d.x.a[0]), cy: Y(d.y.a[0]), r: 4, fill: s.color }, inner);
    } else {
      const [i0, i1] = d.range(a, b), dots = [], bars = [];
      for (let i = i0; i < i1; i++) {
        const x = X(d.x.a[i]), y = Y(d.y.a[i]); if (!isFinite(x) || !isFinite(y)) continue;
        dots.push(`M${x.toFixed(1)} ${y.toFixed(1)}h0`);
        if (d.low.a[i] !== d.high.a[i]) { const yl = Y(d.low.a[i]); bars.push(`M${x.toFixed(1)} ${(isFinite(yl) ? yl : H).toFixed(1)}V${Y(d.high.a[i]).toFixed(1)}`); }
      }
      const size = dots.length > 2000 ? 3 : dots.length > 300 ? 5 : 8;
      if (bars.length) svg("path", { d: bars.join(""), stroke: s.color, "stroke-width": 1.5 }, inner);
      if (size > 3) svg("path", { d: dots.join(""), stroke: "var(--sviz-bg)", "stroke-width": size + 3, "stroke-linecap": "round" }, inner);
      svg("path", { d: dots.join(""), stroke: s.color, "stroke-width": size, "stroke-linecap": "round", class: "sviz-dots" }, inner);
    }
    if (o.x_is_instant && clock.now[axis] !== null) svg("line", { x1: X(clock.now[axis]), x2: X(clock.now[axis]), y1: T, y2: H - B, stroke: "var(--sviz-accent)", class: "sviz-now" }, inner);
    marks = { select: svg("rect", { class: "sviz-mark", y: T, height: Math.max(0, H - T - B), x: 0, width: 0, fill: "var(--sviz-accent)", "fill-opacity": .15 }, inner), line: svg("line", { class: "sviz-mark", y1: T, y2: H - B, stroke: "var(--sviz-dim)", visibility: "hidden" }, inner),
      dots: list.map(({ s }) => svg("circle", { class: "sviz-mark", r: 4.5, fill: s.color, stroke: "var(--sviz-bg)", "stroke-width": 2, visibility: "hidden" }, inner)) };
    if (over !== null) hover(over);
  }

  function band(d, X, Y, a, b, s, parent) {  // between the two bounds; below what a log scale shows, down to the bottom
    const bottom = plot.clientHeight, low = v => { const y = Y(v); return isFinite(y) || v !== v ? y : bottom; };
    const up = d.path(d.high, X, Y, a, b), down = d.path(d.low, X, low, a, b, true);
    if (up && down) svg("path", { d: up + "L" + down.slice(1) + "Z", fill: s.color, "fill-opacity": .2, class: "sviz-band" }, parent);
  }

  // the samples nearest to the pointer: by x, the same for all the series
  function hover(px) {
    if (!scale) return;
    const { X, Y, W, H, e, list } = scale, f = e.x0 + (Math.max(L, Math.min(W - R, px)) - L) / (W - L - R) * (e.x1 - e.x0), x = o.xlog ? 10 ** f : f;
    if (from !== null) { marks.select.setAttribute("x", Math.min(from, px)); marks.select.setAttribute("width", Math.abs(px - from)); }
    const near = list.map(({ d }) => { const i = d.nearest(x); return i < 0 || !(X(d.x.a[i]) >= L - 1 && X(d.x.a[i]) <= W - R + 1) ? -1 : i; });
    let at = null; list.forEach(({ d }, k) => { if (near[k] >= 0 && (at === null || Math.abs(d.x.a[near[k]] - x) < Math.abs(at - x))) at = d.x.a[near[k]]; });
    if (at === null) return leave();
    marks.line.setAttribute("x1", X(at)); marks.line.setAttribute("x2", X(at)); marks.line.setAttribute("visibility", "visible");
    tip.textContent = ""; view.element("div", "dim", tip, `${o.xlabel && !/\\\(/.test(o.xlabel) ? o.xlabel : "x"} ${text(at, 7)}`);
    list.forEach(({ s, d }, k) => {
      const i = near[k], y = i < 0 ? NaN : Y(d.y.a[i]), dot = marks.dots[k];
      dot.setAttribute("visibility", isFinite(y) ? "visible" : "hidden"); if (i < 0) return;
      if (isFinite(y)) { dot.setAttribute("cx", X(d.x.a[i])); dot.setAttribute("cy", y); }
      const row = view.element("div", "", tip); key(s, row); view.element("b", "", row, isFinite(d.y.a[i]) ? text(d.y.a[i]) : "—");
      if (d.low.a[i] !== d.high.a[i] && isFinite(d.y.a[i])) view.element("span", "dim", row, `[ ${text(d.low.a[i], 4)} , ${text(d.high.a[i], 4)} ]`);
      view.element("span", "", row, s.plain); if (d.x.a[i] !== at) view.element("span", "dim", row, `( ${words.at} ${text(d.x.a[i], 7)} )`);
    });
    tip.style.display = "block";
    const left = X(at) + 14; tip.style.left = (left + tip.offsetWidth > W ? Math.max(0, X(at) - 14 - tip.offsetWidth) : left) + "px"; tip.style.top = T + 4 + "px";
  }
  function leave() { tip.style.display = "none"; if (marks) { marks.line.setAttribute("visibility", "hidden"); marks.dots.forEach(d => d.setAttribute("visibility", "hidden")); } }

  const where = e => e.clientX - root.getBoundingClientRect().left;
  root.addEventListener("pointerdown", e => { if (e.button || !scale) return; from = where(e); root.setPointerCapture(e.pointerId); });
  root.addEventListener("pointermove", e => hover(over = where(e)));
  root.addEventListener("pointerleave", () => { over = null; leave(); });
  root.addEventListener("pointercancel", () => { from = null; view.redraw(); });
  root.addEventListener("pointerup", e => {
    if (from === null || !scale) return;
    const { W, e: x } = scale, value = p => x.x0 + (Math.max(L, Math.min(W - R, p)) - L) / (W - L - R) * (x.x1 - x.x0), a = Math.min(from, where(e)), b = Math.max(from, where(e));
    from = null;
    if (b - a > 8) zoom = [value(a), value(b)];
    else if (o.x_is_instant) clock.nearest(o.xlog ? 10 ** value(a) : value(a), axis);
    view.redraw();
  });
  root.addEventListener("dblclick", () => { zoom = null; view.redraw(); });
  root.addEventListener("wheel", e => {
    if (!scale) return; if (!w.nav.on()) return w.nav.pulse();
    const { e: x, W } = scale, wide = W - L - R, span = x.x1 - x.x0;
    if (e.ctrlKey || e.metaKey) { const k = Math.exp(e.deltaY * .01), c = x.x0 + (Math.max(L, Math.min(W - R, where(e))) - L) / wide * span; zoom = [c - (c - x.x0) * k, c + (x.x1 - c) * k]; }
    else if (zoom) { const d = (e.deltaX + e.deltaY) / wide * span; zoom = [x.x0 + d, x.x1 + d]; } else return;      // ( all of it is there: the wheel is for the page )
    e.preventDefault(); view.redraw();
  }, { passive: false });

  function rows(list) {                      // one row per x, one column per series
    const all = new Map(), top = sheet.scrollTop;
    list.forEach(({ d }, k) => { for (let i = 0; i < d.n; i++) { const x = d.x.a[i]; if (!all.has(x)) all.set(x, []); all.get(x)[k] = d.y.a[i]; } });
    const xs = [...all.keys()].sort((a, b) => a - b), cut = xs.slice(-ROWS); sheet.textContent = "";
    const t = view.element("table", "", sheet), head = view.element("tr", "", view.element("thead", "", t)), body = view.element("tbody", "", t);
    view.write(view.element("th", "", head), o.xlabel || "x"); for (const { s } of list) view.write(view.element("th", "", head), s.item.name || "y");
    for (const x of cut) { const r = view.element("tr", "", body), v = all.get(x); view.element("td", "", r, text(x, 10)); list.forEach((_, k) => view.element("td", "", r, v[k] === undefined || v[k] !== v[k] ? "" : text(v[k], 6))); }
    if (cut.length < xs.length) note.textContent = words.rows(cut.length, xs.length);
    sheet.scrollTop = top;
  }

  const key = (s, parent) => { const k = view.element("i", "sviz-key" + (s.item.kind === "points" ? " points" : s.dash ? " dash" : ""), parent); k.style[s.item.kind === "points" ? "background" : "borderColor"] = s.color; return k; };

  // ── what is saved: the same drawing, complete in itself: its colours said, its title, its names
  const LIGHT = { "--sviz-bg": "#ffffff", "--sviz-fg": "#222222", "--sviz-strong": "#000000", "--sviz-dim": "#555555", "--sviz-line": "#dddddd", "--sviz-accent": "#2266cc" }, plain = t => (t || "").replace(/\\\(|\\\)|\$\$/g, "").trim();
  function saved({ light, film } = {}) {
    const was = table; table = false; draw(); const W = plot.clientWidth, H = plot.clientHeight, style = getComputedStyle(root), colour = v => v.replace(/var\((--[\w-]+)\)/g, (_, n) => light && LIGHT[n] || style.getPropertyValue(n).trim());
    const names = series.filter(s => !s.hidden && s.item.name), out = document.createElementNS(SVG, "svg"), top = 30 + (o.ylabel ? 18 : 0), all = top + H + (o.xlabel ? 22 : 0), copy = root.cloneNode(true);
    for (const [k, v] of Object.entries({ xmlns: SVG, width: W, height: all, viewBox: `0 0 ${W} ${all}`, "font-family": "Helvetica, Arial, sans-serif", "font-size": 12 })) out.setAttribute(k, v);
    svg("rect", { width: W, height: all, fill: "var(--sviz-bg)" }, out); const ink = document.createElement("canvas").getContext("2d"), wide = (t, bold) => { ink.font = `${bold ? "bold " : ""}13px Helvetica, Arial, sans-serif`; return ink.measureText(t).width; };
    let x = 10; if (w.name) { svg("text", { x, y: 19, fill: "var(--sviz-strong)", "font-weight": "bold", "font-size": 13 }, out, plain(w.name)); x += wide(plain(w.name), true) + 16; }
    for (const s of names) {
      if (s.item.kind === "points") svg("circle", { cx: x + 7, cy: 15, r: 4.5, fill: s.color }, out); else svg("path", { d: `M${x} 15h14`, stroke: s.color, "stroke-width": 3, ...(s.dash ? { "stroke-dasharray": "5 3" } : {}) }, out);
      svg("text", { x: x + 20, y: 19, fill: "var(--sviz-fg)", "font-size": 13 }, out, plain(s.item.name)); x += 34 + wide(plain(s.item.name));
    }
    if (o.ylabel) svg("text", { x: 10, y: 38, fill: "var(--sviz-dim)" }, out, plain(o.ylabel)); if (o.xlabel) svg("text", { x: L + (W - L - R) / 2, y: all - 8, fill: "var(--sviz-dim)", "text-anchor": "middle" }, out, plain(o.xlabel));
    for (const e of copy.querySelectorAll(film ? ".sviz-mark" : ".sviz-mark,.sviz-now")) e.remove(); for (const a of ["style", "role", "aria-label"]) copy.removeAttribute(a);
    for (const t of copy.querySelectorAll("text")) t.setAttribute("fill", "var(--sviz-dim)"); copy.setAttribute("y", top); out.append(copy);
    for (const e of out.querySelectorAll("*")) for (const a of ["fill", "stroke"]) if (e.hasAttribute(a)) e.setAttribute(a, colour(e.getAttribute(a)));
    if (was) { table = true; draw(); }
    return { text: new XMLSerializer().serializeToString(out), W, H: all };
  }
  async function picture({ scale: k = 1, light, film } = {}) {
    const { text, W, H } = saved({ light, film }), url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" })), i = new Image(), c = document.createElement("canvas");
    try { i.src = url; await i.decode(); } finally { URL.revokeObjectURL(url); }
    c.width = Math.round(W * k); c.height = Math.round(H * k); c.getContext("2d").drawImage(i, 0, 0, c.width, c.height); return c;
  }
  function csv() {                           // one row per x, in order; a hole where a series has nothing there
    const list = seen(), quoted = t => /[",\n]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t, columns = [], all = new Map();
    for (const { s, d } of list) { const name = plain(s.item.name) || "y"; columns.push([name, d, d.y]); if (d.errors) columns.push([`${name} ${words.low}`, d, d.low], [`${name} ${words.high}`, d, d.high]); }
    columns.forEach(([, d, c], k) => { for (let i = 0; i < d.n; i++) { const x = d.x.a[i]; if (!all.has(x)) all.set(x, []); all.get(x)[k] = c.a[i]; } });
    const lines = [...all.keys()].sort((a, b) => a - b).map(x => [x, ...columns.map((_, k) => all.get(x)[k])].map(v => v === undefined || v !== v ? "" : String(v)).join());
    return [[plain(o.xlabel) || "x", ...columns.map(c => c[0])].map(quoted).join(), ...lines, ""].join("\n");
  }

  new ResizeObserver(() => view.redraw()).observe(plot);
  return {
    item(item) {                             // eight hues, in a fixed order; past them the same ones, dashed
      const k = series.length, s = { item, color: item.options.color || `var(--sviz-${k % 8 + 1})`, dash: k >= 8, hidden: false, shown: null, plain: item.name.replace(/\\\(|\\\)/g, "") };
      series.push(s);
      if (!item.name) return;
      const b = view.element("button", "", legend); b.type = "button"; b.onclick = () => { s.hidden = !s.hidden; toggle(b, !s.hidden); view.redraw(); }; toggle(b, true); key(s, b); view.write(view.element("span", "", b), item.name);
    },
    draw, picture, csv, svg: a => saved(a).text, settled: () => seen().length > 0 || !series.length, twin: () => ({ ...w.options, log, x_is_instant: o.x_is_instant }),
  };
}
