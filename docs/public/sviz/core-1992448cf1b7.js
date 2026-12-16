// sviz, the core: follows the journal, opens the windows, keeps the instants, loads the module of a kind when that kind appears.
//
//   1. Column       a growing array of doubles
//   2. Clock, bar   the instants of one or several windows, and what moves them
//   3. Kit, Panel   a small window over a window, where everything that can be set is
//   4. Item, Frame  what the journal said of an item, of a window
//   5. Foot         what is common to the windows of a page: its instants, the navigation, which ones are seen, what is saved of them all
//   6. View         the page
//   7. follow       the journal, as it gets longer
//
// A module of windows exports `open( w )`, with
//   w.body, w.tools      the elements it fills: the window, the right of its title ( names of curves, scales of colours )
//   w.panel              `w.panel.section( name, kit => … )`: what is set for this window
//   w.nav                `w.nav.on()`: the wheel, the pinch and the fingers are for the window; else they are for the page, and `w.nav.pulse()` says it
//   w.options, w.settings, w.clock, w.view
// and gives back { item( i ), draw( instant ) }. `item` is called once per item, before its data or with what it already has; `draw` after
// anything that changed, at most once per frame. An item gives its data by `i.state( instant )`: { set, added }, or null when nothing is
// seen then. An instant is a list, one number per axis of the view. What it may give back too:
//   picture( { scale, light, film } )   a canvas, or the promise of one: images and films can then be saved
//   svg( { light } ), csv()             the same as texts
//   settled()                           false while something that is seen is on its way
//   twin()                              the options of another window that would show the same as this one now
//   close()                             the window goes away

const WORDS = {
  en: { running: "running", quiet: "no news for", gone: "the server does not answer", again: "This page was written again.", reload: "Load it", play: "play", large: "the whole page",
    panel: "click: the settings of this window", back: "back to its size ( Esc )", exports: "save", size: "size", light: "light background", along: "film along", busy: "a moment…", close: "close", page: "all the windows, and what is saved of the whole page", windows: "windows", whole: "save the whole page", hidden: "not shown",
    navOn: "the wheel, the pinch and the fingers move the scenes; a click gives them back to the page", navOff: "the wheel, the pinch and the fingers are for the page; a click gives them to the scenes" },
  fr: { running: "en cours", quiet: "sans nouvelles depuis", gone: "le serveur ne répond plus", again: "Cette page a été réécrite.", reload: "La recharger", play: "dérouler", large: "toute la page",
    panel: "clic : les réglages de cette fenêtre", back: "reprendre sa taille ( Échap )", exports: "enregistrer", size: "taille", light: "fond clair", along: "film selon", busy: "un instant…", close: "fermer", page: "toutes les fenêtres, et ce qu'on enregistre de la page entière", windows: "fenêtres", whole: "enregistrer la page entière", hidden: "non affichées",
    navOn: "la molette, le pincement et les doigts bougent les scènes ; un clic les rend à la page", navOff: "la molette, le pincement et les doigts sont pour la page ; un clic les donne aux scènes" },
};

const CSS = `
:where(:root){--sviz-bg:#000;--sviz-fg:#d6d6d6;--sviz-strong:#fff;--sviz-dim:#9c9c9c;--sviz-line:#262626;--sviz-panel:#0b0b0b;--sviz-accent:#7fb4ff;--sviz-bad:#ff8a7a;--sviz-edge:#3a3a3a;
  --sviz-1:#338ced;--sviz-2:#e76624;--sviz-3:#00a888;--sviz-4:#d28e05;--sviz-5:#e24d8b;--sviz-6:#0aac23;--sviz-7:#9887ef;--sviz-8:#eb6263}
:where(:root[data-sviz-theme=light]){--sviz-bg:#fff;--sviz-fg:#222;--sviz-strong:#000;--sviz-dim:#555;--sviz-line:#ddd;--sviz-panel:#f7f7f7;--sviz-accent:#2266cc;--sviz-bad:#b3261e;--sviz-edge:#bbb}
.sviz-page,.sviz-window{color-scheme:dark} :where(:root[data-sviz-theme=light]) :is(.sviz-page,.sviz-window){color-scheme:light}
.sviz-page{box-sizing:border-box;min-height:100%;display:flex;flex-direction:column;gap:8px;padding:8px}
.sviz-grid{flex:1;min-height:0;display:grid;gap:8px;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));grid-auto-rows:minmax(260px,1fr)}
@media (min-width:914px) and (max-width:1362px){.sviz-grid>:last-child:nth-child(2n+3){grid-column:1/-1}}
.sviz-window{box-sizing:border-box;min-width:0;display:flex;flex-direction:column;border:1px solid var(--sviz-line);border-radius:8px;background:var(--sviz-bg);color:var(--sviz-fg);
  font:13px/1.4 -apple-system,system-ui,sans-serif;position:relative}
.sviz-window.large{position:fixed!important;inset:8px!important;z-index:60!important;width:auto!important;height:auto!important}
.sviz-place{margin:1em 0}
.sviz-head{display:flex;flex-wrap:wrap;align-items:center;gap:3px 6px;padding:6px 8px 2px;min-height:24px;box-sizing:border-box;z-index:4}
.sviz-place .sviz-window:not(.over) .sviz-head{padding-right:40px} .sviz-window.large:not(.over) .sviz-head{padding-right:72px} .sviz-icons{position:absolute;right:7px;top:6px;z-index:5;display:flex;gap:5px}
.sviz-window.over .sviz-head{position:absolute;left:0;top:0;max-width:calc(100% - 40px);pointer-events:none} .sviz-window.over.large .sviz-head{max-width:calc(100% - 72px)} .sviz-window.over .sviz-head>*{pointer-events:auto}
.sviz-title{font-weight:600;color:var(--sviz-strong);padding:1px 7px;border-radius:5px;background:color-mix(in srgb,var(--sviz-bg) 70%,transparent);cursor:pointer;user-select:none;-webkit-user-select:none} .sviz-title:focus-visible{outline:1px solid var(--sviz-dim)}
.sviz-title::after{content:"▾";margin-left:5px;font-weight:400;color:var(--sviz-dim);opacity:0;transition:opacity .12s} .sviz-title:empty::after{content:"⠿";margin:0} .sviz-window:hover .sviz-title::after,.sviz-title:focus-visible::after,.sviz-window.open .sviz-title::after{opacity:1} @media (hover:none){.sviz-title::after{opacity:1}}
.sviz-window .sviz-icon{padding:2px 5px;line-height:0;opacity:0;transition:opacity .12s;background:color-mix(in srgb,var(--sviz-bg) 70%,transparent)} .sviz-icon svg{width:14px;height:14px}
.sviz-window:hover .sviz-icon,.sviz-icon:focus-visible,.sviz-window .sviz-icon.pulse,.sviz-window.open .sviz-icon,.sviz-window.large .sviz-icon{opacity:1} @media (hover:none){.sviz-window .sviz-icon{opacity:1}} .sviz-window:not(.large) .sviz-small{display:none}
.sviz-tools{display:contents} .sviz-news{color:var(--sviz-dim);font-size:12px} .sviz-news:empty{display:none}
.sviz-panel{position:absolute;right:8px;top:34px;z-index:30;display:flex;flex-direction:column;width:264px;max-width:calc(100% - 16px);overflow:auto;scrollbar-width:thin;scrollbar-color:var(--sviz-line) transparent;box-sizing:border-box;padding:0 12px 10px;
  background:color-mix(in srgb,var(--sviz-panel) 94%,transparent);border:1px solid var(--sviz-edge);border-radius:8px;box-shadow:0 6px 22px #0007;color:var(--sviz-fg);font:12px/1.4 -apple-system,system-ui,sans-serif}
.sviz-grip{position:sticky;top:0;z-index:1;display:flex;align-items:center;justify-content:space-between;margin:0 -12px;padding:5px 8px 5px 12px;cursor:grab;touch-action:none;background:var(--sviz-panel);color:var(--sviz-dim);user-select:none;-webkit-user-select:none} .sviz-panel .sviz-grip button{border:0;padding:0 4px} .sviz-panel .sviz-grip select{border:0;padding:0;background:none;color:var(--sviz-strong);font-weight:600;max-width:80%;field-sizing:content;cursor:pointer}
.sviz-panel details{display:block;margin:0;padding:0;border:0;background:none} .sviz-panel summary{cursor:pointer;color:var(--sviz-strong);font-weight:600;padding:5px 0 3px;margin:0} .sviz-fields{display:flex;flex-direction:column;gap:6px;padding:2px 0 6px}
.sviz-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:0;color:var(--sviz-fg);font-size:12px;font-weight:400} .sviz-row>span:first-child:empty{display:none}
.sviz-panel input[type=range]{width:120px;accent-color:var(--sviz-accent);margin:0} .sviz-panel input[type=checkbox]{accent-color:var(--sviz-accent);margin:0}
.sviz-panel input[type=number]{width:72px} .sviz-panel input[type=number],.sviz-panel select{font:12px -apple-system,system-ui,sans-serif;color:var(--sviz-fg);background:var(--sviz-bg);border:1px solid var(--sviz-line);border-radius:5px;padding:1px 4px;margin:0;max-width:12em}
.sviz-panel .sviz-buttons .sviz-tool{padding:3px 5px;line-height:0} .sviz-tool svg{width:15px;height:15px;display:block} .sviz-panel p{margin:2px 0 0;color:var(--sviz-dim)} .sviz-buttons{display:flex;flex-wrap:wrap;gap:5px}
.sviz-group{display:inline-flex} .sviz-panel .sviz-group button{border-radius:0;margin-left:-1px} .sviz-panel .sviz-group button:first-child{border-radius:5px 0 0 5px} .sviz-panel .sviz-group button:last-child{border-radius:0 5px 5px 0} .sviz-panel .sviz-group button[aria-pressed=true]{position:relative;z-index:1}
.sviz-news.live::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px;background:var(--sviz-accent)}
.sviz-body{flex:1;min-height:0;position:relative}
.sviz-bar{display:flex;align-items:center;gap:10px;padding:4px 10px;color:var(--sviz-fg);font:13px -apple-system,system-ui,sans-serif} .sviz-bar input{flex:1;min-width:0;accent-color:var(--sviz-accent)}
.sviz-foot{position:sticky;bottom:8px;z-index:45;display:flex;align-items:flex-end;gap:8px;background:var(--sviz-bg);color-scheme:inherit} .sviz-bars{flex:1;min-width:0} .sviz-common{display:flex;gap:5px;padding:4px 2px}
.sviz-foot .sviz-icon span:empty{display:none} .sviz-foot .sviz-icon{display:flex;align-items:center;gap:4px;padding:2px 5px;min-height:20px;background:color-mix(in srgb,var(--sviz-bg) 70%,transparent)} .sviz-foot:has([data-bars="0"]){height:0;margin-top:-8px} .sviz-foot:has([data-bars="0"]) .sviz-common{position:absolute;right:5px;bottom:3px}
.sviz-bar output{min-width:6em;font-variant-numeric:tabular-nums}
:is(.sviz-window,.sviz-foot,.sviz-again) button{font:12px -apple-system,system-ui,sans-serif;color:var(--sviz-dim);background:none;border:1px solid var(--sviz-line);border-radius:5px;padding:1px 8px;margin:0;cursor:pointer}
:is(.sviz-window,.sviz-foot,.sviz-again) button:hover{color:var(--sviz-fg);border-color:var(--sviz-dim)}
:is(.sviz-window,.sviz-foot) button[aria-pressed=true]{color:var(--sviz-strong);border-color:var(--sviz-accent)}
:is(.sviz-window,.sviz-foot) .sviz-nav.pulse{color:var(--sviz-strong);border-color:var(--sviz-accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--sviz-accent) 45%,transparent)}
.sviz-said{margin:0;padding:1em;white-space:pre-wrap;color:var(--sviz-bad);background:none}
.sviz-again{position:fixed;right:16px;bottom:16px;z-index:9;display:flex;gap:10px;align-items:center;padding:8px 12px;border:1px solid var(--sviz-accent);border-radius:8px;background:var(--sviz-panel);color:var(--sviz-fg);font:13px -apple-system,system-ui,sans-serif}
`;

export const element = (tag, name, parent, text) => {
  const e = document.createElement(tag);
  if (name) e.className = name;
  if (text !== undefined) e.textContent = text;
  if (parent) parent.append(e);
  return e;
};

// what is dragged by `e`: `move( dx, dy, what `start` gave, the event )`, then `end`; `click` when it did not move. The buttons in it stay buttons
export function drag(e, { start, move, end, click }) {
  e.style.touchAction = "none";
  e.addEventListener("pointerdown", d => {
    if (d.button || d.target !== e && d.target.closest("button,select,input,a")) return;
    const from = start ? start(d) : null; if (from === false) return; d.preventDefault(); d.stopPropagation(); let far = false;
    const go = m => { if (m.pointerId !== d.pointerId) return; far ||= Math.hypot(m.clientX - d.clientX, m.clientY - d.clientY) > 4; if (far && move) move(m.clientX - d.clientX, m.clientY - d.clientY, from, m); };
    const stop = m => { if (m.pointerId !== d.pointerId) return; for (const k of ["pointermove", "pointerup", "pointercancel"]) removeEventListener(k, k === "pointermove" ? go : stop); if (far) { hush(); if (end) end(m, from); } else if (click && m.type === "pointerup") click(m); };
    addEventListener("pointermove", go); addEventListener("pointerup", stop); addEventListener("pointercancel", stop);
  });
}

const hush = () => { const no = e => { e.stopPropagation(); e.preventDefault(); }; addEventListener("click", no, true); setTimeout(() => removeEventListener("click", no, true)); };      // the click that a browser makes of the end of a drag

const sleep = ms => new Promise(ok => setTimeout(ok, ms));
const short = v => String(+v.toPrecision(6));
const TYPES = { f8: Float64Array, f4: Float32Array, f2: Uint16Array, i4: Int32Array, u2: Uint16Array, u1: Uint8Array }, KEPT = 400e6;      // ( bytes of arrays kept in memory )

// the content of a file of `data/`, as the journal says it is written
async function decoded(c, bytes) {
  const T = TYPES[c.type];
  if (c.pack) {                              // deflated, the first byte of every number, then the second…
    const b = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer()), k = T.BYTES_PER_ELEMENT, n = b.length / k, o = new Uint8Array(b.length);
    for (let j = 0; j < k; j++) for (let i = 0; i < n; i++) o[i * k + j] = b[j * n + i];
    bytes = o.buffer;
  }
  const a = new T(bytes);
  if (!c.step) return { a, type: c.type, shape: c.shape };
  const v = new Float32Array(a.length), d = c.step.length;
  for (let i = 0; i < a.length; i++) v[i] = a[i] === 65535 ? NaN : c.lo[i % d] + c.step[i % d] * a[i];
  return { a: v, type: "f4", shape: c.shape };
}

const named = c => c.from === undefined ? c.file : `${c.file} ${c.from}`;
const bytesOf = (r, file) => { if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`); return r.arrayBuffer(); };

// ── 1. Column ────────────────────────────────────────────────────────────────

class Column {
  constructor() { this.a = new Float64Array(64); this.n = 0; }
  room(n) { if (this.n + n > this.a.length) { const b = new Float64Array(Math.max(2 * this.a.length, this.n + n)); b.set(this.a.subarray(0, this.n)); this.a = b; } }
  push(v) { this.room(1); this.a[this.n++] = v; }
  extend(values) { this.room(values.length); this.a.set(values, this.n); this.n += values.length; }
}

// ── 2. Clock, bar ────────────────────────────────────────────────────────────

const before = (a, b) => { for (let k = 0; k < a.length; k++) { const x = a[k] ?? -Infinity, y = b[k] ?? -Infinity; if (x !== y) return x - y; } return 0; };

class Clock {                                // `now`: one value per axis, null for an axis that has none yet
  constructor(axes) { Object.assign(this, { axes, all: [], said: new Set(), now: axes.map(() => null), following: true, playing: -1, phase: 0, smooth: false, changed: () => {} }); }

  add(at) {                                  // while the last one is shown, a new one is shown as it comes
    const key = at.join();
    if (this.said.has(key)) return;
    this.said.add(key); this.all.push(at); this.known = null;
    if (this.following) this.now = this.last();
    this.changed();
  }
  // the values one can go to on the axis k: those said with the same values on the axes before it
  choices(k, now = this.now) {
    const key = k + ":" + now.slice(0, k).join(), known = this.known ??= new Map();
    if (!known.has(key)) {
      const on = all => [...new Set(all.map(a => a[k]).filter(v => v !== null))].sort((a, b) => a - b), here = on(this.all.filter(a => a.slice(0, k).every((v, j) => v === null || v === now[j])));
      known.set(key, here.length ? here : on(this.all));
    }
    return known.get(key);
  }
  last() { const now = []; this.axes.forEach((_, k) => now.push(this.choices(k, now).at(-1) ?? null)); return now; }
  index(k) { return this.choices(k).indexOf(this.now[k]); }
  at(k, i) {                                 // the instant of this index on the axis k: on the next ones, the same value, or the nearest
    const now = this.now.slice(), c = this.choices(k);
    now[k] = c[Math.max(0, Math.min(c.length - 1, i))] ?? null;
    for (let j = k + 1; j < now.length; j++) now[j] = near(this.choices(j, now), now[j]);
    return now;
  }
  go(k, i) { this.phase = 0; this.now = this.at(k, i); this.following = !before(this.now, this.last()); this.changed(); }
  nearest(value, k = this.axes.length - 1) { const c = this.choices(k); if (c.length) this.go(k, c.indexOf(near(c, value))); }

  // what comes after `now` on the axis that is played, else on the last one; null at its end
  get next() { const k = this.playing < 0 ? this.axes.length - 1 : this.playing, i = this.index(k); return i + 1 < this.choices(k).length ? this.at(k, i + 1) : null; }
}
const near = (values, v) => values.reduce((b, x) => v !== null && b !== null && Math.abs(x - v) < Math.abs(b - v) ? x : b, values.at(v === null ? -1 : 0) ?? null);

function bar(clock, view, parent) {          // one row per axis
  const rows = clock.axes.map((name, k) => {
    const box = element("div", "sviz-bar", parent), play = element("button", "", box), slider = element("input", "", box), label = element("output", "", box);
    Object.assign(slider, { type: "range", min: 0, step: 1 }); slider.setAttribute("aria-label", name || "instant"); play.setAttribute("aria-label", view.words.play); if (view.pin.playable && !view.pin.playable[k]) play.style.display = "none";
    box.style.display = "none";
    slider.oninput = () => { clock.playing = -1; clock.go(k, +slider.value); };
    play.onclick = () => toggle(k);
    return { box, play, slider, label, name };
  });
  const show = () => {
    rows.forEach((r, k) => {
      const c = clock.choices(k), v = clock.now[k];
      if (c.length > 1) r.box.style.display = "";
      r.slider.max = c.length - 1; r.slider.value = clock.index(k); r.play.textContent = clock.playing === k ? "❚❚" : "▶"; r.label.textContent = `${r.name} ${v === null ? "" : short(v)}`.trim();
    });
    parent.dataset.bars = rows.filter(r => r.box.style.display !== "none").length; view.redraw();
  };
  const toggle = k => {
    if (view.pin.playable && !view.pin.playable[k]) return;
    const n = clock.choices(k).length;
    if (clock.playing >= 0 || n < 2) { clock.playing = -1; clock.phase = 0; return show(); }
    if (clock.index(k) === n - 1) clock.go(k, 0);
    clock.playing = k; show();
    const rate = view.pin.fps || Math.max(3, Math.min(25, n / 6));     // all the instants in six seconds, never slower than three per second
    let then = performance.now(), phase = 0;
    requestAnimationFrame(function turn(now) {
      if (clock.playing !== k) return;
      if (!view.missing) phase += Math.min(1, (now - then) / 1000 * rate); then = now;      // an instant that is on its way is waited for
      if (phase >= 1) {
        const i = clock.index(k) + 1; phase = 0;
        if (i >= clock.choices(k).length - 1) clock.playing = -1;
        clock.go(k, i);
      } else if (clock.smooth) { clock.phase = phase; view.redraw(); }
      requestAnimationFrame(turn);
    });
  };
  clock.changed = show; clock.toggle = (k = clock.axes.length - 1) => toggle(k);
}

// ── 3. Kit, Panel ────────────────────────────────────────────────────────────

class Kit {                                  // the rows of a panel; what is chosen rebuilds it, what slides does not
  constructor(parent, again) { this.box = element("div", "sviz-fields", parent); this.again = again; }
  row(name) { const r = element("label", "sviz-row", this.box); element("span", "", r, name); return r; }
  check(name, on, change) { const i = element("input", "", this.row(name)); i.type = "checkbox"; i.checked = on; i.onchange = () => { change(i.checked); this.again(); }; return i; }
  range(name, lo, hi, value, change) { const i = element("input", "", this.row(name)); Object.assign(i, { type: "range", min: lo, max: hi, step: "any" }); i.value = value; i.oninput = () => change(+i.value); return i; }
  number(parent, value, change) { const i = element("input", "", parent); Object.assign(i, { type: "number", step: "any", value: +value.toPrecision(4) }); i.onchange = () => { if (i.value !== "") change(+i.value); }; return i; }
  select(name, choices, value, change, parent = this.row(name)) { const e = element("select", "", parent); for (const [v, text] of choices) element("option", "", e, text).value = v; e.value = value; e.setAttribute("aria-label", name); e.onchange = () => { change(e.value); this.again(); }; return e; }
  choice(choices, value, change) { const g = element("div", "sviz-group", this.box); for (const [v, text] of choices) { const b = this.button(text, () => { change(v); this.again(); }, g); b.setAttribute("aria-pressed", v === value); b.dataset.value = v; } return g; }
  button(text, click, parent = this.box, pressed) { const b = element("button", "", parent, text); b.type = "button"; b.onclick = click; if (pressed !== undefined) b.setAttribute("aria-pressed", pressed); return b; }
  icon(name, title, click, parent = this.box, pressed) { const b = this.button("", click, parent, pressed); b.className = "sviz-tool"; b.dataset.tool = name; b.innerHTML = ICONS[name]; b.title = title; b.setAttribute("aria-label", title); return b; }
  buttons() { return element("div", "sviz-buttons", this.box); }
  text(t) { return element("p", "", this.box, t); }
}

class Panel {                                // over a window, moved by its top
  constructor(frame, title, up = false) { Object.assign(this, { frame, title, up, box: null, sections: [], closed: new Set() }); }
  section(name, fill, open = true, first = false) { this.sections[first ? "unshift" : "push"]({ name, fill }); if (!open) this.closed.add(name); this.fill(); this.within(); }
  get open() { return !!this.box; }
  toggle(on = !this.box, x, y) {
    const main = this === this.frame.panel;
    if (!on) { if (this.box) this.box.remove(); this.box = null; if (main) this.frame.box.classList.remove("open"); return; }
    if (this.box) return;
    this.box = element("div", "sviz-panel", this.frame.box); this.box.addEventListener("keydown", e => { if (e.key === "Escape") { e.stopPropagation(); this.toggle(false); } });
    const grip = element("div", "sviz-grip", this.box), { view } = this.frame; this.head = element("span", "", grip); this.content = element("div", "", this.box);
    const close = element("button", "", grip, "✕"); close.type = "button"; close.title = view.words.close; close.setAttribute("aria-label", close.title); close.onclick = () => this.toggle(false);
    drag(grip, { start: () => [this.box.offsetLeft, this.box.offsetTop], move: (dx, dy, [a, b]) => Object.assign(this.box.style, { left: a + dx + "px", top: b + dy + "px", right: "auto", bottom: "auto" }) });
    if (main) this.frame.box.classList.add("open");
    this.fill(); this.place(x, y);
  }
  place(x = Infinity, y = 34) {                     // it may go past a low window, not past the page one sees
    const r = this.frame.box.getBoundingClientRect(); if (this.up) { const t = this.frame.icons.getBoundingClientRect().top; return Object.assign(this.box.style, { top: "auto", right: 0, bottom: r.bottom - t + 6 + "px", maxHeight: t - 14 + "px" }); }
    const high = Math.max(r.height - y - 8, 340), top = Math.min(y, Math.max(8 - r.top, innerHeight - 8 - r.top - Math.min(high, this.box.scrollHeight + 2)));
    Object.assign(this.box.style, { maxHeight: Math.min(high, innerHeight - 16) + "px", top: top + "px", left: Math.max(4, Math.min(x, r.width - this.box.offsetWidth - 8)) + "px", right: "auto" });
  }
  within() {                                 // a section that comes once it is open makes it longer: up, if the page no longer holds it
    if (!this.box || this.up) return; const past = this.box.getBoundingClientRect().bottom - (innerHeight - 8); if (past > 0) this.box.style.top = this.box.offsetTop - past + "px";
  }
  fill() {
    if (!this.box) return; const top = this.box.scrollTop, { view } = this.frame, main = this === this.frame.panel; this.content.textContent = "";
    const shows = main && view.desk && view.desk.contents(this.frame); if (shows) { if (shows.outerHTML !== this.head.outerHTML) { this.head.replaceWith(shows); this.head = shows; } } else view.write(this.head, this.title);
    for (const s of this.sections) {
      let parent = this.content;
      if (s.name) { parent = element("details", "", this.content); element("summary", "", parent, s.name); parent.open = !this.closed.has(s.name); parent.ontoggle = () => { parent.open ? this.closed.delete(s.name) : this.closed.add(s.name); }; }
      const kit = new Kit(parent, () => this.fill()); s.fill(kit); if (!kit.box.childElementCount) (s.name ? parent : kit.box).remove();
    }
    this.box.scrollTop = top;
  }
}

// the section of a panel that saves what is seen of `of`: a window, or the foot for the whole page
function saves(panel, of, title, open = false) {
  const { view, module: m } = of, { words } = view;
  const o = { scale: 2, light: !!m.svg, axis: of.clock.axes.length - 1 }; let said = null;
  panel.section(title, kit => {
    const row = kit.buttons(), films = of.clock.axes.map((name, k) => [k, name || "instant"]).filter(([k]) => of.clock.choices(k).length > 1);
    const save = kind => async () => {
      if (of.saving) return; of.saving = true; const say = t => { if (said) said.textContent = t; }; say(words.busy);
      try { await (await view.load("export")).save(of, kind, { ...o, say }); say(""); } catch (e) { console.error(e); say(e.message); } finally { of.saving = false; }
    };
    if (m.picture) kit.button("PNG", save("png"), row); if (m.svg) kit.button("SVG", save("svg"), row); if (m.csv) kit.button("CSV", save("csv"), row);
    if (m.picture && films.length) { kit.button("GIF", save("gif"), row); kit.button("WebM", save("webm"), row); if (!films.some(([k]) => k === o.axis)) o.axis = films.at(-1)[0]; }
    if (m.picture) kit.select(words.size, [1, 2, 4].map(k => [k, "× " + k]), o.scale, v => { o.scale = +v; });
    if (m.svg) kit.check(words.light, o.light, v => { o.light = v; });
    if (m.picture && films.length > 1) kit.select(words.along, films, o.axis, v => { o.axis = +v; });
    const was = said && said.textContent; said = kit.text(was || "");
  }, open);
}

// ── 4. Item, Frame ───────────────────────────────────────────────────────────

const ICONS = Object.fromEntries(Object.entries({
  all: "M3 4h14v12H3zM3 8.6h14M9.5 8.6V16",
  nav: "M10 2v16M2 10h16M7.5 4.5 10 2l2.5 2.5M7.5 15.5 10 18l2.5-2.5M4.5 7.5 2 10l2.5 2.5M15.5 7.5 18 10l-2.5 2.5",
  small: "M17 3l-6 6M11 4v5h5M3 17l6-6M9 16v-5H4",
  large: "M12 3h5v5M17 3l-6 6M8 17H3v-5M3 17l6-6",
  float: "M3 5h10v8H3zM16 8v8H7",
  tile: "M3 4h14v12H3zM10 4v12",
  twin: "M3 4h14v12H3zM10 4v12M13.5 8v4M11.8 10h3.4",
  away: "M4 16h12M10 4v8M6.5 8.8 10 12.2l3.5-3.4",
  gone: "M5 5l10 10M15 5 5 15",
  first: "M4 4v4h4M4.6 8A6.2 6.2 0 1 1 4 11.5",
}).map(([k, d]) => [k, `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="${d}"/></svg>`]));

class Item {                                 // a state is seen from its instant on, until the next: the last one that is not after `now`, on any axis
  constructor(line) { const { id, item, of, name, ...options } = line; Object.assign(this, { id, kind: item, name, options, states: [], frames: [] }); }
  take(line) {
    if ("set" in line) {
      const s = { at: "at" in line ? [line.at].flat() : [], set: line.set, added: [] }; let k = this.states.length;
      while (k && earlier(this.states[k - 1], s) > 0) k--;
      this.states.splice(k && !earlier(this.states[k - 1], s) ? k - 1 : k, k && !earlier(this.states[k - 1], s) ? 1 : 0, s);
      this.last = s;
    } else {
      if (!this.last) this.states.push(this.last = { at: [], set: null, added: [] });
      this.last.added.push(line.add);
    }
  }
  state(now) {
    for (let i = this.states.length - 1; i >= 0; i--) if (this.states[i].at.every((v, k) => v === null || (now[k] !== null && v <= now[k]))) return this.states[i];
    return null;
  }
}
const earlier = (a, b) => a.at.length && b.at.length ? before(a.at, b.at) : a.at.length - b.at.length;       // ( the one of always is the first )

class Frame {                                // a window: its title, its tools, what its module draws
  constructor(view, line) {
    const { id, window: kind, title, ...options } = line;
    Object.assign(this, { id, view, kind, options, items: [], module: null });
    const place = view.pin.embedded ? document.querySelector(`.sviz-place[data-window="${id}"]`) : view.grid;
    if (!place) { console.warn(`sviz: no place in the page for the window ${id} ( ${title} )`); return; }
    this.box = element("section", "sviz-window", place);
    const { words } = view, head = element("div", "sviz-head", this.box), icons = element("div", "sviz-icons", this.box), icon = (name, svg, title, click) => { const b = element("button", "sviz-icon " + name, icons); b.type = "button"; b.innerHTML = svg; b.title = title; b.setAttribute("aria-label", title); b.onclick = click; return b; };
    this.head = head; this.title = view.write(element("span", "sviz-title", head), title); this.name = title || ""; this.title.tabIndex = 0; this.title.title = words.panel; this.title.setAttribute("role", "button");
    this.title.onclick = () => { this.panel.toggle(undefined, 8, this.title.offsetTop + this.title.offsetHeight + 6); if (this.panel.open) view.load("export").catch(() => { }); };
    this.title.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this.title.onclick(); } };
    icon("sviz-small", ICONS.small, words.back, () => this.enlarge(false));
    this.nav = view.navigation(view.foot ? view.foot.nav : icon("sviz-nav", ICONS.nav, "", () => view.navigate(!view.navigates)), this);
    this.news = element("span", "sviz-news", head); this.tools = element("div", "sviz-tools", head); this.body = element("div", "sviz-body", this.box);
    this.panel = new Panel(this, title || "");
    this.settings = { ...view.pin.profile[view.pin.kinds[kind]] };
    if (view.clock) this.clock = view.clock; else bar(this.clock = new Clock(view.pin.axes), view, this.box);
    view.load(view.pin.kinds[kind]).then(m => { this.module = m.open(this); this.common(); this.items.forEach(i => this.module.item(i)); view.redraw(); })
      .catch(e => { console.error(e); this.body.textContent = ""; element("pre", "sviz-said", this.body, e.message); });
  }
  show(i) { this.items.push(i); i.frames.push(this); if (this.clock) for (const s of i.states) if (s.at.length) this.clock.add(s.at); if (this.module) this.module.item(i); }
  // ── what every window has: its size and its place, and what can be saved of it
  common() {
    const { view, panel } = this, { words } = view, m = this.module;
    panel.section("", kit => { const row = kit.buttons(); kit.icon("large", words.large, () => { this.enlarge(); panel.fill(); }, row, this.box.classList.contains("large")); if (view.desk) view.desk.tools(this, kit, row); }, true, true);
    if (m.picture || m.svg || m.csv) saves(panel, this, words.exports);
  }
  enlarge(on = !this.box.classList.contains("large")) { this.box.classList.toggle("large", on); this.view.redraw(); }
  draw() { if (this.module) try { this.module.draw(this.clock.now); } catch (e) { console.error(e); } }
}

// ── 5. Foot ──────────────────────────────────────────────────────────────────

class Foot {                                 // it holds what a window holds ( view, clock, name, module, panel ), for all of them together
  constructor(view, page) {
    const { words } = view, box = element("div", "sviz-foot", page), shown = f => f.box && f.box.style.display !== "none"; this.bars = element("div", "sviz-bars", box); this.bars.dataset.bars = 0;
    const icons = element("div", "sviz-common", box), icon = (name, title, click) => { const b = element("button", "sviz-icon sviz-" + name, icons); b.type = "button"; b.innerHTML = ICONS[name]; b.title = title; b.setAttribute("aria-label", title); b.onclick = click; return b; };
    Object.assign(this, { view, box, icons, name: document.title, clock: view.clock, panel: new Panel(this, words.windows, true) });
    this.all = icon("all", words.page, () => this.panel.toggle()); this.number = element("span", "", this.all); this.nav = icon("nav", "", () => view.navigate(!view.navigates));
    this.module = { picture: async o => (await view.load("export")).page(view, o), settled: () => [...view.frames.values()].every(f => !shown(f) || !f.module || !f.module.settled || f.module.settled()) };
    this.panel.section("", kit => { if (view.desk) view.desk.list(kit); }); saves(this.panel, this, words.whole, true);
  }
  count(n) { this.number.textContent = n || ""; this.all.title = this.view.words.page + (n ? ` ( ${n} ${this.view.words.hidden} )` : ""); }
}

// ── 6. View ──────────────────────────────────────────────────────────────────

class View {
  constructor(pin, load) {
    Object.assign(this, { pin, load, words: WORDS[pin.lang] || WORDS.en, lang: WORDS[pin.lang] ? pin.lang : "en", frames: new Map(), items: new Map(), files: new Map(), lists: new WeakMap(), whole: new Map(), asked: [], bytes: 0, turn: 0, missing: 0, waiting: false });
    new MutationObserver(() => this.redraw()).observe(document.documentElement, { attributes: true, attributeFilter: ["data-sviz-theme"] });
    this.navigates = !pin.embedded && window.self === window.top; this.switches = []; document.documentElement.dataset.svizNav = this.navigates;
    element("style", "", document.head, CSS);
    addEventListener("keydown", e => { if (e.key === "Escape") for (const f of this.frames.values()) if (f.box && f.box.classList.contains("large")) f.enlarge(false); });
    if (pin.embedded) return;                // each window has its own instants there, the whole page has the same here
    const page = element("div", "sviz-page", document.body);
    this.grid = element("div", "sviz-grid", page); this.clock = new Clock(pin.axes); this.foot = new Foot(this, page); bar(this.clock, this, this.foot.bars);
  }

  get theme() { return document.documentElement.dataset.svizTheme || "dark"; }
  column() { return new Column(); }
  drag(...args) { return drag(...args); }
  panel(frame, title) { return new Panel(frame, title); }
  element(...args) { return element(...args); }

  // Who has the wheel, the pinch and the fingers: the page, which scrolls, or the windows. One switch for the page, at its foot; in each window when
  // they are in a text; off at the start, unless the view is alone in its page. A window that fills the page has them anyway
  navigation(b, frame) {
    let rest = 0; if (!this.switches.includes(b)) { this.switches.push(b); this.navigate(this.navigates); }
    return { on: () => this.navigates || frame.box.classList.contains("large"), pulse: () => { b.classList.add("pulse"); clearTimeout(rest); rest = setTimeout(() => b.classList.remove("pulse"), 700); } };
  }
  navigate(on) {
    this.navigates = on; document.documentElement.dataset.svizNav = on;
    for (const b of this.switches) { b.setAttribute("aria-pressed", on); b.title = on ? this.words.navOn : this.words.navOff; b.setAttribute("aria-label", b.title); }
  }

  // another window on the same items, made by the one who looks
  twin(frame, id, options = frame.module && frame.module.twin ? frame.module.twin() : frame.options) {
    const f = new Frame(this, { ...options, id, window: frame.kind, title: frame.name, items: undefined }); f.twin = { id, of: frame.twin ? frame.twin.of : frame.id, options }; this.frames.set(id, f);
    for (const i of frame.items) f.show(i);
    return f;
  }
  remove(f) { if (f.module && f.module.close) f.module.close(); f.box.remove(); this.frames.delete(f.id); for (const i of f.items) i.frames = i.frames.filter(o => o !== f); }

  // a text of the program, with its formulas
  write(e, text) {
    e.textContent = text || "";
    if (/\\\(|\$\$/.test(text || "")) this.load("math").then(m => m.render(e)).catch(x => console.error(x));
    return e;
  }

  // the array that the journal says, itself or the file it is in: { a, type, shape }, or null until it is there, and then everything is
  // drawn again. Those not asked for since the longest time are forgotten first. `early`: it is for later, nobody waits for it
  array(c, early = false) {
    if (Array.isArray(c)) {
      if (!this.lists.has(c)) {
        const shape = []; for (let v = c; Array.isArray(v); v = v[0]) shape.push(v.length);
        this.lists.set(c, { a: Float64Array.from(c.flat(Infinity), v => v === null ? NaN : v), type: "f8", shape });
      }
      return this.lists.get(c);
    }
    const key = named(c); let f = this.files.get(key);
    if (!f) {
      this.files.set(key, f = { data: null, bytes: 0 });
      this.content(c).then(b => decoded(c, b))
        .then(data => { f.data = data; this.bytes += f.bytes = data.a.byteLength; this.redraw(); })
        .catch(e => { console.error(e); setTimeout(() => { this.files.delete(key); this.redraw(); }, 2000); });
    } else { this.files.delete(key); this.files.set(key, f); }
    f.turn = this.turn;
    if (!f.data && !early) this.missing++;
    return f.data;
  }
  numbers(c) { const d = this.array(c); return d && d.a; }                // one column: its numbers alone
  forget(c) { const f = c.file && this.files.get(named(c)); if (f) { this.bytes -= f.bytes; this.files.delete(named(c)); } }

  // the bytes of an array: a file, or a part of one. The parts asked for together that follow each other make one request; a server that does not give parts gives
  // the whole file, which is then kept
  async content(c) {
    if (c.from === undefined) return bytesOf(await fetch(c.file), c.file);
    return new Promise((ok, no) => {
      this.asked.push({ c, ok, no }); if (this.asked.length > 1) return;
      queueMicrotask(() => {
        const all = this.asked.sort((a, b) => a.c.file < b.c.file ? -1 : a.c.file > b.c.file ? 1 : a.c.from - b.c.from), groups = []; this.asked = [];
        for (const a of all) { const g = groups.at(-1); if (g && g.file === a.c.file && a.c.from <= g.to + 4096) { g.to = Math.max(g.to, a.c.from + a.c.bytes); g.parts.push(a); } else groups.push({ file: a.c.file, from: a.c.from, to: a.c.from + a.c.bytes, parts: [a] }); }
        for (const g of groups) this.part(g).then(([b, at]) => { for (const { c, ok } of g.parts) ok(b.slice(c.from - at, c.from - at + c.bytes)); }, e => { for (const { no } of g.parts) no(e); });
      });
    });
  }
  async part({ file, from, to }) {           // [ bytes, where they begin in the file ]
    if (this.whole.has(file)) return [await this.whole.get(file), 0];
    const r = await fetch(file, { headers: { Range: `bytes=${from}-${to - 1}` } }); if (r.status === 206) return [await bytesOf(r, file), from];
    if (!this.whole.has(file)) this.whole.set(file, bytesOf(r, file)); else r.body?.cancel();
    const b = await this.whole.get(file); if (b.byteLength < to) this.whole.delete(file); return [b, 0];      // ( it got longer since )
  }

  redraw() {
    if (this.waiting) return;
    this.waiting = true;
    requestAnimationFrame(() => {
      this.waiting = false; this.missing = 0; this.turn++;
      for (const f of this.frames.values()) f.draw();
      for (const [key, f] of this.files) { if (this.bytes < KEPT) break; if (f.data && f.turn < this.turn - 2) { this.bytes -= f.bytes; this.files.delete(key); } }
    });
  }

  take(line) {
    if (line.window) { const f = new Frame(this, line); this.frames.set(line.id, f); for (const i of line.items || []) f.show(this.items.get(i)); if (this.desk && f.box) this.desk.come(f); }
    else if (line.item) { const i = new Item(line); this.items.set(line.id, i); this.frames.get(line.of).show(i); }
    else if (line.show) { const i = this.items.get(line.show), f = this.frames.get(line.in); if (!f.items.includes(i)) f.show(i); for (const t of this.frames.values()) if (t.twin && t.twin.of === line.in && !t.items.includes(i)) t.show(i); }
    else if (line.to) { const i = this.items.get(line.to); i.take(line); if ("at" in line) for (const clock of new Set(i.frames.map(f => f.clock))) clock?.add([line.at].flat()); }
  }

  say(text, live) { for (const f of this.frames.values()) if (f.news && f.news.textContent !== text) { f.news.textContent = text; f.news.classList.toggle("live", !!live); } }
}

// ── 7. follow ────────────────────────────────────────────────────────────────

const duration = s => s < 100 ? `${Math.round(s)} s` : s < 6000 ? `${Math.round(s / 60)} min` : s < 172800 ? `${Math.round(s / 3600)} h` : `${Math.round(s / 86400)} d`;

// the page and its journal were written again: the new page is loaded once it is there; a page with answers being written is asked first
// ( "reload" renews the copy the browser keeps: a server that dates files to the second would say an index.html just written again is
// the same as before )
async function again(view) {
  for (let pause = 1000; ; await sleep(pause = Math.min(10000, pause * 1.3))) {
    try {
      const first = (await (await fetch("view.jsonl", { cache: "no-store" })).text()).split("\n")[0], id = JSON.parse(first).id;
      if (id === view.pin.id || !(await (await fetch(location.href, { cache: "reload" })).text()).includes(id)) continue;
    } catch { continue; }
    if (!view.pin.embedded) return location.reload();
    const box = element("div", "sviz-again", document.body, view.words.again);
    element("button", "", box, view.words.reload).onclick = () => location.reload();
    return;
  }
}

async function follow(view) {
  const OVERLAP = 64;                        // bytes asked again each time: the same as before, or it is another journal
  let tail = new Uint8Array(0), at = 0, rest = new Uint8Array(0), pause = 300, checked = false;
  for (; ;) {
    let grown = false, age = null;
    try {
      const r = await fetch("view.jsonl", { headers: { Range: `bytes=${at - tail.length}-` }, cache: "no-store" });
      if (r.status === 404 || r.status === 416) { if (at) return again(view); throw new Error("no journal yet"); }
      if (!r.ok) throw new Error(`view.jsonl: HTTP ${r.status}`);
      let b = new Uint8Array(await r.arrayBuffer());
      if (r.status !== 206) b = b.subarray(at - tail.length);      // a server without ranges gives it all each time
      if (b.length < tail.length || tail.some((v, i) => v !== b[i])) return again(view);
      const modified = Date.parse(r.headers.get("Last-Modified")), now = Date.parse(r.headers.get("Date"));
      if (modified && now) age = (now - modified) / 1000;
      b = b.subarray(tail.length);
      if (b.length) {
        grown = true; at += b.length;
        const seen = new Uint8Array(tail.length + b.length); seen.set(tail); seen.set(b, tail.length); tail = seen.slice(-OVERLAP);
        const all = new Uint8Array(rest.length + b.length); all.set(rest); all.set(b, rest.length);
        const cut = all.lastIndexOf(10) + 1; rest = all.slice(cut);             // a line still being written waits for its end
        for (const text of new TextDecoder().decode(all.subarray(0, cut)).split("\n")) {
          if (!text) continue;
          const line = JSON.parse(text);
          if (!checked) { checked = true; if (line.id !== view.pin.id) return again(view); }
          else if (line.end) { view.say("", false); view.redraw(); document.documentElement.dataset.sviz = "ended"; return; }
          else view.take(line);
        }
        view.redraw();
      }
      const quiet = age !== null && age > 60;
      view.say(quiet ? `${view.words.quiet} ${duration(age)}` : view.words.running, !quiet);
    } catch (e) {
      if (e instanceof SyntaxError) throw e;
      view.say(view.words.gone, false);
    }
    pause = grown ? 300 : Math.min(5000, pause * 1.3);
    await sleep(document.hidden ? 5000 : pause);
  }
}

export async function start(pin, load) {
  const view = window.svizView = new View(pin, load);
  for (const name of Object.keys(pin.profile)) load(name).then(m => m.start && m.start(view, pin.profile[name])).catch(e => console.error(e));
  if (pin.id) await follow(view);
}
