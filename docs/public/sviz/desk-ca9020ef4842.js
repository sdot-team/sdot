// sviz, the desk: the windows of a view that has its own page, as tiles one moves by their title, or floating over the others.
//
//   a title dragged onto the edge of a tile: beside it; onto its middle: they change places; the gap between two tiles: their sizes. Nearer to an edge that is also
//   the one of a group of tiles, beside the group; at the very edge of the page, all along the page.
//   While it is in the hand, the others are where they will be without it, and do not move under the pointer
//   in the panel of a window, which a click on the title opens: what it shows, at its top; make it float, put it away ( the corner of the page brings it back ), another one on the same things
//
// What one does is kept by the browser, for this page. Until then the windows are where the program said ( `layout`, rows of titles ), and in
// rows as they come for the others.
//
// A tile is { w } or { across, parts, sizes }, w the key of a window: its number and its title.


// ── 1. tree: how the room of the page is shared, without a page: only numbers and names

const GAP = 8, LEAST = 90, LOW = 140, BAND = 18;      // between two tiles, the least size one gives a tile, the height below which the page scrolls instead, how near to an edge each group is

const leaves = n => !n ? [] : n.w !== undefined ? [n.w] : n.parts.flatMap(leaves);
const pruned = (n, keep) => {              // without the windows that are not there, and without rows of one tile
  if (!n || n.w !== undefined) return n && keep(n.w) ? { ...n } : null;
  const parts = [], sizes = []; n.parts.forEach((p, i) => { const q = pruned(p, keep); if (q) { parts.push(q); sizes.push(n.sizes[i]); } });
  return parts.length > 1 ? { across: n.across, parts, sizes } : parts[0] || null;
};
// `w` beside the tile or the group made of the windows `at`: half of a tile, a third of a group, or an equal part where the tiles already go that way
const beside = (t, w, at, side) => {
  const across = side === "left" || side === "right", first = side === "left" || side === "top", is = n => { const l = leaves(n); return l.length === at.length && l.every(k => at.includes(k)); };
  const go = n => {
    if (is(n)) {
      if (n.parts && n.across === across) { n.sizes[first ? "unshift" : "push"](n.sizes.reduce((a, b) => a + b) / n.sizes.length); n.parts[first ? "unshift" : "push"]({ w }); return n; }
      const left = n.parts ? 2 : 1; return { across, parts: first ? [{ w }, n] : [n, { w }], sizes: first ? [1, left] : [left, 1] };
    }
    if (!n.parts) return n;
    const i = n.across === across ? n.parts.findIndex(is) : -1; if (i < 0) { n.parts = n.parts.map(go); return n; }
    const size = n.sizes[i] / (n.parts[i].parts ? 3 : 2); n.sizes[i] -= size; n.sizes.splice(first ? i : i + 1, 0, size); n.parts.splice(first ? i : i + 1, 0, { w });
    return n;
  };
  return t ? go(t) : { w };
};
const swap = (tree, a, b) => { const go = n => { if (n.w !== undefined) n.w = n.w === a ? b : n.w === b ? a : n.w; else n.parts.forEach(go); }; if (tree) go(tree); };
const rows = list => list.length < 2 ? list[0] || null : { across: false, parts: list, sizes: list.map(() => 1) }, row = ws => ws.length < 2 ? { w: ws[0] } : { across: true, parts: ws.map(w => ({ w })), sizes: ws.map(() => 1) };

const need = n => !n ? 0 : n.w !== undefined ? LOW : n.across ? Math.max(...n.parts.map(need)) : n.parts.reduce((h, p) => h + need(p), GAP * (n.parts.length - 1));
// the place of every tile and group: [ { n, x, y, w, h, groups: those it is in, the largest first } ], and what is between them: `gap( group, i, unit, x, y, w, h )`
function places(tree, W, H, gap = () => { }) {
  const all = [], lay = (n, x, y, w, h, groups) => {
    const me = { n, x, y, w, h, groups }; all.push(me); if (n.w !== undefined) return;
    const sum = n.sizes.reduce((a, b) => a + b), room = (n.across ? w : h) - GAP * (n.parts.length - 1); let at = n.across ? x : y;
    n.parts.forEach((p, i) => {
      const size = room * n.sizes[i] / sum, inside = [...groups, me]; n.across ? lay(p, at, y, size, h, inside) : lay(p, x, at, w, size, inside); at += size;
      if (i + 1 < n.parts.length) n.across ? gap(n, i, sum / room, at, y, GAP, h) : gap(n, i, sum / room, x, at, w, GAP);
      at += GAP;
    });
  };
  if (tree) lay(tree, 0, 0, W, H, []);
  return all;
}

// ── 2. desk: the windows at these places, and what moves them

const WORDS = {
  en: { float: "float", tile: "among the tiles", away: "put away", gone: "remove", twin: "duplicate", first: "layout of the start", move: "click: the settings · drag: move", content: "shows" },
  fr: { float: "détacher", tile: "remettre dans les tuiles", away: "ranger", gone: "supprimer", twin: "dupliquer", first: "disposition d'origine", move: "clic : les réglages · glisser : déplacer", content: "affiche" },
};
const CSS = `
.sviz-grid.sviz-desk{display:block;position:relative;flex:1 0 auto} .sviz-desk>.sviz-window{position:absolute}
.sviz-desk>.sviz-window.floating{box-shadow:0 6px 26px #0007;border-color:var(--sviz-edge)} .sviz-desk>.sviz-window.open{z-index:40!important}
.sviz-grow{position:absolute;right:0;bottom:0;width:16px;height:16px;cursor:nwse-resize;z-index:5;display:none} .sviz-window.floating:not(.large) .sviz-grow{display:block}
.sviz-gap{position:absolute;z-index:2;border-radius:3px} .sviz-gap:hover{background:var(--sviz-accent);opacity:.5}
.sviz-target{position:absolute;z-index:50;pointer-events:none;background:color-mix(in srgb,var(--sviz-accent) 22%,transparent);border:2px solid var(--sviz-accent);border-radius:8px;box-sizing:border-box;display:none}
.sviz-desk>.sviz-window.held{z-index:55!important;opacity:.8;pointer-events:none;box-shadow:0 6px 26px #0007;border-color:var(--sviz-accent)}
.sviz-desk.moving>.sviz-window,.sviz-desk.moving>.sviz-window *{pointer-events:none!important}
`;
export function start(view, { layout } = {}) {
  if (!view.grid) return;                    // in a page written by someone else, a window stays where its text is
  const { element, grid: desk } = view, words = WORDS[view.lang], place = "sviz.desk " + location.pathname;
  element("style", "", document.head, CSS); desk.classList.add("sviz-desk");
  const target = element("div", "sviz-target", desk);
  const known = new Map(), keys = new Map(); let chosen = null, tree = null, floats = {}, away = [], twins = [], rects = new Map(), tiles = [], gaps = [], top = 10, held = null;      // `held`: the window that is being moved, { k, rest: the tree without it, x, y }
  try { chosen = JSON.parse(localStorage.getItem(place)); } catch { }

  const take = w => { tree = pruned(tree, k => k !== w); delete floats[w]; away = away.filter(k => k !== w); };
  const last = w => { tree = beside(tree, w, leaves(tree).slice(-1), "right"); };

  // where the windows are, from what was chosen, else from what the program said; the others in rows below
  function arrange() {
    const named = new Set(), byTitle = t => { for (const [k, f] of known) if (f.name === t && !named.has(k) && !f.twin) { named.add(k); return k; } return null; };
    const base = chosen || { tree: rows((layout || []).map(r => r.map(byTitle).filter(k => k)).filter(r => r.length).map(row)), floats: {}, away: [...known].filter(([, f]) => f.options.away && !f.twin).map(([k]) => k) };
    floats = Object.fromEntries(Object.entries(base.floats).filter(([k]) => known.has(k)).map(([k, f]) => [k, { ...f, z: ++top }])); away = base.away.filter(k => known.has(k)); tree = pruned(structuredClone(base.tree), k => known.has(k) && !floats[k] && !away.includes(k));
    const there = new Set([...leaves(tree), ...Object.keys(floats), ...away]), fresh = [...known.keys()].filter(k => !there.has(k)), n = desk.clientWidth < 700 ? 1 : fresh.length <= 4 ? 2 : 3, more = [];
    for (let i = 0; i < fresh.length; i += n) more.push(row(fresh.slice(i, i + n)));
    if (more.length) { const below = rows(more); tree = !tree ? below : { across: false, parts: [tree, below], sizes: [tree.across === false ? tree.parts.length : 1, more.length] }; }
    draw(); listed();
  }
  function keep() { chosen = { tree, floats, away, twins }; try { localStorage.setItem(place, JSON.stringify(chosen)); } catch { } draw(); listed(); }
  const listed = () => { if (view.foot) view.foot.panel.fill(); };      // the list of the windows, if one sees it

  function draw() {
    for (const g of gaps) g.remove(); gaps = []; desk.style.minHeight = need(tree) + "px"; const W = desk.clientWidth, H = desk.clientHeight;
    tiles = places(held ? held.rest : tree, W, H, (n, i, unit, x, y, w, h) => { const g = element("div", "sviz-gap", desk); g.style.cssText = `left:${x}px;top:${y}px;width:${w}px;height:${h}px;cursor:${n.across ? "col" : "row"}-resize`; gaps.push(g); resize(g, n, i, unit); }).filter(t => t.n.w !== undefined);
    rects = new Map(tiles.map(t => [t.n.w, t]));
    for (const [k, f] of known) {
      const o = floats[k], r = held && held.k === k && { x: held.x, y: held.y, w: 260, h: 150 } || rects.get(k) || o && { x: Math.max(0, Math.min(o.x, W - 60)), y: Math.max(0, Math.min(o.y, H - 40)), w: Math.min(o.w, W), h: Math.min(o.h, H) }; f.box.style.display = r ? "" : "none"; f.box.classList.toggle("floating", !!o); f.box.classList.toggle("held", !!held && held.k === k);
      if (r) Object.assign(f.box.style, { left: r.x + "px", top: r.y + "px", width: r.w + "px", height: r.h + "px", zIndex: o ? o.z : 1 });
    }
    if (view.foot) view.foot.count(away.length);
    view.redraw();
  }
  const resize = (g, n, i, unit) => view.drag(g, {       // ( the gap that is held is drawn again at each move: what follows the pointer is the page )
    start: () => n.sizes.slice(), end: keep,
    move: (dx, dy, from) => { const least = LEAST * unit, s = from[i] + from[i + 1], a = Math.max(Math.min(least, s / 2), Math.min(s - Math.min(least, s / 2), from[i] + (n.across ? dx : dy) * unit)); n.sizes[i] = a; n.sizes[i + 1] = s - a; draw(); },
  });

  // Where the window `w` would go, the pointer being there: { tree }, and the place `r` it would take. The tiles are those one sees, without `w`, which is in the hand. From the edge of a tile inwards: beside the largest group that has this
  // edge too, then the next one inside it…, beside the tile; in its middle, they change places
  const EDGES = { left: r => r.x, right: r => r.x + r.w, top: r => r.y, bottom: r => r.y + r.h };
  const under = (m, w) => {
    const o = desk.getBoundingClientRect(), W = desk.clientWidth, H = desk.clientHeight, out = v => Math.max(0, v); let [x, y] = [m.clientX - o.left, m.clientY - o.top];
    if (Math.max(-x, x - W, -y, y - H) > 60) return null; x = Math.max(0, Math.min(W, x)); y = Math.max(0, Math.min(H, y));
    const t = tiles.reduce((a, b) => { const far = r => Math.hypot(out(r.x - x), out(x - r.x - r.w), out(r.y - y), out(y - r.y - r.h)); return a && far(a) <= far(b) ? a : b; }, null); if (!t) return null;
    const d = { left: x - t.x, right: t.x + t.w - x, top: y - t.y, bottom: t.y + t.h - y }, put = (at, side) => { const after = beside(structuredClone(held.rest), w, at, side); return { tree: after, r: places(after, W, H).find(p => p.n.w === w) }; };
    for (const side of Object.keys(d).sort((a, b) => d[a] - d[b])) {
      const high = side === "left" || side === "right" ? "h" : "w", groups = t.groups.filter((g, i) => Math.abs(EDGES[side](g) - EDGES[side](t)) < 1 && g[high] > (t.groups[i + 1] || t)[high] + 1), band = Math.min(BAND, .2 * (high === "h" ? t.w : t.h) / Math.max(1, groups.length));
      const g = groups[Math.floor(Math.max(0, d[side]) / band)]; if (g) return put(leaves(g.n), side);
    }
    const part = { left: d.left / t.w, right: d.right / t.w, top: d.top / t.h, bottom: d.bottom / t.h }, side = Object.keys(part).reduce((a, b) => part[a] < part[b] ? a : b); if (part[side] < .28) return put([t.n.w], side);
    const after = structuredClone(tree); swap(after, w, t.n.w); return { tree: after, r: t };
  };
  const show = hit => { target.style.display = hit ? "block" : "none"; if (hit) for (const [k, v] of [["left", hit.r.x], ["top", hit.r.y], ["width", hit.r.w], ["height", hit.r.h]]) target.style[k] = v + "px"; };

  // a window in the hand: the others take all the room, as they will be around it, and Escape puts it back
  const back = e => { if (e.key === "Escape") { release(); draw(); } };
  function hold(k) { held = { k, rest: pruned(tree, o => o !== k), x: 0, y: 0 }; desk.classList.add("moving"); addEventListener("keydown", back); draw(); }
  function release() { held = null; show(null); desk.classList.remove("moving"); removeEventListener("keydown", back); }

  function adopt(f) {
    const k = `${f.id} ${f.name}`; known.set(k, f); keys.set(f, k); let hit = null;
    f.box.addEventListener("pointerdown", () => { if (floats[k]) f.box.style.zIndex = floats[k].z = ++top; }, true);
    f.title.title = words.move;
    view.drag(f.title, {
      start: () => ({ ...floats[k], floating: !!floats[k], large: f.box.classList.contains("large") }),
      move: (dx, dy, from, m) => {
        if (from.large) return; if (from.floating) { floats[k].x = from.x + dx; floats[k].y = from.y + dy; return draw(); }
        if (!from.held) { if (Math.hypot(dx, dy) < 16 || leaves(tree).length < 2) return; from.held = true; hold(k); }
        if (held) { const o = desk.getBoundingClientRect(); held.x = Math.max(0, Math.min(desk.clientWidth - 260, m.clientX - o.left - 24)); held.y = Math.max(0, Math.min(desk.clientHeight - 150, m.clientY - o.top - 16)); Object.assign(f.box.style, { left: held.x + "px", top: held.y + "px" }); show(hit = under(m, k)); }
      },
      end: (m, from) => { if (from.large) return; const there = held && hit; hit = null; if (held) release(); if (there) tree = there.tree; if (there || from.floating) keep(); else if (from.held) draw(); },
    });
    view.drag(element("div", "sviz-grow", f.box), { start: () => ({ ...floats[k] }), move: (dx, dy, from) => { floats[k].w = Math.max(180, from.w + dx); floats[k].h = Math.max(120, from.h + dy); draw(); }, end: keep });
  }
  const twin = (f, id, options) => { const t = view.twin(f, id, options); twins.push(t.twin); adopt(t); return keys.get(t); }, fresh = () => "d" + (1 + Math.max(0, ...twins.map(t => +t.id.slice(1))));
  const gone = f => { const k = keys.get(f); f.panel.toggle(false); take(k); if (f.twin) { known.delete(k); twins = twins.filter(t => t.id !== f.id); view.remove(f); } else away.push(k); };
  // the window `f` shows something else: the window of this thing if it was put away, another one on it if it is seen elsewhere, at the place of `f`, which goes
  function become(f, id) {
    const o = view.frames.get(id), k = keys.get(f), was = keys.get(o), key = away.includes(was) ? was : twin(o, fresh()); away = away.filter(a => a !== key);
    if (floats[k]) floats[key] = { ...floats[k] }; else swap(tree, k, key);
    gone(f); keep(); known.get(key).panel.toggle(true);
  }
  view.desk = {
    come(f) {                                // and with it the ones that were made from it
      if (known.has(`${f.id} ${f.name}`)) return; adopt(f);
      if (!f.twin) for (const t of chosen && chosen.twins || []) if (t.of === f.id && !twins.includes(t)) { twin(f, t.id, t.options); }
      arrange();
    },
    tools(f, kit, row) {
      const k = keys.get(f), act = change => () => { change(); keep(); f.panel.fill(); }; if (!k || f.box.classList.contains("large")) return;
      kit.icon(floats[k] ? "tile" : "float", floats[k] ? words.tile : words.float, act(() => { if (floats[k]) { take(k); last(k); } else { const r = rects.get(k); take(k); floats[k] = { x: r.x + 24, y: r.y + 24, w: Math.min(r.w, 440), h: Math.min(r.h, 330), z: ++top }; } }), row);
      kit.icon("twin", words.twin, () => { const key = twin(f, fresh()); if (rects.has(k)) tree = beside(tree, key, [k], "right"); else last(key); keep(); }, row);
      kit.icon(f.twin ? "gone" : "away", f.twin ? words.gone : words.away, () => { gone(f); keep(); }, row);
    },
    list(kit) {                              // all the windows, seen or not, and the layout of the start
      if (known.size > 1) for (const [k, f] of known) kit.check(f.name || `${f.kind} ${f.id}`, !away.includes(k), on => { if (on) { take(k); last(k); } else gone(f); keep(); });
      if (chosen) kit.button(words.first, () => { chosen = null; try { localStorage.removeItem(place); } catch { } for (const [key, o] of [...known]) if (o.twin) { known.delete(key); view.remove(o); } twins = []; arrange(); });
    },
    contents(f) {                            // the choice of what it shows, or null: nothing else to show
      const all = [...view.frames.values()].filter(o => o.box && !o.twin); if (all.length < 2 || !keys.has(f) || f.box.classList.contains("large")) return null;
      const e = element("select"); e.setAttribute("aria-label", words.content); e.title = words.content;
      for (const o of all) { const c = element("option", "", e, o.name || `${o.kind} ${o.id}`); c.value = o.id; if (o.id === (f.twin ? f.twin.of : f.id)) c.setAttribute("selected", ""); }
      e.onchange = () => become(f, +e.value);
      return e;
    },
  };
  for (const f of [...view.frames.values()]) if (f.box) view.desk.come(f);
  let width = 0; new ResizeObserver(() => { const w = desk.clientWidth; if (!chosen && width && (w < 700) !== (width < 700)) { width = w; arrange(); } else { width = w; draw(); } }).observe(desk);
}
