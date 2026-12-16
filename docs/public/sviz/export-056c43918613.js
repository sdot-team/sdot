// sviz, what is saved from a window: an image, a text, or a film along an axis of instants. Loaded when somebody opens the panel of a window.
//
//   1. save    which file, and its name
//   2. page    the windows as they are in the page, in one picture
//   3. film    each instant in turn, once all that is seen is there
//   4. GIF     256 colours for the whole film, the box that changed at each instant
//   5. WebM    the images the browser compresses, in the file that holds them: its duration is said, one can go anywhere in it

const frames = () => new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(ok))), WORDS = { en: { none: "this browser does not compress films" }, fr: { none: "ce navigateur ne compresse pas de film" } };

// ── 1. save ──────────────────────────────────────────────────────────────────

export async function save(frame, kind, { scale = 1, light = false, axis = 0, say = () => { } } = {}) {
  keep(await made(frame, kind, { scale, light, axis, say }), frame.name, kind);
}
export function keep(blob, name, kind) {     // a file of the one who reads
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = ((name || document.title).normalize("NFC").replace(/\\[()]/g, "").replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "") || "window") + "." + kind;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
}
export async function made(frame, kind, o) {
  const m = frame.module;
  if (kind === "svg") return new Blob([m.svg(o)], { type: "image/svg+xml" });
  if (kind === "csv") return new Blob([m.csv()], { type: "text/csv" });
  if (kind === "png") { const c = await m.picture(o); return new Promise((ok, no) => c.toBlob(b => b ? ok(b) : no(new Error("PNG")), "image/png")); }
  return film(frame, kind === "gif" ? gif : webm, o);
}

// ── 2. page ──────────────────────────────────────────────────────────────────

export async function page(view, { scale: k = 1, film } = {}) {
  const all = [...view.frames.values()].filter(f => f.module && f.module.picture && f.box.offsetWidth), large = all.find(f => f.box.classList.contains("large")), room = (large ? large.box : view.grid).getBoundingClientRect();
  const out = document.createElement("canvas"), to = out.getContext("2d"), style = getComputedStyle(document.documentElement), [bg, strong, line] = ["bg", "strong", "line"].map(n => style.getPropertyValue("--sviz-" + n).trim());
  out.width = Math.round(room.width * k); out.height = Math.round(room.height * k); to.scale(k, k); to.fillStyle = bg; to.fillRect(0, 0, room.width, room.height);
  for (const f of large ? [large] : all.sort((a, b) => a.box.style.zIndex - b.box.style.zIndex)) {
    const r = f.box.getBoundingClientRect(), t = f.title.getBoundingClientRect(), c = await f.module.picture({ scale: k, film }), s = Math.min(1 / k, r.width / c.width, r.height / c.height), [w, h] = [c.width * s, c.height * s];
    to.save(); to.translate(r.left - room.left, r.top - room.top); to.beginPath(); to.roundRect(.5, .5, r.width - 1, r.height - 1, 8); to.fillStyle = bg; to.fill(); to.save(); to.clip(); to.drawImage(c, (r.width - w) / 2, (r.height - h) / 2, w, h);
    if (f.box.classList.contains("over") && f.name) { to.font = "600 13px Helvetica, Arial, sans-serif"; to.textBaseline = "middle"; to.fillStyle = strong; to.fillText(f.name.replace(/\\[()]/g, ""), t.left - r.left + 7, t.top - r.top + t.height / 2); }
    to.restore(); to.strokeStyle = line; to.stroke(); to.restore();
  }
  return out;
}

// ── 3. film ──────────────────────────────────────────────────────────────────

async function film(frame, encode, { axis, say, ...o }) {
  const { clock, view, module: m } = frame, { now, following } = clock, n = clock.choices(axis).length, fps = view.pin.fps || Math.max(3, Math.min(25, n / 6));
  clock.playing = -1;
  const picture = async k => {
    clock.go(axis, k); let wait = 0;
    do { await frames(); if (++wait > 1800) throw new Error("the data of an instant does not come"); } while (view.missing || m.settled && !m.settled());
    return m.picture({ ...o, film: true });
  };
  try { return await encode({ n, fps, picture, say, view }); } finally { Object.assign(clock, { now, following, phase: 0 }); clock.changed(); }
}

// ── 4. GIF ───────────────────────────────────────────────────────────────────

class Bytes {
  constructor() { this.a = new Uint8Array(1 << 16); this.n = 0; }
  push(...v) { this.put(v); }
  put(v) { if (this.n + v.length > this.a.length) { const b = new Uint8Array(Math.max(2 * this.a.length, this.n + v.length)); b.set(this.a.subarray(0, this.n)); this.a = b; } this.a.set(v, this.n); this.n += v.length; }
  get all() { return this.a.subarray(0, this.n); }
}
const bucket = (p, i) => (p[i] >> 3) << 10 | (p[i + 1] >> 3) << 5 | p[i + 2] >> 3;

async function gif({ n, fps, picture, say }) {
  const read = async k => { const c = await picture(k); return { W: c.width, H: c.height, p: c.getContext("2d").getImageData(0, 0, c.width, c.height).data }; };
  // the colours met, 5 bits per channel, shared out in 256 boxes: a colour that is rare but far from the others has its own
  const count = new Float64Array(32768), sum = new Float64Array(3 * 32768); let W = 0, H = 0;
  for (let k = 0; k < n; k++) { say(`GIF ${k + 1} / ${2 * n}`); const { p, ...size } = await read(k); if (!k) ({ W, H } = size); for (let i = 0; i < p.length; i += 4) { const c = bucket(p, i); count[c]++; for (let j = 0; j < 3; j++) sum[3 * c + j] += p[i + j]; } }
  const used = [...count.keys()].filter(c => count[c]), mean = c => [0, 1, 2].map(j => sum[3 * c + j] / count[c]), colours = shared(used.map(c => ({ v: mean(c), n: count[c] })), 256), nearest = new Uint8Array(32768);
  for (const c of used) { const v = mean(c); let best = 0, d = Infinity; colours.forEach((q, e) => { const f = (v[0] - q[0]) ** 2 + (v[1] - q[1]) ** 2 + (v[2] - q[2]) ** 2; if (f < d) { d = f; best = e; } }); nearest[c] = best; }
  const out = new Bytes(), text = t => [...t].map(c => c.charCodeAt(0)), two = v => [v & 255, v >> 8]; out.push(...text("GIF89a"), ...two(W), ...two(H), 0xF7, 0, 0);
  for (let e = 0; e < 256; e++) out.push(...(colours[e] || [0, 0, 0]).map(Math.round)); out.push(0x21, 0xFF, 11, ...text("NETSCAPE2.0"), 3, 1, 0, 0, 0);
  let before = null;
  for (let k = 0; k < n; k++) {
    say(`GIF ${n + k + 1} / ${2 * n}`); const { p, ...size } = await read(k); if (size.W !== W || size.H !== H) throw new Error("the window changed its size"); const now = new Uint8Array(W * H); for (let j = 0; j < now.length; j++) now[j] = nearest[bucket(p, 4 * j)];
    let x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
    if (before) { x0 = W; y0 = H; x1 = y1 = -1; for (let y = 0, j = 0; y < H; y++) for (let x = 0; x < W; x++, j++) if (now[j] !== before[j]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; y1 = y; } if (x1 < 0) x0 = y0 = x1 = y1 = 0; }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, part = new Uint8Array(w * h); for (let y = 0; y < h; y++) part.set(now.subarray((y0 + y) * W + x0, (y0 + y) * W + x1 + 1), y * w);
    out.push(0x21, 0xF9, 4, 4, ...two(Math.round(100 * (k === n - 1 ? 1.5 : 1 / fps))), 0, 0, 0x2C, ...two(x0), ...two(y0), ...two(w), ...two(h), 0); lzw(part, out); before = now;      // ( the last one stays a moment )
  }
  out.push(0x3B); return new Blob([out.all], { type: "image/gif" });
}

// boxes cut in two, the one that loses the most first, until there are `most`: the mean of each one
function shared(all, most) {
  const box = list => {
    const n = list.reduce((a, c) => a + c.n, 0), mean = [0, 1, 2].map(j => list.reduce((a, c) => a + c.n * c.v[j], 0) / n), wide = [0, 1, 2].map(j => list.reduce((a, c) => a + Math.sqrt(c.n) * (c.v[j] - mean[j]) ** 2, 0)), j = wide.indexOf(Math.max(...wide));
    return { list, mean, j, lost: list.length > 1 ? wide[j] : 0 };
  };
  const boxes = [box(all)];
  while (boxes.length < most) {
    let k = 0; boxes.forEach((b, i) => { if (b.lost > boxes[k].lost) k = i; }); const { list, j, mean, lost } = boxes[k]; if (!lost) break;
    boxes.splice(k, 1, box(list.filter(c => c.v[j] <= mean[j])), box(list.filter(c => c.v[j] > mean[j])));
  }
  return boxes.map(b => b.mean);
}

function lzw(values, out) {                  // codes from 9 to 12 bits, in blocks of 255 bytes
  const CLEAR = 256, END = 257, bytes = new Bytes(), known = new Map(); let size = 9, next = 258, held = 0, nb = 0;
  const emit = c => { held |= c << nb; nb += size; while (nb >= 8) { bytes.push(held & 255); held >>>= 8; nb -= 8; } };
  emit(CLEAR); let prefix = values[0];
  for (let i = 1; i < values.length; i++) {
    const key = prefix << 8 | values[i], code = known.get(key); if (code !== undefined) { prefix = code; continue; }
    emit(prefix); if (next > (1 << size) - 1 && size < 12) size++;
    if (next < 4096) known.set(key, next++); else { emit(CLEAR); known.clear(); size = 9; next = 258; }
    prefix = values[i];
  }
  emit(prefix); if (next > (1 << size) - 1 && size < 12) size++; emit(END); if (nb) bytes.push(held & 255);
  out.push(8); const all = bytes.all; for (let i = 0; i < all.length; i += 255) { const b = all.subarray(i, i + 255); out.push(b.length); out.put(b); } out.push(0);
}

// ── 5. WebM ──────────────────────────────────────────────────────────────────

const join = parts => { const a = new Uint8Array(parts.reduce((n, p) => n + p.length, 0)); let at = 0; for (const p of parts) { a.set(p, at); at += p.length; } return a; };
const big = (v, n) => Uint8Array.from({ length: n }, (_, i) => Math.floor(v / 256 ** (n - 1 - i)) % 256);
const real = v => { const b = new Uint8Array(8); new DataView(b.buffer).setFloat64(0, v); return b; };
// an element of the file: what it is, how long, what it holds ( other elements, bytes, a text, or a whole number on 8 bytes )
const ebml = (id, what) => { const c = Array.isArray(what) ? join(what) : typeof what === "string" ? new TextEncoder().encode(what) : typeof what === "number" ? big(what, 8) : what, size = big(c.length, 8); size[0] = 1; return join([Uint8Array.from(id.match(/../g), h => parseInt(h, 16)), size, c]); };

async function webm({ n, fps, picture, say, view }) {
  if (!window.VideoEncoder) throw new Error(WORDS[view.lang].none);
  let encoder = null, codec = null, W = 0, H = 0, failed = null, flat = null; const chunks = [];
  for (let k = 0; k < n; k++) {
    say(`WebM ${k + 1} / ${n}`); const c = await picture(k);
    if (!encoder) {
      W = c.width + c.width % 2; H = c.height + c.height % 2; flat = new OffscreenCanvas(W, H).getContext("2d");
      for (const [name, id] of [["vp09.00.51.08", "V_VP9"], ["vp8", "V_VP8"]]) { const config = { codec: name, width: W, height: H, framerate: fps, bitrate: Math.max(2e6, .25 * W * H * fps) }; if (!(await VideoEncoder.isConfigSupported(config)).supported) continue; codec = id; encoder = new VideoEncoder({ output: p => { const data = new Uint8Array(p.byteLength); p.copyTo(data); chunks.push({ data, key: p.type === "key", time: Math.round(p.timestamp / 1000) }); }, error: e => { failed = e; } }); encoder.configure(config); break; }
      if (!encoder) throw new Error(WORDS[view.lang].none);
    }
    flat.drawImage(c, 0, 0); const f = new VideoFrame(flat.canvas, { timestamp: Math.round(1e6 * k / fps), duration: Math.round(1e6 / fps) }); encoder.encode(f, { keyFrame: k % Math.max(1, Math.round(4 * fps)) === 0 }); f.close(); if (failed) throw failed;
    while (encoder.encodeQueueSize > 4) await new Promise(ok => setTimeout(ok, 5));
  }
  await encoder.flush(); encoder.close(); if (failed) throw failed;
  // a cluster begins at each image that needs no other, and the cues say where
  const groups = []; for (const c of chunks) { if (c.key) groups.push([]); groups.at(-1).push(c); }
  const clusters = groups.map(g => ebml("1F43B675", [ebml("E7", g[0].time), ...g.map(c => ebml("A3", join([Uint8Array.of(0x81), big(c.time - g[0].time, 2), Uint8Array.of(c.key ? 0x80 : 0), c.data])))]));
  const info = ebml("1549A966", [ebml("2AD7B1", 1e6), ebml("4D80", "sviz"), ebml("5741", "sviz"), ebml("4489", real(1000 * n / fps))]);
  const tracks = ebml("1654AE6B", [ebml("AE", [ebml("D7", 1), ebml("73C5", 1), ebml("83", 1), ebml("86", codec), ebml("E0", [ebml("B0", W), ebml("BA", H)])])]);
  const cues = at => { let here = at; return ebml("1C53BB6B", clusters.map((c, i) => { const q = ebml("BB", [ebml("B3", groups[i][0].time), ebml("B7", [ebml("F7", 1), ebml("F1", here)])]); here += c.length; return q; })); }, head = info.length + tracks.length;      // ( whole numbers have all the same length: so have the cues, whatever they say )
  return new Blob([ebml("1A45DFA3", [ebml("4286", 1), ebml("42F7", 1), ebml("42F2", 4), ebml("42F3", 8), ebml("4282", "webm"), ebml("4287", 4), ebml("4285", 2)]), ebml("18538067", [info, tracks, cues(head + cues(0).length), ...clusters])], { type: "video/webm" });
}
