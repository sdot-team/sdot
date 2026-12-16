// sviz, pictures by Blender of what a scene shows. Loaded when somebody opens the panel of a scene in 3D, in a page served by this machine.
//
//   1. the service   who answers: errand, which starts it once a person authorized it, or the address said by ?blender=
//   2. the picture   what is shown, sent as arrays when it changed, then the picture asked for, over the scene until it is drawn again
//   3. attach        the section of the panel

const WORDS = {
  en: { title: "Blender", render: "picture of this view", again: "try again", steps: "quality", size: "size", on: "on", sending: "sending the scene…", working: n => `Blender: ${n} samples…`, done: (n, t) => `${n} samples, ${t} s`, moved: "the view changed: the picture is dropped",
    without: "Blender is started by errand: open this view with `errand open`. Without errand: python -m sviz blender --port 8123, then ?blender=http://127.0.0.1:8123 at the end of the address of this page." },
  fr: { title: "Blender", render: "image de cette vue", again: "réessayer", steps: "qualité", size: "taille", on: "sur", sending: "envoi de la scène…", working: n => `Blender : ${n} échantillons…`, done: (n, t) => `${n} échantillons, ${t} s`, moved: "la vue a changé : l'image est abandonnée",
    without: "C'est errand qui lance Blender : ouvrir cette vue avec `errand open`. Sans errand : python -m sviz blender --port 8123, puis ?blender=http://127.0.0.1:8123 au bout de l'adresse de cette page." },
};
const CSS = ".sviz-blender{position:absolute;inset:0;width:100%;height:100%;pointer-events:none} .sviz-asked{font-size:12px;line-height:1.45;overflow-wrap:anywhere;max-width:340px}";

// ── 1. the service ───────────────────────────────────────────────────────────

const FROM = "https://download.blender.org/release/Blender5.2/blender-5.2.2-", TOOL = {
  min: "5.0", look: { "macos-*": ["/Applications/Blender.app/Contents/MacOS/Blender"], "*": ["blender"] },
  version_from: [{ plist: "../Info.plist", key: "CFBundleShortVersionString" }, { dirname: "blender-(\\d+\\.\\d+\\.\\d+)" }, { dpkg: "blender" }, { snap: "blender" }],
  fetch: {
    "macos-arm64": { url: FROM + "macos-arm64.dmg", sha256: "dc4125399b8bfefe283cc1624d6cfc7809d1cac20ace51072127eb371f31f210", run: "Blender.app/Contents/MacOS/Blender", version: "5.2.2" },
    "linux-x86_64": { url: FROM + "linux-x64.tar.xz", sha256: "84098912789dc450e95697c4184fb8a90acbe5111c2ba4aede3fecb57806a168", run: "blender-5.2.2-linux-x64/blender", version: "5.2.2" },
    "windows-x86_64": { url: FROM + "windows-x64.zip", sha256: "3849d17a682cba006075aaa3f3597ecb5c9c30ec31035b2e092c53e40679b535", run: "blender-5.2.2-windows-x64/blender.exe", version: "5.2.2" },
    "windows-arm64": { url: FROM + "windows-arm64.zip", sha256: "2e90b53c9443cc56d2be75a61550a38e4aba942c8cded046ceff98ed58ebc67b", run: "blender-5.2.2-windows-arm64/blender.exe", version: "5.2.2" },
  },
};
const described = version => ({
  name: "sviz.blender", protocol: 1, text: "Pictures of a scene by Blender ( Cycles, on the graphics card when there is one ).",
  run: ["{python}", "-m", "sviz", "blender", "--blender", "{tool:blender}", "--port", "{port}"], python: { install: ["sviz==" + version] }, tools: { blender: TOOL }, needs: { gpus: "0-1" }, idle: "10m",
});
const byHand = () => new URLSearchParams(location.search).get("blender"), json = (url, o) => fetch(url, o).then(async r => ({ ok: r.ok, said: await r.json().catch(() => null) }), () => ({ ok: false, said: null }));

// { url }, or { why, html }: html is what errand says of it, with its button to set it up, as it is
async function service(view, on, words) {
  if (byHand()) return { url: byHand().replace(/\/?$/, "/") };
  const { ok, said } = await json(".errand/srv", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...described(view.pin.version), ...(on ? { on } : {}) }) });
  return ok && said && said.url ? said : said && said.error ? said : { why: words.without };
}

// ── 2. the picture ───────────────────────────────────────────────────────────

// a JSON text with its length before it, then the arrays of real numbers it names ( `unpacked` in blender/geometry.py )
function packed(o) {
  const arrays = []; let n = 0;
  const said = v => { if (v instanceof Float32Array) throw new Error("an array without its shape"); if (v && v.array) { const r = { $: [n, v.shape] }; arrays.push(v.array); n += v.array.length; return r; } return Array.isArray(v) ? v.map(said) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, said(x)])) : v; };
  let head = new TextEncoder().encode(JSON.stringify(said(o))); const size = Math.ceil(head.length / 4) * 4, padded = new Uint8Array(size).fill(32); padded.set(head); head = padded;
  return new Blob([new Uint32Array([size]), head, ...arrays]);
}
const post = async (url, body) => { const r = await fetch(url, { method: "POST", body }); if (!r.ok && r.status !== 409) throw new Error(`Blender: ${r.status} ${await r.text()}`); return r; };

class Pictures {
  constructor(w, box) { Object.assign(this, { w, box, url: null, sent: null, name: null, img: null, drawn: "" }); }
  async scene() {
    const s = this.w.module.solids(), same = this.sent && s.stamp.length === this.sent.length && s.stamp.every((v, i) => v === this.sent[i]);
    if (!same || !this.name) { this.name = null; this.name = (await (await post(this.url + "scene", packed(s.scene))).json()).scene; this.sent = s.stamp; }
  }
  async make(samples, scale) {
    const { camera } = this.w.module.solids(true), ask = () => post(this.url + "picture/" + this.name, JSON.stringify({ camera, samples, width: Math.round(this.box.clientWidth * scale), height: Math.round(this.box.clientHeight * scale) }));
    await this.scene(); let r = await ask(); if (r.status === 409) { this.name = null; await this.scene(); r = await ask(); }
    return r.blob();
  }
  // over the scene, until it is drawn again: it would no longer be a picture of it
  show(blob) {
    this.drop(); this.img = document.createElement("img"); this.img.className = "sviz-blender"; this.img.alt = ""; this.img.src = URL.createObjectURL(blob); this.box.querySelector("canvas").after(this.img);
    this.seen = new MutationObserver(() => this.drop()); this.seen.observe(this.box, { attributes: true, attributeFilter: ["data-drawn"] });
  }
  drop() { if (!this.img) return; this.seen.disconnect(); URL.revokeObjectURL(this.img.src); this.img.remove(); this.img = null; this.blob = null; }
}

// ── 3. attach ────────────────────────────────────────────────────────────────

let styled = false;
export function attach(w) {
  const { view } = w, words = WORDS[view.lang], box = w.body.querySelector(".sviz-scene"), it = new Pictures(w, box), kept = "sviz.blender.on"; if (!styled) { styled = true; view.element("style", "", document.head, CSS); }
  let samples = 128, scale = devicePixelRatio > 1 ? 2 : 1, busy = false, said = "", refused = null, machines = null, on = ""; try { on = localStorage.getItem(kept) || ""; } catch { }
  const say = t => { said = t; w.panel.fill(); };
  async function render() {
    if (busy) return; busy = true; refused = null;
    try {
      if (!machines && !byHand()) { const m = await json(".errand/machines"); machines = m.ok && Array.isArray(m.said) ? m.said : []; if (!machines.some(o => o.id === on)) on = ""; }
      const got = await service(view, on, words); if (!got.url) { refused = got; return say(""); }
      it.url = got.url; say(words.sending); const first = box.dataset.drawn, t = performance.now();
      for (const n of samples > 16 ? [8, samples] : [samples]) {
        say(words.working(n)); const blob = await it.make(n, n === 8 && samples > 16 ? scale / 2 : scale); if (box.dataset.drawn !== first) return say(words.moved);
        it.show(blob); it.blob = blob; say(words.done(n, ((performance.now() - t) / 1000).toFixed(1)));
      }
    } catch (e) { console.error(e); say(e.message); } finally { busy = false; }
  }
  w.panel.section(words.title, kit => {
    const row = kit.buttons(); kit.button(refused ? words.again : words.render, render, row);
    if (it.blob) kit.button("PNG", async () => (await view.load("export")).keep(it.blob, w.name, "png"), row);
    kit.select(words.steps, [16, 128, 512, 2048].map(n => [n, n]), samples, v => { samples = +v; }); kit.select(words.size, [1, 2, 4].map(k => [k, "× " + k]), scale, v => { scale = +v; });
    if (machines && machines.length > 1) kit.select(words.on, machines.map(m => [m.here ? "" : m.id, m.name]), on, v => { on = v; try { localStorage.setItem(kept, on); } catch { } });
    if (refused) { const e = view.element("div", "sviz-asked", kit.box); if (refused.html) e.innerHTML = refused.html; else e.textContent = refused.why || refused.error; }
    kit.text(said);
  }, !!byHand());
}
