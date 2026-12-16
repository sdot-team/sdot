// sviz, the scenes: points, images, edges, faces, cells and volumes, in 2D and in 3D. This module is the files of `scene/`, one after the
// other:
//
//   1_maths     vectors, rotations, boxes
//   2_camera    the point of view, and what a gesture does to it
//   3_programs  what runs on the card
//   4_card      the one WebGL context of the page: programs, buffers, textures, and what they cost
//   5_shapes    clouds, edges, faces, cells: from the arrays of a state to what is drawn
//   6_pictures  images and volumes; the scales of colour
//   7_light     what the light that comes from everywhere reaches
//   8_paint     one picture of a scene
//   9_window    open: the canvas, the gestures, the tools

const WORDS = {
  en: { whole: "whole", cut: "cut", settings: "settings", spheres: "balls", onCut: "on the cut", sum: "sum", through: "through", cloud: "cloud", volume: "volume", difference: "difference", colour: "colour", own: "own colours", depth: "depth",
    size: "size of the points", opacity: "opacity of the faces", hidden: "hidden edges", ghost: "pale", removed: "removed", all: "all seen", none: "no edge", relief: "relief", contact: "contact shadows", occlusion: "ambient occlusion", entire: "whole elements", flat: "no perspective",
    scale: "colour scale", here: "this instant", ever: "all", typed: "typed", top: "top of the sums", lines: "level lines", rims: "outlines", box: "edges of the box", axes: "axes", display: "display", colours: "colours", map: "colour map", auto: "automatic", shown: "shown", from: "of", old: "This browser has no WebGL 2.", at: "at" },
  fr: { whole: "tout voir", cut: "coupe", settings: "réglages", spheres: "boules", onCut: "sur la coupe", sum: "somme", through: "à travers", cloud: "nuage", volume: "volume", difference: "différence", colour: "couleur", own: "couleurs propres", depth: "profondeur",
    size: "taille des points", opacity: "opacité des faces", hidden: "arêtes cachées", ghost: "pâles", removed: "enlevées", all: "toutes vues", none: "aucune arête", relief: "relief", contact: "ombres de contact", occlusion: "occlusion ambiante", entire: "éléments entiers", flat: "sans perspective",
    scale: "échelle des couleurs", here: "cet instant", ever: "tous", typed: "à la main", top: "haut des sommes", lines: "lignes de niveau", rims: "contours", box: "arêtes de la boîte", axes: "axes", display: "affichage", colours: "couleurs", map: "palette", auto: "automatique", shown: "vu", from: "de", old: "Ce navigateur n'a pas WebGL 2.", at: "à" },
};

// ── 1. maths ─────────────────────────────────────────────────────────────────

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const plus = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
const across = (v, u) => plus(v, u, -dot(v, u));                           // v without its part along the unit vector u

// rotations are quaternions [ x, y, z, w ]
const turnAfter = (a, b) => [                                               // b first, then a
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const turnAround = (axis, angle) => { const s = Math.sin(angle / 2); return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)]; };
const turned = (q, v) => { const t = cross(q, v).map(x => 2 * x); return plus(plus(v, t, q[3]), cross(q, t)); };
function turnTo(right, up, back) {                                          // the rotation that takes x, y, z there
  const m = [right, up, back], trace = m[0][0] + m[1][1] + m[2][2];
  if (trace > 0) { const s = 2 * Math.sqrt(trace + 1); return [(m[1][2] - m[2][1]) / s, (m[2][0] - m[0][2]) / s, (m[0][1] - m[1][0]) / s, s / 4]; }
  const i = m[0][0] > m[1][1] && m[0][0] > m[2][2] ? 0 : m[1][1] > m[2][2] ? 1 : 2, j = (i + 1) % 3, k = (i + 2) % 3, s = 2 * Math.sqrt(1 + m[i][i] - m[j][j] - m[k][k]), q = [0, 0, 0, (m[j][k] - m[k][j]) / s];
  q[i] = s / 4; q[j] = (m[j][i] + m[i][j]) / s; q[k] = (m[k][i] + m[i][k]) / s;
  return q;
}

// matrices by columns, as WebGL takes them
function product(a, b) {
  const r = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) r[4 * j + i] = a[i] * b[4 * j] + a[4 + i] * b[4 * j + 1] + a[8 + i] * b[4 * j + 2] + a[12 + i] * b[4 * j + 3];
  return r;
}

class Box {                                                                 // in the three directions that are seen
  constructor() { this.lo = [Infinity, Infinity, Infinity]; this.hi = [-Infinity, -Infinity, -Infinity]; }
  add(lo, hi = lo) { for (let k = 0; k < 3; k++) { if (lo[k] < this.lo[k]) this.lo[k] = lo[k]; if (hi[k] > this.hi[k]) this.hi[k] = hi[k]; } return this; }
  join(b) { return b && !b.empty ? this.add(b.lo, b.hi) : this; }
  get empty() { return this.lo.some((v, k) => !(v <= this.hi[k])); }
  get centre() { return this.lo.map((v, k) => (v + this.hi[k]) / 2); }
  get radius() { return Math.max(Math.hypot(...this.lo.map((v, k) => this.hi[k] - v)) / 2, 1e-30); }
  get corners() { return Array.from({ length: 8 }, (_, m) => [0, 1, 2].map(k => (m >> k) & 1 ? this.hi[k] : this.lo[k])); }
  wider(part) { const d = part * Math.max(...this.lo.map((v, k) => this.hi[k] - v)); return new Box().add(this.lo.map(v => v - d), this.hi.map(v => v + d)); }
  get key() { return this.lo.concat(this.hi).join(); }
}

// ── 2. camera ────────────────────────────────────────────────────────────────
//
// Its orientation is a rotation, not two angles: there is no ground here and no "up". A gesture turns the scene around an axis of the SCREEN,
// the same way whatever the orientation was, with no pole and no stop.

const OPENING = Math.PI / 4, MARGIN = .04, LINES = 8;

class Camera {
  constructor(flat, start = {}) {
    Object.assign(this, { flat, start, target: [0, 0, 0], far: 3, turn: [0, 0, 0, 1], parallel: flat || !!start.parallel, box: null, touched: false, stale: true, pivot: 3, lines: [], size: [1, 1] });
    this.aim = () => null;                                                  // the point of the scene under a pixel, or null: given by the window
  }

  get right() { return turned(this.turn, [1, 0, 0]); }
  get up() { return turned(this.turn, [0, 1, 0]); }
  get front() { return turned(this.turn, [0, 0, -1]); }
  get eye() { return plus(this.target, this.front, -this.far); }
  get half() { return this.far * Math.tan(OPENING / 2); }                   // half the height of what is seen at the target

  // the whole box in the picture: its corners seen in the starting orientation, as near as the farthest one allows
  fit(box) {
    this.box = box; this.touched = false; this.stale = true; this.lines = [];
    const s = this.start;
    if (this.flat) this.turn = [0, 0, 0, 1];
    else if (s.toward) {
      const back = unit(s.toward.map(v => -v)); let side = cross(s.up || [0, 0, 1], back);
      if (Math.hypot(...side) < 1e-6) side = cross(Math.abs(back[0]) < .9 ? [1, 0, 0] : [0, 1, 0], back);
      side = unit(side); this.turn = turnTo(side, cross(back, side), back);
    } else this.turn = turnAfter(turnAround([0, 1, 0], .6), turnAround([1, 0, 0], -.35));
    const wide = this.size[0] / Math.max(this.size[1], 1), axes = [this.right, this.up, this.front], seen = box.corners.map(p => axes.map(a => dot(a, p)));
    const mid = [0, 1, 2].map(k => (Math.min(...seen.map(q => q[k])) + Math.max(...seen.map(q => q[k]))) / 2), t = Math.tan(OPENING / 2) * (1 - MARGIN);
    this.target = plus(plus(plus([0, 0, 0], axes[0], mid[0]), axes[1], mid[1]), axes[2], mid[2]);
    this.far = Math.max(1e-6 * box.radius, ...seen.map(q => {
      const x = Math.abs(q[0] - mid[0]), y = Math.abs(q[1] - mid[1]), z = this.flat || this.parallel ? 0 : mid[2] - q[2];
      return Math.max(z + x / (t * wide), z + y / t);
    }));
    if (s.target) this.target = [...s.target, 0].slice(0, 3);
    if (s.distance) this.far = s.distance;
    this.pivot = this.far;
  }

  // from the world to the camera, and from there to the picture; `ball`: what has to be between the two planes
  matrices(box) {
    const [r, u, f] = [this.right, this.up, this.front], e = this.eye, wide = this.size[0] / Math.max(this.size[1], 1), R = box.radius, d = dot(plus(box.centre, e, -1), f);
    const view = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, e), -dot(u, e), dot(f, e), 1]);
    const near = this.parallel ? d - 1.5 * R : Math.max(d - 1.5 * R, 1e-3 * R), far = Math.max(d + 1.5 * R, near + R), P = new Float32Array(16), t = 1 / Math.tan(OPENING / 2);
    if (this.parallel) { P[0] = 1 / (this.half * wide); P[5] = 1 / this.half; P[10] = -2 / (far - near); P[14] = -(far + near) / (far - near); P[15] = 1; }
    else { P[0] = t / wide; P[5] = t; P[10] = -(far + near) / (far - near); P[11] = -1; P[14] = -2 * far * near / (far - near); }
    return { view, P, all: product(P, view), near, far, depth: [d - R, d + R] };
  }

  // ── a pixel and the world
  onTarget(x, y) {                                                          // the point of this pixel in the plane of the target
    const [w, h] = this.size, k = this.half;
    return plus(plus(this.target, this.right, (2 * x / w - 1) * k * w / h), this.up, (1 - 2 * y / h) * k);
  }
  ray(x, y) {
    const p = this.onTarget(x, y);
    return this.parallel ? { o: plus(p, this.front, -this.far), d: this.front } : { o: this.eye, d: unit(plus(p, this.eye, -1)) };
  }
  pixel(far) { return 2 * (this.parallel ? this.half : Math.tan(OPENING / 2) * far) / this.size[1]; }      // its size in the world, that far
  depthAt(x, y) { const p = this.aim(x, y); return p ? Math.max(1e-30, dot(plus(p, this.eye, -1), this.front)) : this.far; }
  pointAt(x, y, depth) { const r = this.ray(x, y), f = this.front; return plus(r.o, r.d, (depth - dot(plus(r.o, this.eye, -1), f)) / dot(r.d, f)); }

  // ── the gestures, in pixels
  move(dx, dy, depth = this.depthOfPivot()) {                               // at the depth of what is held, which then follows the pointer
    const k = this.pixel(depth);
    this.target = plus(plus(this.target, this.right, -dx * k), this.up, dy * k);
    this.touched = this.stale = true;
  }
  closer(factor, x, y, depth = this.depthAt(x, y)) {                        // the point of this pixel stays where it is
    const p = this.pointAt(x, y, depth), before = this.far;
    this.far = Math.max(1e-30, Math.min(before * factor, 1e30));
    const k = this.far / before;
    this.target = plus(p, plus(this.target, p, -1), k);
    this.touched = this.stale = true;
    return k;
  }
  orbit(dx, dy) {                                                           // around the point at the middle of the picture, which stays there
    if (this.flat) return this.move(dx, dy);
    const z = this.depthOfPivot(true), p = plus(this.eye, this.front, z), q = turnAfter(this.turn, turnAfter(turnAround([0, 1, 0], -dx * .008), turnAround([1, 0, 0], -dy * .008))), l = Math.hypot(...q);
    this.turn = q.map(v => v / l);
    this.target = plus(p, this.front, this.far - z);
    this.touched = true;
  }

  // The depth of what one turns around. One puts what matters at the middle, turns, puts it back at the middle: the lines through the middle at the
  // start of each turn then cross at that very point, which says its depth. Else what is seen at the middle; else the depth of the target.
  depthOfPivot(starts = false) {
    if (!this.stale) return this.pivot;
    this.stale = false;
    const o = this.eye, d = this.front, crossing = this.crossing(o, d);
    if (starts) {
      const last = this.lines.at(-1);
      if (last && dot(last.d, d) > .99999 && Math.hypot(...across(plus(o, last.o, -1), last.d)) < 1e-3 * this.box.radius) this.lines.pop();
      this.lines.push({ o, d }); if (this.lines.length > LINES) this.lines.shift();
    }
    return this.pivot = crossing ?? this.depthAt(this.size[0] / 2, this.size[1] / 2);
  }
  crossing(o, d) {                                                          // least squares; the lines that pass far from the others count less and less
    const n = this.lines.length, R = this.box ? this.box.radius : 1, recent = this.lines.map((_, i) => .8 ** (n - 1 - i)); let w = recent, t = 0;
    if (!n) return null;
    for (let turn = 0; turn < 4; turn++) {
      let a = 0, b = 0;
      this.lines.forEach((l, i) => { const p = across(d, l.d); a -= w[i] * dot(across(plus(o, l.o, -1), l.d), p); b += w[i] * dot(p, p); });
      if (b < .03) return null;                                             // they are nearly parallel
      t = a / b;
      w = this.lines.map((l, i) => { const q = across(plus(plus(o, d, t), l.o, -1), l.d); return recent[i] / (1 + dot(q, q) / (.03 * R) ** 2); });
    }
    return t > 0 && t < 20 * (this.far + R) ? t : null;
  }
}

// ── 3. programs ──────────────────────────────────────────────────────────────
//
// An attribute has the same place in all of them: 0 the position, 1 a second one, 2 the radius, 3 the colour, 4 the value, 5 the ellipse, 6 the density,
// 7 the middle of the element: where it is for the cut, when the cut takes whole elements away ( uEntire ).
// A value that is not a number is NONE ( a card may be built not to know them ).

const NONE = -3e38;

const COLOUR = `
uniform int uPaint; uniform vec4 uCol; uniform sampler2D uRamp; uniform vec2 uRange;                      // uPaint: 0 that of the item, 1 its own, + 2 by its value
vec4 painted(vec4 own, float value) {
  vec4 c = uPaint % 2 == 1 ? vec4(own.rgb, own.a * uCol.a) : uCol;
  return uPaint >= 2 && value > -2e38 ? vec4(textureLod(uRamp, vec2((0.5 + 255.0 * clamp((value - uRange.x) / (uRange.y - uRange.x), 0.0, 1.0)) / 256.0, 0.5), 0.0).rgb, uCol.a) : c;
}`;

// THE CUT: a corner of the scene taken away, where ( p - uCutC ) * uCutS > 0 on the three axes
const CUT = `
uniform float uCut; uniform vec3 uCutS; uniform vec3 uCutC;
bool away(vec3 p) { return uCut > 0.5 && all(greaterThan((p - uCutC) * uCutS, vec3(0.0))); }`;

const SCREEN = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;      // one triangle over all of it

const POINT = `#version 300 es
layout(location = 0) in vec3 aPos; layout(location = 1) in vec3 aNext; layout(location = 2) in float aRad; layout(location = 3) in vec4 aCol;
layout(location = 4) in float aVal; layout(location = 5) in vec4 aMat; layout(location = 6) in float aAmp;
uniform mat4 uAll; uniform mat4 uView; uniform float uPixels; uniform float uParallel; uniform vec2 uHalf; uniform float uScale; uniform float uDot; uniform float uMix; uniform float uGrow;
uniform float uByDepth; uniform vec2 uDepth; uniform float uBall; uniform float uEntire; uniform vec3 uCutS; uniform vec3 uCutC;
out vec4 vCol; out vec3 vC; out float vR; out vec2 vD; out float vAmp;` + COLOUR + `
// a point is a square of its size ON SCREEN, one instance ( gl_PointSize stops at 64 to 511 pixels )
const vec2 CORNER[6] = vec2[6](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
vec3 byDepth(float t) {                                // warm in front, cool behind
  const vec3 a = vec3(0.95, 0.38, 0.25), b = vec3(0.98, 0.75, 0.30), c = vec3(0.30, 0.72, 0.66), d = vec3(0.25, 0.38, 0.80);
  return t < 1.0 / 3.0 ? mix(a, b, 3.0 * t) : t < 2.0 / 3.0 ? mix(b, c, 3.0 * t - 1.0) : mix(c, d, 3.0 * t - 2.0);
}
void main() {
  vec3 p = uMix > 0.0 ? mix(aPos, aNext, uMix) : aPos;
  if (uEntire > 0.5 && all(greaterThan((p - uCutC) * uCutS, vec3(0.0)))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec4 c = uAll * vec4(p, 1.0), q = uView * vec4(p, 1.0);
  float perWorld = uPixels / (uParallel > 0.5 ? 1.0 : max(-q.z, 1e-30));                                  // pixels per unit of length, there
  float r = aRad > 0.0 ? aRad * uScale : uDot / perWorld, px = max(r * perWorld, 0.5);                    // without a radius: so many pixels
  float wide = 1.0 + uGrow;
  if (uBall > 0.5 && uParallel < 0.5) { float k = r / max(-q.z, 1e-30); wide *= sqrt((1.0 + dot(q.xy, q.xy) / (q.z * q.z)) / max(1.0 - k * k, 0.05)); }      // a ball in perspective is seen larger than its disc, and longer away from the middle
  vD = CORNER[gl_VertexID] * wide; vAmp = aAmp; vC = q.xyz; vR = r;
  if (aMat != vec4(0.0)) c = uAll * vec4(p + vec3(aMat.x * vD.x + aMat.y * vD.y, aMat.z * vD.x + aMat.w * vD.y, 0.0) * uScale, 1.0);      // an ellipse
  else c.xy += vD * px / uHalf * c.w;
  gl_Position = c;
  vCol = painted(aCol, aVal);
  if (uByDepth > 0.5) vCol.rgb = byDepth(clamp((-q.z - uDepth.x) / (uDepth.y - uDepth.x), 0.0, 1.0));
}`;

// the ray of a pixel in the space of the camera, and its interval [ lo, hi ] in the corner taken away ( three half-spaces dot( n, q ) > k ): empty when
// hi <= lo; by: the face it leaves the corner by
const RAY = `
uniform mat4 uP; uniform float uCut; uniform vec4 uCutP[3]; uniform vec2 uSize;
void rayAt(vec2 pixel, out vec3 o, out vec3 d) {
  vec2 p = pixel / uSize * 2.0 - 1.0;
  if (uP[2][3] != 0.0) { o = vec3(0.0); d = normalize(vec3(p.x / uP[0][0], p.y / uP[1][1], -1.0)); }
  else { o = vec3(p.x / uP[0][0], p.y / uP[1][1], 0.0); d = vec3(0.0, 0.0, -1.0); }
}
void corner(vec3 o, vec3 d, out float lo, out float hi, out int by) {
  lo = -1e30; hi = 1e30; by = -1;
  if (uCut < 0.5) { hi = -1e30; return; }
  for (int i = 0; i < 3; i++) {
    float dn = dot(uCutP[i].xyz, d), h = dot(uCutP[i].xyz, o) - uCutP[i].w;
    if (abs(dn) < 1e-7) { if (h <= 0.0) hi = -1e30; }
    else if (dn > 0.0) lo = max(lo, -h / dn);
    else if (-h / dn < hi) { hi = -h / dn; by = i; }
  }
}
float depthOf(vec3 q) { vec4 c = uP * vec4(q, 1.0); return 0.5 * c.z / c.w + 0.5; }`;

// what is looked at on a face: in 3D, where the ray leaves the corner taken away, inside the box of the scene; in 2D, the plane z = 0
const FACE = `
uniform float uFlat; uniform mat4 uView; uniform vec3 uBoxLo; uniform vec3 uBoxHi;
bool onFace(vec3 o, vec3 d, out float t) {
  if (uFlat > 0.5) { vec3 n = uView[2].xyz; t = dot(n, uView[3].xyz - o) / dot(n, d); return true; }
  float lo, hi; int by; corner(o, d, lo, hi, by);
  if (!(lo < hi) || by < 0 || hi > 1e29 || hi < 0.0) return false;
  vec3 w = transpose(mat3(uView)) * (o + hi * d - uView[3].xyz);
  t = hi;
  return all(greaterThanEqual(w, uBoxLo)) && all(lessThanEqual(w, uBoxHi));
}`;

const PROGRAMS = {
  points: [POINT, `#version 300 es
precision highp float; precision highp int;
in vec4 vCol; in vec3 vC; in float vR; in vec2 vD; out vec4 oCol;
uniform float uBall;` + RAY + `
const vec3 LIGHT = vec3(-0.45, 0.55, 0.70);            // from the upper left, in front
vec3 lit(vec3 n, vec3 d) { vec3 l = normalize(LIGHT); return vCol.rgb * (0.45 + 0.65 * max(dot(n, l), 0.0)) + 0.22 * pow(max(dot(reflect(-l, n), -d), 0.0), 24.0); }
void main() {
  if (uBall < 0.5) { if (dot(vD, vD) > 1.0) discard; gl_FragDepth = gl_FragCoord.z; oCol = vCol; return; }
  // a true sphere: the depth of its surface, so that spheres go into one another. And the cut, exactly: the first point of it that is not in the corner is either
  // on its surface or in its section, a disc on a face of the cut. The ray is that of the pixel, so that all the spheres find the same depth on a face
  vec3 o, d; rayAt(gl_FragCoord.xy, o, d);
  vec3 oc = o - vC; float b = dot(d, oc), h = b * b - (dot(oc, oc) - vR * vR), lo, hi; int by;
  if (h < 0.0) discard;
  corner(o, d, lo, hi, by);
  float t0 = -b - sqrt(h), t = t0; bool section = lo < hi && t0 >= lo && t0 < hi;
  if (section) { if (hi >= -b + sqrt(h)) discard; t = hi; }
  vec3 q = o + t * d, n = (q - vC) / vR; gl_FragDepth = depthOf(q);
  if (section) { float e = length(n); oCol = vec4(vCol.rgb * (0.8 + 0.25 * abs(dot(uCutP[by].xyz, normalize(vec3(0.25, 0.45, 1.0))))) * (e > 1.0 - 1.2 * fwidth(e) ? 0.7 : 1.0), vCol.a); }
  else oCol = vec4(lit(n, d), vCol.a);
}`],

  faces: [`#version 300 es
layout(location = 0) in vec3 aPos; layout(location = 1) in vec3 aNrm; layout(location = 3) in vec4 aCol; layout(location = 4) in float aVal; layout(location = 7) in vec3 aMid;
uniform mat4 uAll; uniform mat4 uView; uniform float uEntire; out vec4 vCol; out vec3 vN; out vec3 vW;` + COLOUR + `
void main() { vW = uEntire > 0.5 ? aMid : aPos; gl_Position = uAll * vec4(aPos, 1.0); vN = mat3(uView) * aNrm; vCol = painted(aCol, aVal); }`, `#version 300 es
precision highp float;
in vec4 vCol; in vec3 vN; in vec3 vW; out vec4 oCol; uniform float uBall;` + CUT + `
void main() {                                          // lit from the front on BOTH sides: the inside of an open shape stays readable
  if (away(vW)) discard;
  oCol = vec4(vCol.rgb * (uBall > 0.5 ? 0.45 + 0.55 * abs(dot(normalize(vN), normalize(vec3(0.25, 0.45, 1.0)))) : 1.0), vCol.a);
}`],

  edges: [`#version 300 es
layout(location = 0) in vec3 aPos; layout(location = 1) in vec3 aNext; layout(location = 3) in vec4 aCol; layout(location = 4) in float aVal; layout(location = 7) in vec3 aMid;
uniform mat4 uAll; uniform float uEntire; uniform vec2 uHalf; uniform float uWidth; uniform vec4 uTint; out vec4 vCol; out vec3 vW; out float vAlong;` + COLOUR + `
const vec2 CORNER[6] = vec2[6](vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(0.0, -1.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
void main() {                                          // an edge is one instance, widened ON SCREEN ( a card draws lines of one pixel )
  vec2 k = CORNER[gl_VertexID]; vW = uEntire > 0.5 ? aMid : mix(aPos, aNext, k.x);
  vec4 a = uAll * vec4(aPos, 1.0), b = uAll * vec4(aNext, 1.0), c = mix(a, b, k.x);
  vec2 d = b.xy / max(b.w, 1e-30) * uHalf - a.xy / max(a.w, 1e-30) * uHalf; float l = length(d); d = l > 1e-6 ? d / l : vec2(1.0, 0.0);
  c.xy += vec2(-d.y, d.x) * (uWidth * 0.5 * k.y) / uHalf * c.w;
  gl_Position = c; vAlong = k.x * l; vCol = painted(aCol, aVal);
  if (uTint.a > 0.0) vCol = vec4(mix(vCol.rgb, uTint.rgb, uTint.a), 1.0);      // the contour of a face, from the colour of the face
}`, `#version 300 es
precision highp float;
in vec4 vCol; in vec3 vW; in float vAlong; out vec4 oCol; uniform float uAlpha; uniform float uDash;` + CUT + `
void main() { if (away(vW) || uDash > 0.0 && mod(vAlong, uDash) > 0.6 * uDash) discard; oCol = vec4(vCol.rgb, vCol.a * uAlpha); }`],

  // an image: a rectangle from uO along uU and uV; a value is found by its column along uU, its row along uV, and is stored the rows first
  image: [`#version 300 es
uniform mat4 uAll; uniform vec3 uO; uniform vec3 uU; uniform vec3 uV; out vec2 vT; out vec3 vW;
const vec2 CORNER[6] = vec2[6](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
void main() { vec2 k = CORNER[gl_VertexID]; vT = k.yx; vW = uO + k.x * uU + k.y * uV; gl_Position = uAll * vec4(vW, 1.0); }`, `#version 300 es
precision highp float;
in vec2 vT; in vec3 vW; out vec4 oCol; uniform sampler2D uTex; uniform sampler2D uRamp; uniform vec2 uRange; uniform float uAlpha; uniform float uRgb;` + CUT + `
void main() {
  if (away(vW)) discard;
  vec4 v = texture(uTex, vT);
  if (uRgb > 0.5) { oCol = vec4(v.rgb, uAlpha); return; }
  if (v.r < -1.5) discard;                             // nothing there
  oCol = vec4(textureLod(uRamp, vec2((0.5 + 255.0 * clamp((v.r - uRange.x) / (uRange.y - uRange.x), 0.0, 1.0)) / 256.0, 0.5), 0.0).rgb, uAlpha);
}`],

  // THE SUM of the densities of the balls: each adds to each pixel its density amp ( 1 - r²/R² )^p at the point of the face that the pixel shows, or its integral
  // along the line of sight ( p = 1: a polynomial ), without what the cut takes away. No grid, no order
  sum: [POINT, `#version 300 es
precision highp float; precision highp int;
in vec3 vC; in float vR; in float vAmp; out vec4 oCol; uniform float uThrough; uniform float uPower;` + RAY + FACE + `
void main() {
  vec3 o, d; rayAt(gl_FragCoord.xy, o, d); float v;
  if (uThrough > 0.5) {
    vec3 oc = o - vC; float b = dot(d, oc), h2 = b * b - (dot(oc, oc) - vR * vR), lo, hi; int by; if (h2 <= 0.0) discard;
    float h = sqrt(h2); v = 4.0 / 3.0 * h * h2;        // in u = t + b, the density is ( h² - u² ) / R² on [ -h, h ]
    corner(o, d, lo, hi, by);
    if (lo < hi) { float a = clamp(lo + b, -h, h), e = clamp(hi + b, -h, h); v -= (h2 * e - e * e * e / 3.0) - (h2 * a - a * a * a / 3.0); }
    v = vAmp * v / (vR * vR);
  } else {
    float t; if (!onFace(o, d, t)) discard;
    vec3 q = o + t * d - vC; float w = 1.0 - dot(q, q) / (vR * vR); if (w <= 0.0) discard;
    v = vAmp * pow(w, uPower);
  }
  oCol = vec4(v, 0.0, 0.0, 1.0);
}`],

  // the outline of each ball over the sum: its circle on the face, or its silhouette
  rims: [POINT, `#version 300 es
precision highp float; precision highp int;
in vec3 vC; in float vR; out vec4 oCol; uniform float uThrough;` + RAY + FACE + `
void main() {
  vec3 o, d; rayAt(gl_FragCoord.xy, o, d); float far, depth;
  if (uThrough > 0.5) {
    vec3 oc = o - vC; float b = dot(d, oc), r2 = max(dot(oc, oc) - b * b, 0.0), lo, hi; int by;
    far = sqrt(r2); depth = -vC.z; if (far > vR) discard;
    corner(o, d, lo, hi, by); float h = sqrt(vR * vR - r2); if (lo <= -b - h && hi >= -b + h) discard;
  } else { float t; if (!onFace(o, d, t)) discard; vec3 q = o + t * d; far = length(q - vC); depth = -q.z; }
  float pixel = (uP[2][3] != 0.0 ? depth : 1.0) * 2.0 / (uP[1][1] * uSize.y), in_ = vR - far;
  if (in_ < 0.0 || in_ > 1.5 * pixel) discard;
  oCol = vec4(1.0, 1.0, 1.0, 0.4);
}`],

  // the sum and the volume, coloured, over the scene where the face is the first thing seen
  shown: [SCREEN, `#version 300 es
precision highp float; precision highp int; precision highp sampler3D;
out vec4 oCol; uniform sampler2D uSum; uniform sampler2D uRamp; uniform float uTop; uniform float uThrough; uniform float uDark;
uniform sampler3D uVolume; uniform float uUnit; uniform vec3 uVolumeLo; uniform vec3 uVolumeHi; uniform int uSource; uniform vec4 uLevels; uniform int uNbLevels;` + RAY + FACE + `
float volumeAt(vec3 w) {                               // 0 outside of its box
  vec3 t = (w - uVolumeLo) / (uVolumeHi - uVolumeLo);
  if (any(lessThan(t, vec3(0.0))) || any(greaterThan(t, vec3(1.0)))) return 0.0;
  float v = textureLod(uVolume, t.zyx, 0.0).r; return v < -1.5 ? 0.0 : v * uUnit;
}
float along(vec3 o, vec3 d, float a, float b, float h) {
  if (!(b > a)) return 0.0;
  int n = int(clamp(ceil((b - a) / h), 1.0, 1024.0)); float s = 0.0, k = (b - a) / float(n);
  for (int i = 0; i < n; i++) s += volumeAt(o + (a + (float(i) + 0.5) * k) * d);
  return s * k;
}
float volumeSeen(vec3 o, vec3 d) {
  mat3 back = transpose(mat3(uView)); vec3 ow = back * (o - uView[3].xyz), dw = back * d;
  if (uThrough < 0.5) { float t; return onFace(o, d, t) ? volumeAt(ow + t * dw) : 0.0; }
  vec3 i = (uVolumeLo - ow) / dw, j = (uVolumeHi - ow) / dw, m = min(i, j), M = max(i, j);
  float a = max(max(m.x, m.y), m.z), b = min(min(M.x, M.y), M.z), lo, hi; int by;
  if (uP[2][3] != 0.0) a = max(a, 0.0);
  if (!(b > a)) return 0.0;
  vec3 size = (uVolumeHi - uVolumeLo) / vec3(textureSize(uVolume, 0).zyx); float h = min(min(size.x, size.y), size.z);
  corner(o, d, lo, hi, by);
  return lo < hi ? along(ow, dw, a, min(b, lo), h) + along(ow, dw, max(a, hi), b, h) : along(ow, dw, a, b, h);
}
float onFaceOf(vec2 off) { vec3 o, d; float t; rayAt(gl_FragCoord.xy + off, o, d); return onFace(o, d, t) ? volumeAt(transpose(mat3(uView)) * (o + t * d - uView[3].xyz)) : -1e30; }
bool onLevel() {                                       // a level is between this pixel and the next ones
  float a = onFaceOf(vec2(0.0)), b = onFaceOf(vec2(1.5, 0.0)), c = onFaceOf(vec2(0.0, 1.5)); if (a < -1e29) return false;
  for (int i = 0; i < uNbLevels; i++) { float l = uLevels[i]; if ((b > -1e29 && (a - l) * (b - l) < 0.0) || (c > -1e29 && (a - l) * (c - l) < 0.0)) return true; }
  return false;
}
void main() {
  vec3 o, d; float t = 0.0; rayAt(gl_FragCoord.xy, o, d); bool face = uThrough < 0.5 && onFace(o, d, t);
  if (uThrough < 0.5) { if (!face) discard; gl_FragDepth = clamp(depthOf(o + t * d) - 3e-6, 0.0, 1.0); } else gl_FragDepth = 0.5;
  if (face && uNbLevels > 0 && onLevel()) { oCol = uDark > 0.5 ? vec4(0.55, 1.0, 0.75, 0.9) : vec4(0.0, 0.35, 0.2, 0.85); return; }
  float v = uSource == 1 ? 0.0 : texelFetch(uSum, ivec2(gl_FragCoord.xy), 0).r;
  if (uSource != 0) { float u = volumeSeen(o, d); v = uSource == 1 ? u : v - u; }
  float x = clamp(abs(v) / uTop, 0.0, 1.0);
  if (uSource == 2 ? x < 0.004 : v <= 0.0) discard;
  if (uSource == 2) { oCol = vec4(v > 0.0 ? (uDark > 0.5 ? vec3(1.0, 0.40, 0.30) : vec3(0.75, 0.10, 0.10)) : (uDark > 0.5 ? vec3(0.35, 0.60, 1.0) : vec3(0.08, 0.25, 0.75)), pow(x, 0.7)); return; }
  oCol = vec4(textureLod(uRamp, vec2((0.5 + 255.0 * (uDark > 0.5 ? x : 1.0 - 0.85 * x)) / 256.0, 0.5), 0.0).rgb, pow(x, 0.7));
}`],

  // RELIEF: each pixel is darkened by how far its neighbours stand in front of it ( eye-dome lighting ): silhouettes and steps come out, without any normal, which a lone
  // point does not have. CONTACT: and by how many of those around it, within uReach, stand in front ( ambient occlusion, from the depths alone )
  relief: [SCREEN, `#version 300 es
precision highp float; precision highp int;
uniform sampler2D uPicture; uniform sampler2D uDepths; uniform float uNear; uniform float uFar; uniform float uParallel; uniform float uRef; uniform float uRelief; uniform float uStep;
uniform float uContact; uniform float uReach; uniform float uPixels; uniform vec2 uSize; out vec4 oCol;
uniform mat4 uP; uniform mat4 uView; uniform highp sampler2DArrayShadow uSky; uniform vec3 uSkyTo[64]; uniform int uSkyNb; uniform vec4 uSkyBall;
float depth(ivec2 p) { float z = 2.0 * texelFetch(uDepths, p, 0).r - 1.0; return uParallel > 0.5 ? 0.5 * (uNear + uFar + z * (uFar - uNear)) : 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)); }
ivec2 near(ivec2 c, vec2 d) { return clamp(c + ivec2(round(d)), ivec2(0), ivec2(uSize) - 1); }
vec3 seen(ivec2 p) { float z = depth(p); vec2 q = ((vec2(p) + 0.5) / uSize * 2.0 - 1.0) / vec2(uP[0][0], uP[1][1]); return vec3(uParallel > 0.5 ? q : q * z, -z); }      // what this pixel shows, for the camera
vec3 along(ivec2 c, vec3 p, vec2 d) {                  // from a pixel to the next one, on the side where the surface goes on
  vec3 a = seen(near(c, d)) - p, b = p - seen(near(c, -d)); return a == vec3(0.0) ? b : b == vec3(0.0) || abs(a.z) < abs(b.z) ? a : b;
}
float lit(ivec2 c) {                                   // the part of the light from everywhere that reaches this pixel ( see 7_light )
  vec3 p = seen(c), n = normalize(cross(along(c, p, vec2(1.0, 0.0)), along(c, p, vec2(0.0, 1.0)))); mat3 turn = transpose(mat3(uView)); n = turn * n;
  vec3 q = (turn * (p - uView[3].xyz) - uSkyBall.xyz) / uSkyBall.w + 0.006 * n; float sum = 0.0, all_ = 1e-6;      // ( a little off the surface, more than a pixel of the depths )
  for (int i = 0; i < uSkyNb; i++) {
    vec3 to = uSkyTo[i]; float k = dot(n, to); if (k <= 0.0) continue;
    vec3 side = normalize(cross(abs(to.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), to)), up = cross(to, side);
    all_ += k; sum += k * texture(uSky, vec4(0.5 + 0.5 * dot(side, q), 0.5 + 0.5 * dot(up, q), float(i), 0.5 - 0.5 * dot(to, q)));
  }
  return sum / all_;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy); float z = depth(c), s = 0.0, shade, ref = uParallel > 0.5 ? uRef : z;      // ( in perspective, relative to the depth )
  for (int i = 0; i < 8; i++) { float a = 0.7853982 * float(i); s += max(0.0, z - depth(near(c, uStep * vec2(cos(a), sin(a))))) / ref; }
  shade = exp(-uRelief * s / 8.0);
  if (uContact > 0.0 && texelFetch(uDepths, c, 0).r < 0.99999) {
    float px = uReach * uPixels / (uParallel > 0.5 ? 1.0 : max(z, 1e-30)), sum = 0.0;
    for (int i = 0; i < 24; i++) {
      float t = (float(i) + 0.5) / 24.0, a = 2.3999632 * float(i), dz = z - depth(near(c, px * sqrt(t) * vec2(cos(a), sin(a))));
      sum += dz > 0.05 * uReach ? clamp(2.0 - dz / (2.0 * uReach), 0.0, 1.0) : 0.0;
    }
    shade *= 1.0 - uContact * sum / 24.0;
  }
  if (uSkyNb > 0 && texelFetch(uDepths, c, 0).r < 0.99999) shade *= 0.12 + 0.98 * lit(c);
  oCol = vec4(texelFetch(uPicture, c, 0).rgb * shade, 1.0);
}`],
};

// ── 4. card ──────────────────────────────────────────────────────────────────
//
// One WebGL context for all the scenes of the page ( a browser gives a few, and forgets the first ones ): it draws a picture, which is copied to the canvas
// of its window. What the states of the items take on the card is shared by the windows, and the oldest goes first when there is too much.

const ROOM = 900e6;                          // bytes of what is kept on the card

class Card {
  constructor() {
    this.canvas = document.createElement("canvas"); this.canvas.width = this.canvas.height = 16;
    const gl = this.gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("no WebGL 2");
    this.canFloat = !!gl.getExtension("EXT_color_buffer_float"); this.canBlend = !!gl.getExtension("EXT_float_blend");
    this.programs = {}; this.ramps = {}; this.targets = {}; this.kept = new Map(); this.bytes = 0; this.turn = 0;
    gl.bindVertexArray(gl.createVertexArray());                               // ( one for all: the attributes are said again for each thing drawn )
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.canvas.addEventListener("webglcontextlost", e => e.preventDefault());
    this.canvas.addEventListener("webglcontextrestored", () => { card = null; scenes.forEach(s => s.again()); });      // all of it is made again
  }

  room(w, h) { if (this.canvas.width < w || this.canvas.height < h) { this.canvas.width = Math.max(this.canvas.width, w); this.canvas.height = Math.max(this.canvas.height, h); } }

  // a program, ready, with these uniforms
  use(name, values) {
    const gl = this.gl, p = this.programs[name] ??= this.program(...PROGRAMS[name]);
    gl.useProgram(p.it);
    for (const k in values) {
      const u = p.uniforms[k], v = values[k];
      if (!u) continue;
      switch (u.type) {
        case gl.FLOAT: gl.uniform1f(u.at, v); break;
        case gl.FLOAT_VEC2: gl.uniform2fv(u.at, v); break;
        case gl.FLOAT_VEC3: gl.uniform3fv(u.at, v); break;
        case gl.FLOAT_VEC4: gl.uniform4fv(u.at, v); break;
        case gl.FLOAT_MAT4: gl.uniformMatrix4fv(u.at, false, v); break;
        case gl.INT: gl.uniform1i(u.at, v); break;
        default: gl.activeTexture(gl.TEXTURE0 + u.unit); gl.bindTexture(u.type === gl.SAMPLER_3D ? gl.TEXTURE_3D : u.type === gl.SAMPLER_2D_ARRAY_SHADOW ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D, v);
      }
    }
  }
  program(vertex, fragment) {
    const gl = this.gl, it = gl.createProgram();
    for (const [type, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const s = gl.createShader(type); gl.shaderSource(s, code); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(it, s);
    }
    gl.linkProgram(it); if (!gl.getProgramParameter(it, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(it));
    const uniforms = {}; let unit = 0; gl.useProgram(it);
    for (let i = 0; i < gl.getProgramParameter(it, gl.ACTIVE_UNIFORMS); i++) {
      const { name, type } = gl.getActiveUniform(it, i), u = uniforms[name.replace("[0]", "")] = { type, at: gl.getUniformLocation(it, name) };
      if (type === gl.SAMPLER_2D || type === gl.SAMPLER_3D || type === gl.SAMPLER_2D_ARRAY_SHADOW) gl.uniform1i(u.at, u.unit = unit++);
    }
    return { it, uniforms };
  }

  buffer(data) { const gl = this.gl, b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return { b, bytes: data.byteLength }; }
  // an attribute, from a buffer, or the same for all
  attribute(place, buffer, size, each = 0, bytes = false) {
    const gl = this.gl;
    if (!buffer || Array.isArray(buffer)) { gl.disableVertexAttribArray(place); gl.vertexAttrib4f(place, ...[...(buffer || []), 0, 0, 0, 0].slice(0, 4)); return; }
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer.b); gl.enableVertexAttribArray(place); gl.vertexAttribDivisor(place, each);
    gl.vertexAttribPointer(place, size, bytes ? gl.UNSIGNED_BYTE : gl.FLOAT, bytes, 0, 0);
  }

  // values on two or three dimensions, the last one the fastest; bytes, or half floats
  texture(a, type, shape, rgb = false) {
    const gl = this.gl, [d, h, w] = [1, 1, 1, ...shape.slice(0, rgb ? 2 : 3)].slice(-3), T = shape.length - rgb === 3 ? gl.TEXTURE_3D : gl.TEXTURE_2D, t = gl.createTexture(), [inside, outside, unit] = rgb ? [gl.RGB8, gl.RGB, gl.UNSIGNED_BYTE] : type === "u1" ? [gl.R8, gl.RED, gl.UNSIGNED_BYTE] : [gl.R16F, gl.RED, gl.HALF_FLOAT];
    const most = gl.getParameter(T === gl.TEXTURE_3D ? gl.MAX_3D_TEXTURE_SIZE : gl.MAX_TEXTURE_SIZE); if (Math.max(w, h, d) > most) throw new Error(`${shape.join(" × ")} values: this card takes ${most} in a direction`);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(T, t);
    if (T === gl.TEXTURE_3D) gl.texImage3D(T, 0, inside, w, h, d, 0, outside, unit, a); else gl.texImage2D(T, 0, inside, w, h, 0, outside, unit, a);
    const small = T === gl.TEXTURE_2D && (unit !== gl.HALF_FLOAT || this.canFloat);            // ( smaller copies, for when it is seen from far )
    if (small) gl.generateMipmap(T);
    gl.texParameteri(T, gl.TEXTURE_MIN_FILTER, small ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR); gl.texParameteri(T, gl.TEXTURE_MAG_FILTER, T === gl.TEXTURE_3D ? gl.LINEAR : gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(T, k, gl.CLAMP_TO_EDGE);
    return { t, bytes: a.byteLength * (small ? 4 / 3 : 1) };
  }
  ramp(name) {
    if (!this.ramps[name]) {
      const gl = this.gl, t = this.ramps[name] = gl.createTexture(), a = new Uint8Array(1024);
      for (let i = 0; i < 256; i++) a.set([...rampAt(name, i / 255).map(v => Math.round(255 * v)), 255], 4 * i);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, a);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    }
    return this.ramps[name];
  }
  // where a picture is drawn before it is finished: its colours, or sums of numbers; with its depths or not
  target(name, sums) {
    const gl = this.gl, w = this.canvas.width, h = this.canvas.height, old = this.targets[name];
    if (old && old.w === w && old.h === h) return old;
    if (old) { gl.deleteFramebuffer(old.f); gl.deleteTexture(old.colour); gl.deleteTexture(old.depths); }
    const texture = inside => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, inside, w, h); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST); return t; };
    const t = this.targets[name] = { f: gl.createFramebuffer(), w, h, colour: texture(sums ? (this.canBlend ? gl.R32F : gl.R16F) : gl.RGBA8), depths: sums ? null : texture(gl.DEPTH_COMPONENT24) };
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.colour, 0);
    if (t.depths) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t.depths, 0);
    return t;
  }

  // what was made from `key`: { bytes, free }, made again by `make` when `stamp` is another one; null while something it needs is on its way, and what was there
  // stays there until then
  keep(key, stamp, make) {
    let k = this.kept.get(key);
    if (!k || k.stamp !== stamp) {
      const made = make(); if (!made) return null;
      this.forget(key); k = { made, stamp }; this.bytes += made.bytes;
    }
    this.kept.delete(key); this.kept.set(key, k); k.turn = this.turn;
    return k.made;
  }
  still(key) { const k = key && this.kept.get(key); if (k) k.turn = this.turn; return k ? k.made : null; }
  grow(made, bytes) { made.bytes += bytes; this.bytes += bytes; }
  forget(key) { const k = this.kept.get(key); if (k) { this.kept.delete(key); this.bytes -= k.made.bytes; k.made.free(this.gl); } }
  clean() { for (const [key, k] of this.kept) { if (this.bytes < ROOM) return; if (k.turn < this.turn - 8) this.forget(key); } }
}
let card = null;
const scenes = new Set();

// ── 5. shapes ────────────────────────────────────────────────────────────────

const partsOf = state => state.set ? [state.set, ...state.added] : state.added;
const sized = (n, size, parts, T = Float32Array) => { const a = new T(n * size); let at = 0; for (const p of parts) { a.set(p, at); at += p.length; } return a; };

// the three directions that are seen, of positions of any dimension; `axes[k]` is -1 where there is none
function project(d, axes) {
  const [n, D] = [d.shape[0], d.shape[1] || 0];
  if (D === 3 && axes.join() === "0,1,2") return d.a;
  const p = new Float32Array(3 * n);
  for (let k = 0; k < 3; k++) { const a = axes[k]; if (a >= 0 && a < D) for (let i = 0; i < n; i++) p[3 * i + k] = d.a[i * D + a]; }
  return p;
}

// What is drawn together: n points, edges or corners of triangles, with the buffers of its attributes ( by place: [ buffer, size ] ), and which element each one belongs to
// ( `of`, null when they are the same ). The colours and the values of the elements are put on the card when they are asked for.
class Layer {
  constructor(made, n, each, of, buffers) { Object.assign(this, { made, n, each, of, buffers, columns: new Map() }); made.layers.push(this); }
  spread(a, size) {
    if (!this.of) return a;
    const r = new a.constructor(this.of.length * size);
    for (let i = 0; i < this.of.length; i++) for (let k = 0; k < size; k++) r[i * size + k] = a[this.of[i] * size + k];
    return r;
  }
  // ( undefined: there is none; null: on its way )
  column(key, size, values) {
    if (!this.columns.has(key)) { const a = values(); if (!a) return a; const b = card.buffer(this.spread(a, size)); this.columns.set(key, b); card.grow(this.made, b.bytes); }
    return this.columns.get(key);
  }
  colours() { return this.column(this.made.view.theme, 4, () => this.made.colours()); }
  values(field) { return this.column("=" + field, 1, () => this.made.values(field)); }
  middles() { return this.column(" middles", 3, () => this.made.middles); }
}

// What was made of one state of an item: its layers, the box it fills, and what its elements say.
class Made {
  constructor(view, parts, counts) { Object.assign(this, { view, parts, counts, n: counts.reduce((a, b) => a + b, 0), layers: [], bytes: 0, box: new Box(), read: new Map(), own: {} }); }
  layer(n, each, of, arrays) {
    const buffers = {};
    for (const place in arrays) { const [a, size] = arrays[place], b = card.buffer(a); buffers[place] = [b, size]; this.bytes += b.bytes; }
    return new Layer(this, n, each, of, buffers);
  }
  free(gl) { for (const l of this.layers) { for (const place in l.buffers) gl.deleteBuffer(l.buffers[place][0].b); for (const c of l.columns.values()) gl.deleteBuffer(c.b); } }

  colours() {
    if (!this.parts.some(p => p.color)) return undefined;
    const { theme } = this.view; if (this.own[theme]) return this.own[theme];
    const all = this.parts.map(p => p.color ? this.view.array(theme === "dark" && p.dark || p.color) : 0); if (all.includes(null)) return null;
    return this.own[theme] = sized(this.n, 4, all.map((c, i) => c ? c.a : new Uint8Array(4 * this.counts[i]).fill(255)), Uint8Array);
  }
  // the values of a field, one per element, NONE where there is none
  values(field) {
    if (!this.parts.some(p => p.fields && field in p.fields)) return undefined;
    if (!this.read.has(field)) {
      const all = this.parts.map(p => p.fields && field in p.fields ? this.view.array(p.fields[field]) : 0); if (all.includes(null)) return null;
      const a = sized(this.n, 1, all.map((c, i) => c ? reals(c) : new Float32Array(this.counts[i]).fill(NONE)));
      for (let i = 0; i < a.length; i++) if (!isFinite(a[i])) a[i] = NONE;
      this.read.set(field, a);
    }
    return this.read.get(field);
  }
  range(field) { return joinRanges(this.parts.map(p => p.range && p.range[field])); }
}
const joinRanges = all => { const r = all.filter(Boolean); return r.length ? [Math.min(...r.map(v => v[0])), Math.max(...r.map(v => v[1]))] : null; };

// real numbers on two bytes
function half(v) { const s = v >> 15 ? -1 : 1, e = v >> 10 & 31, f = v & 1023; return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15); }
const reals = d => d.type === "f2" ? Float32Array.from(d.a, half) : d.a;

// the arrays `names` of every part, as they are or null where a part has none; null when one is on its way
function arraysOf(view, parts, names) {
  const got = parts.map(p => names.map(n => p[n] === undefined || typeof p[n] === "number" ? null : [view.array(p[n])]));
  return got.flat().some(a => a && !a[0]) ? null : got.map(g => g.map(a => a && a[0]));
}

const MAKERS = {
  cloud(view, item, parts, sight) {
    const got = arraysOf(view, parts, ["position", "radius", "matrix"]); if (!got) return null;
    const m = new Made(view, parts, got.map(([p]) => p.shape[0])), n = m.n;
    m.positions = sized(n, 3, got.map(([p]) => project(p, sight.axes)));
    m.radii = parts.some(p => p.radius !== undefined) ? sized(n, 1, got.map(([p, r], i) => r ? reals(r) : new Float32Array(p.shape[0]).fill(parts[i].radius || 0))) : null;
    const matrix = got.some(g => g[2]) && sight.flat ? sized(n, 4, got.map(([p, , a]) => a ? a.a : new Float32Array(4 * p.shape[0]))) : null;
    for (let i = 0; i < n; i++) {
      const x = m.positions[3 * i], y = m.positions[3 * i + 1], z = m.positions[3 * i + 2], r = m.radii ? m.radii[i] : 0;
      if (isFinite(x + y + z)) m.box.add([x - r, y - r, z - r], [x + r, y + r, z + r]); else if (m.radii) m.radii[i] = 0;
    }
    m.typical = m.radii && n ? Float32Array.from(m.radii).sort()[n >> 1] : 0;
    m.points = m.layer(n, 1, null, { 0: [m.positions, 3], ...(m.radii ? { 2: [m.radii, 1] } : {}), ...(matrix ? { 5: [matrix, 4] } : {}) });
    return m;
  },

  edges(view, item, parts, sight) {
    const got = arraysOf(view, parts, ["position", "edge"]); if (!got) return null;
    const m = new Made(view, parts, got.map(([, e]) => e.a.length / 2)), a = [], b = [];
    got.forEach(([p, e]) => { const q = project(p, sight.axes), [x, y] = ends(q, e.a, m.box); a.push(x); b.push(y); });
    const l = lines(m, null, sized(m.n, 3, a), sized(m.n, 3, b)); m.middles = l.a.map((v, i) => (v + l.b[i]) / 2);
    return m;
  },

  faces(view, item, parts, sight) {
    const got = arraysOf(view, parts, ["position", "corner", "start"]); if (!got) return null;
    const m = new Made(view, parts, got.map(([, , s]) => Math.max(0, s.a.length - 1))), t = new Triangles(m.box), a = [], b = [], of = []; let first = 0; m.middles = new Float32Array(3 * m.n);
    got.forEach(([p, c, s], k) => {
      const q = project(p, sight.axes), at = i => [q[3 * i], q[3 * i + 1], q[3 * i + 2]], sides = new Set(), nb = q.length / 3;
      for (let f = 0; f < m.counts[k]; f++) {
        const i0 = s.a[f], i1 = s.a[f + 1]; m.middles.set(middleOf(Array.from(c.a.subarray(i0, i1), at)), 3 * (first + f));
        for (let i = i0 + 1; i + 1 < i1; i++) t.add(at(c.a[i0]), at(c.a[i]), at(c.a[i + 1]), first + f);
        if (item.options.edges) for (let i = i0; i < i1; i++) {                                   // ( once each )
          const u = c.a[i], v = c.a[i + 1 < i1 ? i + 1 : i0], key = Math.min(u, v) * nb + Math.max(u, v); if (sides.has(key)) continue;
          sides.add(key); a.push(...at(u)); b.push(...at(v)); of.push(first + f);
        }
      }
      first += m.counts[k];
    });
    t.into(m); if (a.length) lines(m, Int32Array.from(of), Float32Array.from(a), Float32Array.from(b)).contour = true;
    return m;
  },

  cells(view, item, parts, sight) {
    const got = arraysOf(view, parts, ["direction", "offset", "start"]); if (!got) return null;
    const m = new Made(view, parts, got.map(([, , s]) => Math.max(0, s.a.length - 1))), t = new Triangles(m.box), a = [], b = [], of = [], around = sight.box.wider(.05); let first = 0; m.middles = new Float32Array(3 * m.n);
    got.forEach(([d, o, s], k) => {
      for (let c = 0; c < m.counts[k]; c++) {
        const planes = slice(d, o.a, s.a[c], s.a[c + 1], sight), solid = planes && (sight.axes[2] < 0 ? polygon(planes, around) : polyhedron(planes, around)); if (!solid) continue;
        m.middles.set(middleOf(solid.corners), 3 * (first + c));
        for (const f of solid.faces) for (let i = 1; i + 1 < f.length; i++) t.add(solid.corners[f[0]], solid.corners[f[i]], solid.corners[f[i + 1]], first + c);
        if (!item.options.bare) for (const [u, v] of solid.edges) { a.push(...solid.corners[u]); b.push(...solid.corners[v]); of.push(first + c); }
      }
      first += m.counts[k];
    });
    t.into(m); if (a.length) lines(m, Int32Array.from(of), Float32Array.from(a), Float32Array.from(b)).contour = true;
    return m;
  },
};

function ends(q, e, box) {
  const n = e.length / 2, a = new Float32Array(3 * n), b = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) { a[3 * i + k] = q[3 * e[2 * i] + k]; b[3 * i + k] = q[3 * e[2 * i + 1] + k]; }
    let ok = true; for (let k = 0; k < 3; k++) if (!isFinite(a[3 * i + k] + b[3 * i + k])) ok = false;
    if (ok) box.add(a.subarray(3 * i, 3 * i + 3)).add(b.subarray(3 * i, 3 * i + 3)); else { a.fill(0, 3 * i, 3 * i + 3); b.fill(0, 3 * i, 3 * i + 3); }      // ( a line interrupted )
  }
  return [a, b];
}
const middleOf = corners => corners.reduce((s, p) => plus(s, p, 1 / corners.length), [0, 0, 0]);
function lines(m, of, a, b) { const l = m.lines = m.layer(a.length / 3, 1, of, { 0: [a, 3], 1: [b, 3] }); l.a = a; l.b = b; return l; }

class Triangles {                            // each with its own corners: the light is that of a flat face
  constructor(box) { this.box = box; this.p = []; this.n = []; this.of = []; }
  add(a, b, c, element) {
    const n = cross(plus(b, a, -1), plus(c, a, -1)), l = Math.hypot(...n); if (!isFinite(l)) return;
    const u = l > 0 ? [n[0] / l, n[1] / l, n[2] / l] : [0, 0, 1];
    this.p.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]); this.n.push(...u, ...u, ...u); this.of.push(element, element, element); this.box.add(a).add(b).add(c);
  }
  into(m) { if (!this.of.length) return; const p = Float32Array.from(this.p); m.faces = m.layer(this.of.length, 0, Int32Array.from(this.of), { 0: [p, 3], 1: [Float32Array.from(this.n), 3] }); m.faces.p = p; }
}

// ── what is shown, as plain arrays, for another program: { scene, camera, stamp: what it depends on, but for the camera }. A cut that takes whole elements is done here
function solidsOf(s, cameraOnly) {
  const c = s.camera, camera = { eye: c.eye, right: c.right, up: c.up, front: c.front, parallel: c.parallel, half: c.half, opening: OPENING }; if (cameraOnly) return { camera };
  const { look, cut } = s, entire = cut.on && cut.entire, pixel = c.pixel(c.far), a = (array, ...shape) => ({ array, shape }), scene = { faces: [], balls: [], edges: [], cut: cut.on && !entire ? { at: cut.at.slice(), side: cut.side } : null, background: s.background.slice(0, 3), radius: s.box.radius };
  const gone = (made, e) => { const middles = made.middles || made.positions; if (!middles) return false; for (let k = 0; k < 3; k++) if (!((middles[3 * e + k] - cut.at[k]) * cut.side[k] > 0)) return false; return true; };
  for (const t of s.things) {
    const { made } = t; if (!made.parts) continue;
    const own = made.colours(), value = s.field && made.values(s.field), colour = e => { const v = value ? value[e] : NONE, rgb = v > NONE / 2 ? rampAt(s.ramp, (v - s.range[0]) / (s.range[1] - s.range[0])) : own ? [0, 1, 2].map(k => own[4 * e + k] / 255) : t.colour.slice(0, 3); return [...rgb, t.colour[3] * (own && !(v > NONE / 2) ? own[4 * e + 3] / 255 : 1)]; };
    const left = (n, of) => { const l = []; for (let i = 0; i < n; i++) if (!entire || !gone(made, of(i))) l.push(i); return l; };
    const taken = (from, size, l) => { const r = new Float32Array(size * l.length); l.forEach((i, j) => r.set(from.subarray(size * i, size * i + size), size * j)); return a(r, ...(size === 1 ? [l.length] : size === 9 ? [3 * l.length, 3] : [l.length, size])); };
    const coloured = (l, of, more = c => c) => { const r = new Float32Array(4 * l.length); l.forEach((i, j) => r.set(more(colour(of(i))), 4 * j)); return a(r, l.length, 4); };
    if (made.faces) { const { p, of } = made.faces, e = i => of[3 * i], l = left(p.length / 9, e); if (l.length) scene.faces.push({ corners: taken(p, 9, l), colours: coloured(l, e, c => [...c.slice(0, 3), c[3] * look.opacity]) }); }
    if (made.positions) { const e = i => i, l = left(made.n, e), dot = look.dot * pixel, r = Float32Array.from(l, i => (made.radii && made.radii[i] || dot) * look.size); if (l.length) scene.balls.push({ centres: taken(made.positions, 3, l), radii: a(r, l.length), colours: coloured(l, e) }); }
    if (made.lines && !(made.lines.contour && look.hidden === "none")) {
      const { a: from, b: to, of, contour } = made.lines, e = i => of ? of[i] : i, l = left(from.length / 3, e), ink = s.dark ? s.background : [0, 0, 0];
      if (l.length) scene.edges.push({ from: taken(from, 3, l), to: taken(to, 3, l), width: (t.item.options.width || 1.6) * pixel, colours: coloured(l, e, c => contour ? [...c.slice(0, 3).map((v, k) => .35 * v + .65 * ink[k]), 1] : c) });
    }
  }
  return { scene, camera, stamp: [...s.things.map(t => t.made), JSON.stringify([cut, look, s.field, s.range, s.ramp, s.background, s.things.map(t => t.colour), scene.edges.length || s.things.some(t => t.made.positions && !t.made.radii) ? pixel.toPrecision(2) : 0])] };
}

// ── the cells, from what bounds them
// { x: dir · x <= off } seen in the subspace of the three directions, the other coordinates being those of `sight.slice`: again half-spaces. null: it does not go there
function slice(d, off, first, last, sight) {
  const D = d.shape[1], out = [];
  for (let i = first; i < last; i++) {
    const n = sight.axes.map(a => a >= 0 && a < D ? d.a[i * D + a] : 0); let o = off[i];
    for (let k = 0; k < D; k++) if (!sight.axes.includes(k)) o -= d.a[i * D + k] * (sight.slice[k] || 0);
    const l = Math.hypot(...n);
    if (l < 1e-12) { if (o < -1e-9) return null; continue; }
    out.push([n[0] / l, n[1] / l, n[2] / l, o / l]);
  }
  return out;
}

// A convex polyhedron, from the box around the scene cut by one plane after the other: each face is a list of corners in order, and the plane that carries it. What the box
// closes is not a part of the cell: the edges it makes are not given
function polyhedron(planes, box) {
  const c = box.corners, eps = 1e-6 * box.radius;
  let faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]].map(f => ({ ours: false, p: f.map(i => c[i]) }));
  for (const [x, y, z, o] of planes) {
    const height = p => x * p[0] + y * p[1] + z * p[2] - o, made = [], kept = []; let cut = false;
    for (const f of faces) {
      const h = f.p.map(height);
      if (h.every(v => v <= eps)) { kept.push(f); continue; }
      cut = true; const p = [];
      for (let i = 0; i < h.length; i++) {
        const j = (i + 1) % h.length, a = f.p[i], b = f.p[j];
        if (h[i] <= eps) { p.push(a); if (h[i] >= -eps) made.push(a); }
        if ((h[i] < -eps && h[j] > eps) || (h[i] > eps && h[j] < -eps)) { const q = plus(a, plus(b, a, -1), h[i] / (h[i] - h[j])); p.push(q); made.push(q); }
      }
      if (p.length > 2) kept.push({ ours: f.ours, p });
    }
    if (!cut) continue;
    if (!kept.length) return null;
    const q = distinct(made, 4 * eps); faces = kept;
    if (q.length > 2) {
      const n = [x, y, z], m = q.reduce((s, p) => plus(s, p, 1 / q.length), [0, 0, 0]), u = unit(across(Math.abs(x) < .9 ? [1, 0, 0] : [0, 1, 0], n)), v = cross(n, u), angle = p => Math.atan2(dot(plus(p, m, -1), v), dot(plus(p, m, -1), u));
      faces.push({ ours: true, p: q.map(p => [angle(p), p]).sort((s, t) => s[0] - t[0]).map(s => s[1]) });
    }
  }
  return joined(faces, 4 * eps);
}
function polygon(planes, box) {
  let p = [[box.lo[0], box.lo[1], 0], [box.hi[0], box.lo[1], 0], [box.hi[0], box.hi[1], 0], [box.lo[0], box.hi[1], 0]], ours = [false, false, false, false];      // ours[ i ]: the side from p[ i ] to the next one
  for (const [x, y, , o] of planes) {
    const h = p.map(q => x * q[0] + y * q[1] - o), q = [], side = [];
    for (let i = 0; i < p.length; i++) {
      const j = (i + 1) % p.length, cross = () => plus(p[i], plus(p[j], p[i], -1), h[i] / (h[i] - h[j]));
      if (h[i] <= 0) { q.push(p[i]); side.push(ours[i]); if (h[j] > 0) { q.push(cross()); side.push(true); } }
      else if (h[j] <= 0) { q.push(cross()); side.push(ours[i]); }
    }
    p = q; ours = side; if (p.length < 3) return null;
  }
  return { corners: p, faces: [p.map((_, i) => i)], edges: p.map((_, i) => [i, (i + 1) % p.length]).filter((_, i) => ours[i]) };
}
const distinct = (points, eps) => { const out = []; for (const p of points) if (!out.some(q => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) < eps)) out.push(p); return out; };
function joined(faces, eps) {                // the corners once each, and the edges that are between two faces of the cell
  const corners = [], index = p => { const i = corners.findIndex(q => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) < eps); return i < 0 ? corners.push(p) - 1 : i; }, sides = new Map(), out = [];
  for (const f of faces) {
    const g = f.p.map(index).filter((v, i, a) => v !== a[(i + 1) % a.length]); if (g.length < 3) continue;
    out.push(g);
    g.forEach((u, i) => { const v = g[(i + 1) % g.length], key = u < v ? `${u},${v}` : `${v},${u}`, s = sides.get(key); sides.set(key, { e: [u, v], ours: f.ours && (!s || s.ours) }); });
  }
  return out.length < 4 ? null : { corners, faces: out, edges: [...sides.values()].filter(s => s.ours).map(s => s.e) };
}

// ── 6. pictures ──────────────────────────────────────────────────────────────

const RAMPS = {
  grey: [[0, 0, 0], [1, 1, 1]],
  viridis: [[.267, .005, .329], [.283, .141, .458], [.254, .265, .530], [.207, .372, .553], [.164, .471, .558], [.128, .567, .551], [.135, .659, .518], [.267, .749, .441], [.478, .821, .318], [.741, .873, .150], [.993, .906, .144]],
  inferno: [[0, 0, .016], [.259, .039, .408], [.576, .149, .404], [.867, .318, .227], [.988, .647, .039], [.988, 1, .643]],
  coolwarm: [[.230, .299, .754], [.552, .690, .996], [.865, .865, .865], [.958, .604, .482], [.706, .016, .150]],
};
// the values carried by balls, faces and cells: the part of viridis that stands out from the background, whose other end would be lost in it once shaded
RAMPS.onDark = RAMPS.viridis.slice(3); RAMPS.onLight = RAMPS.viridis.slice(0, 9);
function rampAt(name, t) { const r = RAMPS[name], x = Math.max(0, Math.min(1, t)) * (r.length - 1), i = Math.min(r.length - 2, Math.floor(x)); return r[i].map((v, k) => v + (x - i) * (r[i + 1][k] - v)); }
const rampStyle = name => `linear-gradient(90deg,${RAMPS[name].map(c => `rgb(${c.map(v => Math.round(255 * v)).join()})`).join()})`;

// a colour of CSS, as four numbers between 0 and 1: said to an element of the page, which knows its variables and its theme, then drawn on a pixel
const sample = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
function colourOf(css, place) {
  const e = document.createElement("i"); e.style.color = "#888"; e.style.color = css; place.append(e); const said = getComputedStyle(e).color; e.remove();
  sample.clearRect(0, 0, 1, 1); sample.fillStyle = said; sample.fillRect(0, 0, 1, 1);
  return [...sample.getImageData(0, 0, 1, 1).data].map(v => v / 255);
}

const shapeOf = values => { if (!Array.isArray(values)) return values.shape; const s = []; for (let v = values; Array.isArray(v); v = v[0]) s.push(v.length); return s; };

// the box a grid fills: said by the item, or one unit per value
function boxOf(item, set, volume) {
  const shape = shapeOf(set.values), [lo, hi] = item.options.corners || [[0, 0, 0], volume ? shape : shape.slice(0, 2)];
  return new Box().add([0, 1, 2].map(k => lo[k] ?? 0), [0, 1, 2].map(k => hi[k] ?? 0));
}

function pictureOf(view, item, set) {
  const d = view.array(set.values); if (!d) return null;
  const rgb = item.kind === "image" && d.shape.length === 3, shape = d.shape.length === 2 && item.kind === "volume" ? [...d.shape, 1] : d.shape, box = boxOf(item, set, item.kind === "volume");
  const listed = d.type === "f8", type = !listed ? d.type : rgb ? "u1" : "f2", a = !listed ? d.a : rgb ? Uint8Array.from(d.a) : Uint16Array.from(d.a, v => toHalf(v === v ? v : -2));      // ( a few values, said in the journal itself )
  const { t, bytes } = card.texture(a, type, shape, rgb), unit = (set.unit || 1) * (type === "u1" ? 255 : 1);               // ( a byte is read between 0 and 1 )
  const m = { box, bytes, texture: t, unit, rgb, shape, range: set.range, through: set.through, free: gl => gl.deleteTexture(t) };
  m.value = (...at) => { const i = at.reduce((s, v, k) => s * shape[k] + v, 0), v = type === "u1" ? a[i] : half(a[i]); return type !== "u1" && v < -1.5 ? NaN : v * (set.unit || 1); };
  if (item.kind === "image") {                // its two directions, in order; the third one is where it stands
    const size = box.hi.map((v, k) => v - box.lo[k]), flat = size[2] === 0 ? 2 : size[1] === 0 ? 1 : size[0] === 0 ? 0 : 2, [i, j] = [0, 1, 2].filter(k => k !== flat), side = k => [0, 1, 2].map(q => q === k ? size[k] : 0);
    Object.assign(m, { o: [...box.lo], u: side(i), v: side(j), axes: [i, j, flat] });
  }
  return m;
}
const floats = new Float32Array(1), words = new Uint32Array(floats.buffer);
function toHalf(v) {
  floats[0] = v; const w = words[0], s = w >> 16 & 0x8000, e = (w >> 23 & 255) - 112, f = w & 0x7fffff;
  return e >= 31 ? s | 0x7c00 : e > 0 ? (s | e << 10 | f >> 13) + (f >> 12 & 1) : e < -10 ? s : s | (f | 0x800000) >> 14 - e;
}

// ── 7. light ─────────────────────────────────────────────────────────────────
//
// Ambient occlusion: how much of a light that comes from everywhere reaches each point. The scene is drawn from SKY directions, spread over the sphere, for its depths
// alone; a point that is seen on the screen is then lit by the directions from which nothing hides it. These depths do not depend on where one looks from: they are made
// once for a state, a few directions for each picture, so that nothing waits for them. Any first ones of the directions are spread too: the light is right at once, then smoother.

const SKY = 64, SKY_SIDE = 512, SKY_EACH = 12;

const SKY_TO = Array.from({ length: SKY }, (_, i) => { const z = 1 - 2 * ((.5 + i * .7548776662) % 1), a = 2 * Math.PI * ((.5 + i * .569840291) % 1), r = Math.sqrt(1 - z * z); return [r * Math.cos(a), r * Math.sin(a), z]; });

class Light {
  constructor() {
    const { gl } = card, T = gl.TEXTURE_2D_ARRAY; this.depths = gl.createTexture(); this.f = gl.createFramebuffer(); this.bytes = 2 * SKY * SKY_SIDE ** 2; this.start("", [], null);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(T, this.depths); gl.texStorage3D(T, 1, gl.DEPTH_COMPONENT16, SKY_SIDE, SKY_SIDE, SKY);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]]) gl.texParameteri(T, k, v);
  }
  start(key, mades, box) { Object.assign(this, { key, mades, box, done: 0 }); }
  free(gl) { gl.deleteTexture(this.depths); gl.deleteFramebuffer(this.f); }

  // `nb` more directions: `draw( sight )` draws what stops the light, seen so
  more(nb, cut, draw) {
    const { gl } = card, half = SKY_SIDE / 2, end = Math.min(SKY, this.done + nb); if (this.done === end) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.f); gl.drawBuffers([gl.NONE]); gl.viewport(0, 0, SKY_SIDE, SKY_SIDE); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    for (; this.done < end; this.done++) {
      const m = sightFrom(SKY_TO[this.done], this.box);
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, this.depths, 0, this.done); gl.clear(gl.DEPTH_BUFFER_BIT);
      draw({ uAll: m.all, uView: m.view, uP: m.P, uPixels: half / this.box.radius, uParallel: 1, uHalf: [half, half], uSize: [SKY_SIDE, SKY_SIDE], uCutP: cutPlanes(cut, m.view) });
    }
  }
}

// the box seen from far in the direction `to`, which fills the picture; its axes are those of `lit` in the program
function sightFrom(to, box) {
  const c = box.centre, side = unit(cross(Math.abs(to[2]) < .9 ? [0, 0, 1] : [1, 0, 0], to)), up = cross(to, side), k = 1 / box.radius;
  const view = new Float32Array([side[0], up[0], to[0], 0, side[1], up[1], to[1], 0, side[2], up[2], to[2], 0, -dot(side, c), -dot(up, c), -dot(to, c), 1]), P = new Float32Array([k, 0, 0, 0, 0, k, 0, 0, 0, 0, -k, 0, 0, 0, 0, 1]);
  return { view, P, all: product(P, view) };
}

// the light of a scene `s`, made again when what stops it changed; `draw` as above
function lightOf(s, box, cut, draw) {
  const mades = s.things.map(t => t.made), key = [s.look.size, s.look.opacity, cut && [s.cut.entire, s.cut.at, s.cut.side].join()].join("|"), light = card.keep(s, "", () => new Light());
  if (light.key !== key || light.mades.length !== mades.length || light.mades.some((m, i) => m !== mades[i])) light.start(key, mades, box.wider(.01));
  light.more(s.fully ? SKY : SKY_EACH, cut ? s.cut : null, draw);
  if (light.done < SKY) s.later();
  return light;
}

// ── 8. paint ─────────────────────────────────────────────────────────────────
//
// One picture of a scene `s`: what it shows ( s.things: { item, made, next, colour } ), from where ( s.camera ), and how ( s.look ). It is left in the canvas of the card, from its
// lower left corner, w × h pixels.

// the radius of what has none, in pixels: 3, less in the plane when they are many for the room there is, so that a dense cloud still shows its dots
function dotRadius({ things, flat, look, ratio }, w, h) {
  const nb = flat ? things.reduce((nb, t) => nb + (t.item.kind === "cloud" && !t.made.radii ? t.made.n : 0), 0) : 0;
  return ratio * Math.max(look.least, Math.min(look.dot, .08 * Math.sqrt(w * h / Math.max(1, nb)) / ratio));
}

// the three planes of the corner taken away, for a camera
function cutPlanes(cut, view) {
  return cut ? [0, 1, 2].flatMap(k => { const n = [0, 1, 2].map(r => cut.side[k] * view[4 * k + r]), q = [0, 1, 2].map(r => view[r] * cut.at[0] + view[4 + r] * cut.at[1] + view[8 + r] * cut.at[2] + view[12 + r]); return [...n, dot(n, q)]; }) : new Array(12).fill(0);
}

function paint(s, w, h) {
  const { gl } = card, { camera, things, look, flat } = s, box = things.reduce((b, t) => b.join(t.made.box), new Box().join(s.box));
  if (box.empty) box.add([-1, -1, flat ? 0 : -1], [1, 1, flat ? 0 : 1]);
  const m = camera.matrices(box), cut = !flat && s.cut.on, pixels = camera.parallel ? h / 2 / camera.half : h / 2 / Math.tan(OPENING / 2), of = kind => things.filter(t => t.item.kind === kind);
  const entire = cut && s.cut.entire;         // ( the cut takes whole elements: a ball is there or not, then nothing cuts it )
  const size = [w, h], all = { uAll: m.all, uView: m.view, uP: m.P, uPixels: pixels, uParallel: +camera.parallel, uHalf: [w / 2, h / 2], uSize: size, uDepth: m.depth, uCut: +cut, uCutS: s.cut.side, uCutC: s.cut.at, uCutP: cutPlanes(cut && s.cut, m.view), uEntire: +entire,
    uBall: +!flat, uFlat: +flat, uBoxLo: flat ? [-1e30, -1e30, -1e30] : s.box.lo, uBoxHi: flat ? [1e30, 1e30, 1e30] : s.box.hi, uScale: look.size, uDot: dotRadius(s, w, h) * look.size, uMix: 0, uGrow: 0, uByDepth: 0, uAlpha: 1, uDash: 0 };
  const sums = sumOf(s, cut), shaded = !flat && (look.relief || look.contact || look.occlusion) && !sums, last = shaded ? card.target("picture").f : null;

  // what stops the light: the faces one does not see through, and the balls
  const light = shaded && look.occlusion ? lightOf(s, box, cut, sight => {
    for (const t of things) for (const l of [t.made.faces, t.made.radii && t.made.points]) {
      if (!l || l === t.made.faces && t.colour[3] * look.opacity < .5) continue;
      for (const p of [0, 1, 2, 3, 4, 5]) card.attribute(p, ...(p !== 1 && l.buffers[p] || [null]), l.each); if (entire) card.attribute(7, l.middles() || null, 3, l.each);
      const ball = l === t.made.points; card.use(ball ? "points" : "faces", { ...all, ...sight, uCut: +(cut && !(ball && entire)), uPaint: 0, uCol: [1, 1, 1, 1] });
      if (ball) gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, l.n); else gl.drawArrays(gl.TRIANGLES, 0, l.n);
    }
  }) : null;

  gl.bindFramebuffer(gl.FRAMEBUFFER, last); gl.viewport(0, 0, w, h); gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, w, h);
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(...s.background.slice(0, 3), 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  // the attributes of a layer, and the uniforms its colours ask for
  const dress = (layer, thing) => {
    for (const p of [0, 1, 2, 5]) if (layer.buffers[p]) card.attribute(p, ...layer.buffers[p], layer.each); else if (p) card.attribute(p, null);
    if (entire) card.attribute(7, layer.middles() || null, 3, layer.each);
    const own = layer.colours(), value = s.field && layer.values(s.field);
    card.attribute(3, own || null, 4, layer.each, true); card.attribute(4, value || [NONE], 1, layer.each);
    return { uPaint: (own ? 1 : 0) + (value ? 2 : 0), uCol: thing.colour, uRamp: card.ramp(s.ramp), uRange: s.range || [0, 1] };
  };

  // images: in the plane, under all the rest
  if (flat) { gl.disable(gl.DEPTH_TEST); gl.depthMask(false); }
  for (const t of of("image")) {
    const r = s.rangeOf(t), u = t.made.unit;
    card.use("image", { ...all, uO: t.made.o, uU: t.made.u, uV: t.made.v, uTex: t.made.texture, uRgb: +t.made.rgb, uRamp: card.ramp(s.mapOf(t)), uRange: [r[0] / u, r[1] / u], uAlpha: t.item.options.opacity ?? 1 });
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  gl.enable(gl.DEPTH_TEST); gl.depthMask(true);

  // faces: first their depths alone, which is what hides the edges and the faces behind, even when they let the light through
  const solids = things.filter(t => t.made.faces);
  gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
  for (const depths of [true, false]) {
    gl.colorMask(!depths, !depths, !depths, !depths); gl.depthMask(depths);
    for (const t of solids) {
      const own = dress(t.made.faces, t); own.uCol = [...own.uCol.slice(0, 3), own.uCol[3] * look.opacity];
      card.use("faces", { ...all, ...own }); gl.drawArrays(gl.TRIANGLES, 0, t.made.faces.n);
    }
  }
  gl.disable(gl.POLYGON_OFFSET_FILL); gl.depthMask(true);

  // clouds; those that are summed are not drawn. In the plane, discs are surfaces, under the edges, and dots are marks, over them
  const points = (t, more = {}) => {
    const l = t.made.points, own = dress(l, t), next = s.phase > 0 && t.next && t.next !== t.made && t.next.n === t.made.n ? t.next.points : null;
    if (next) card.attribute(1, ...next.buffers[0], 1);
    return { ...all, ...own, uMix: next ? s.phase : 0, uByDepth: +(!flat && look.byDepth && !(own.uPaint & 2)), uCut: +(cut && !entire), ...more };
  };
  const under = t => flat && !!t.made.radii, clouds = when => {
    for (const t of of("cloud")) if (when(t) && !(sums && sums.clouds.includes(t))) { card.use("points", points(t)); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, t.made.n); }
  };
  clouds(under);

  // edges; the hidden ones pale, by a first pass that no depth stops
  for (const t of things.filter(t => t.made.lines)) {
    const l = t.made.lines, own = dress(l, t), width = (t.item.options.width || 1.6) * s.ratio, dash = t.item.options.dashed ? 9 * s.ratio : 0;
    own.uTint = l.contour ? [...s.dark ? s.background.slice(0, 3) : [0, 0, 0], .65] : [0, 0, 0, 0];
    const hidden = l.contour || solids.length ? look.hidden : "removed"; if (hidden === "none" && l.contour) continue;
    gl.depthMask(false);
    if (hidden === "ghost" || hidden === "all") {
      gl.disable(gl.DEPTH_TEST); card.use("edges", { ...all, ...own, uWidth: width, uDash: dash, uAlpha: hidden === "all" ? 1 : .22 }); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, l.n); gl.enable(gl.DEPTH_TEST);
    }
    if (hidden !== "all") { card.use("edges", { ...all, ...own, uWidth: width, uDash: dash, uAlpha: 1 }); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, l.n); }
    gl.depthMask(true);
  }

  clouds(t => !under(t));

  if (sums) {
    const sliced = { uCut: +cut, uEntire: 0 }, through = +sums.through, into = card.target("sums", true), balls = sums.source === 1 ? [] : sums.clouds, v = sums.volume && sums.volume.made;
    const amp = t => { const d = t.item.options.density, a = typeof d === "string" ? t.made.points.values(d) : [d ?? 1]; card.attribute(6, a || [0], 1, 1); };
    gl.bindFramebuffer(gl.FRAMEBUFFER, into.f); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.DEPTH_TEST); gl.blendFunc(gl.ONE, gl.ONE);
    for (const t of balls) { card.use("sum", points(t, { ...sliced, uThrough: through, uPower: t.item.options.power || 1, uGrow: .15, uScale: 1 })); amp(t); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, t.made.n); }
    if (!s.top[sums.key] && s.settled) s.top[sums.key] = v ? (through && v.through || Math.max(...v.range.map(Math.abs))) : largest(w, h);      // ( what is compared to a volume is in its unit )
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.enable(gl.DEPTH_TEST); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const level = v && look.lines && !through ? sums.volume.item.options.levels || [.15 * v.range[1], .6 * v.range[1]] : [], lo = v && [...v.box.lo], hi = v && [...v.box.hi];
    if (v && lo[2] === hi[2]) { lo[2] -= 1; hi[2] += 1; }                   // ( in the plane )
    s.shownTop = (s.options.top || s.top[sums.key] || 1) * 10 ** look.top;
    card.use("shown", { ...all, uThrough: through, uSum: into.colour, uRamp: card.ramp("inferno"), uTop: s.shownTop, uDark: +s.dark, uSource: sums.source, uVolume: v ? v.texture : card.empty ??= card.texture(new Uint8Array(1), "u1", [1, 1, 1]).t, uUnit: v ? v.unit : 0,
      uVolumeLo: lo || [0, 0, 0], uVolumeHi: hi || [1, 1, 1], uLevels: [0, 1, 2, 3].map(k => level[k] ?? 0), uNbLevels: Math.min(4, level.length) });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (look.rims) for (const t of balls) { gl.disable(gl.DEPTH_TEST); card.use("rims", points(t, { ...sliced, uThrough: through, uGrow: .15, uScale: 1 })); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, t.made.n); }
  }

  if (shaded) {
    const from = card.target("picture"), typical = Math.max(0, ...of("cloud").map(t => t.made.typical));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    card.use("relief", { ...all, uPicture: from.colour, uDepths: from.depths, uNear: m.near, uFar: m.far, uRef: box.radius, uRelief: look.relief ? 200 : 0, uStep: 1.5 * s.ratio, uContact: look.contact && !light ? .55 : 0, uSky: light && light.depths, uSkyNb: light ? light.done : 0, uSkyTo: SKY_TO.flat(), uSkyBall: light ? [...light.box.centre, light.box.radius] : [0, 0, 0, 1], uReach: typical ? 5 * typical * look.size : .06 * box.radius });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  gl.disable(gl.SCISSOR_TEST);
  return { all: m.all, sums };
}

// what is summed: the clouds that have a density, the volume, or the first minus the second. null: the balls are drawn as they are
function sumOf(s, cut) {
  const clouds = s.things.filter(t => t.item.kind === "cloud" && t.item.options.density !== undefined), volume = s.things.filter(t => t.item.kind === "volume").at(-1);
  if (!card.canFloat || !clouds.length && !volume) return null;
  let show = s.look.show;
  if (clouds.length && (show === "spheres" || show === "cut" && !cut && !s.flat) && !(s.look.source === "volume" && volume)) return null;
  if (show !== "through" || s.flat) show = cut || s.flat ? "cut" : "through";      // ( a volume has no balls: on the cut, else through )
  const source = !volume ? 0 : !clouds.length || s.look.source === "volume" ? 1 : s.look.source === "cloud" ? 0 : 2;
  return { clouds, volume, source, through: show === "through", key: show + source };
}
function largest(w, h) {                     // of the sums just drawn, but for one pixel out of a hundred: a few hot ones would leave all the rest dark
  const { gl } = card, a = new Float32Array(4 * w * h); gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, a);
  const some = []; for (let i = 0, step = 4 * Math.ceil(w * h / 4e5); i < a.length; i += step) if (a[i] > 0) some.push(a[i]);
  some.sort((x, y) => x - y); return some.length ? some[Math.floor(.99 * (some.length - 1))] : 0;
}

// the edges of the box of the scene and those of the cut: [ the ones seen, the ones that the solid left hides ], as paths in a picture of w × h
function boxPaths(camera, all, box, cut, w, h) {
  const { lo, hi } = box, far = cut.side.map((v, k) => v > 0 ? hi[k] : lo[k]), a0 = far.map((v, k) => Math.min(v, cut.at[k])), a1 = far.map((v, k) => Math.max(v, cut.at[k])), eps = 1e-6 * box.radius, segments = [];
  const gone = q => cut.on && q.every((v, k) => v >= a0[k] - eps && v <= a1[k] + eps), real = cut.on && a1.every((v, k) => v - a0[k] > eps && a0[k] < hi[k] && a1[k] > lo[k]);
  for (const [l, u, ofCut] of real ? [[lo, hi, false], [a0, a1, true]] : [[lo, hi, false]]) for (let k = 0; k < 3; k++) for (let c = 0; c < 4; c++) {
    const i = (k + 1) % 3, j = (k + 2) % 3, p = [0, 0, 0], at = t => { const q = p.slice(); q[k] = t; return q; }; p[i] = c & 1 ? u[i] : l[i]; p[j] = c & 2 ? u[j] : l[j];
    if (ofCut) { if (Math.abs(p[i] - far[i]) >= eps || Math.abs(p[j] - far[j]) >= eps) segments.push([at(l[k]), at(u[k])]); continue; }      // ( those that are on the solid left )
    const stops = real && cut.at[k] > lo[k] && cut.at[k] < hi[k] ? [lo[k], cut.at[k], hi[k]] : [lo[k], hi[k]];
    for (let n = 0; n + 1 < stops.length; n++) if (!real || !gone(at((stops[n] + stops[n + 1]) / 2))) segments.push([at(stops[n]), at(stops[n + 1])]);
  }
  const span = (q, d, l, u) => {             // where the half-line from q along d is in a box
    let t0 = eps, t1 = 1e300;
    for (let k = 0; k < 3; k++) {
      if (Math.abs(d[k]) < 1e-12) { if (q[k] <= l[k] + eps || q[k] >= u[k] - eps) return [0, -1]; continue; }
      const x = (l[k] - q[k]) / d[k], y = (u[k] - q[k]) / d[k]; t0 = Math.max(t0, Math.min(x, y)); t1 = Math.min(t1, Math.max(x, y));
    }
    return [t0, t1];
  };
  const eye = camera.eye, front = camera.front, hidden = q => {
    const d = unit(camera.parallel ? front.map(v => -v) : plus(eye, q, -1)), [a, b] = span(q, d, lo, hi); if (!(b - a > 10 * eps)) return false;
    let left = b - a; if (real) { const [x, y] = span(q, d, a0, a1); left -= Math.max(0, Math.min(b, y) - Math.max(a, x)); }
    return left > 10 * eps;
  };
  const on = q => { const z = all[3] * q[0] + all[7] * q[1] + all[11] * q[2] + all[15]; return z > 0 ? `${((all[0] * q[0] + all[4] * q[1] + all[8] * q[2] + all[12]) / z + 1) / 2 * w} ${(1 - (all[1] * q[0] + all[5] * q[1] + all[9] * q[2] + all[13]) / z) / 2 * h}` : null; };
  const paths = ["", ""], end = [null, null];
  for (const [a, b] of segments) for (let i = 0; i < 24; i++) {
    const at = t => plus(a, plus(b, a, -1), t), x = on(at(i / 24)), y = on(at((i + 1) / 24)), k = +hidden(at((i + .5) / 24)); if (!x || !y) continue;
    paths[k] += (end[k] === x ? "L" : "M" + x + "L") + y; end[k] = y;
  }
  return paths;
}

// ── 9. window ────────────────────────────────────────────────────────────────

const CSS = `
.sviz-scene{position:absolute;inset:0;overflow:hidden;border-radius:8px} .sviz-scene.fixed{position:relative} .sviz-scene canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;outline:none;cursor:grab} [data-sviz-nav=false] .sviz-window:not(.large) .sviz-scene canvas{touch-action:auto} .sviz-scene canvas:active{cursor:grabbing}
.sviz-names{display:flex;flex-wrap:wrap;gap:3px 12px} .sviz-window .sviz-names button{border:0;padding:0;color:var(--sviz-fg);font-size:12px;display:inline-flex;align-items:center;gap:6px} .sviz-window .sviz-names button[aria-pressed=false]{color:var(--sviz-dim);text-decoration:line-through}
.sviz-dot{width:9px;height:9px;border-radius:50%;flex:none} .sviz-dot.grid{border-radius:2px}
.sviz-scales{position:absolute;inset:8px;pointer-events:none;font-size:12px;font-variant-numeric:tabular-nums} .sviz-stack{display:flex;flex-wrap:wrap;gap:3px 6px;min-width:0;font-size:12px;font-variant-numeric:tabular-nums} .sviz-window.over .sviz-stack{pointer-events:none} .sviz-stack:empty{display:none}
.sviz-scale{display:flex;align-items:center;gap:7px;width:max-content;max-width:100%;box-sizing:border-box;padding:2px 7px;border-radius:5px;color:var(--sviz-fg);background:color-mix(in srgb,var(--sviz-bg) 70%,transparent);pointer-events:auto;cursor:pointer;user-select:none;-webkit-user-select:none} .sviz-scale:hover,.sviz-scale:focus-visible{outline:1px solid var(--sviz-dim)}
.sviz-scale.placed{position:absolute} .sviz-scale i{width:84px;height:9px;border-radius:2px;flex:none}
.sviz-value{position:absolute;z-index:2;display:none;pointer-events:none;white-space:pre;background:var(--sviz-panel);border:1px solid var(--sviz-edge);border-radius:6px;padding:4px 8px;color:var(--sviz-fg);font-size:12px;font-variant-numeric:tabular-nums}
`;
let styled = false;
const rigs = new Map();                      // of each window: the point of view and the cut, which several may share
const short = (v, p = 4) => { const a = Math.abs(v); return v === 0 ? "0" : a >= 1e5 || a < 1e-3 ? (+v.toPrecision(p)).toExponential() : String(+v.toPrecision(p)); };

const cutOf = o => ({ on: !!o.cut, entire: !!o.entire, at: Array.isArray(o.cut) ? o.cut.slice() : [0, 0, 0], moved: Array.isArray(o.cut), side: [...(o.octant || "+++")].map(c => c === "+" ? 1 : -1) });
function rigOf(w) {
  const o = w.options, rig = typeof o.camera === "number" && rigs.get(o.camera) || { scenes: new Set(), camera: null, dims: 0, axes: [0, 1, -1], slice: [], box: new Box(), key: "", start: typeof o.camera === "object" && o.camera || {}, cut: cutOf(o), waiting: false };
  rigs.set(w.id, rig);
  return rig;
}

export function open(w) {
  const { view, clock } = w, words = WORDS[view.lang], options = { ...w.settings, ...w.options }, rig = rigOf(w), cut = typeof options.camera === "number" && (options.cut !== undefined || options.uncut) ? cutOf(options) : rig.cut, things = [], element = view.element;
  if (!styled) { styled = true; element("style", "", document.head, CSS); }
  if (options.smooth) clock.smooth = true;
  const nav = w.nav; w.box.classList.add("over");
  const box = element("div", "sviz-scene", w.body), canvas = element("canvas", "", box), scales = element("div", "sviz-scales", box), stack = element("div", "sviz-stack", w.tools), tip = element("div", "sviz-value", box), ink = canvas.getContext("2d");
  const height = options.height || (view.pin.embedded ? 420 : 0); if (height) { box.classList.add("fixed"); box.style.height = height + "px"; }
  canvas.tabIndex = 0; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", w.name || "scene"); canvas.title = "";

  const s = {
    options, things: [], look: { size: 1, dot: 3, least: 1.25, opacity: options.opacity ?? 1, hidden: "ghost", relief: true, contact: true, occlusion: !!options.occlusion, byDepth: !!options.by_depth, show: options.show || "spheres", map: "", source: options.source || null, top: 0, lines: true, rims: !!options.rims, box: true },
    field: null, scale: "here", typed: [0, 1], range: null, ramp: "onDark", top: {}, phase: 0, settled: false, background: [0, 0, 0, 1], dark: true, ratio: 1,
    get camera() { return rig.camera; }, cut, get box() { return rig.box; }, get flat() { return rig.dims < 3; },
    maps: new Map(), mapOf: t => s.maps.get(t.item.id) || t.item.options.map || "grey",
    rangeOf(t) { const r = t.item.options.between || (s.scale === "ever" ? everOf(t.item) : t.made.range) || [0, 1]; return !t.item.options.between && s.mapOf(t) === "coolwarm" ? even(r) : r[1] > r[0] ? r : [r[0], r[0] + 1]; },
    again() { last = null; draw(); }, fully: false, later: () => rig.refresh(),      // ( a picture to save waits for nothing that comes little by little )
  };
  const even = r => { const a = Math.max(Math.abs(r[0]), Math.abs(r[1])) || 1; return [-a, a]; };
  const everOf = (item, field) => joinRanges(item.states.flatMap(x => partsOf(x).map(p => field ? p.range && p.range[field] : p.range)));

  let last = null, size = "", onScreen = true, chosen = false, fields = [], counted = "", cost = null, fine = 0, held = null, shownPaths = null;
  scenes.add(s); rig.scenes.add({ paint: () => paintNow(), boxes, things });
  rig.refresh = () => { if (rig.waiting) return; rig.waiting = true; requestAnimationFrame(() => { rig.waiting = false; for (const o of rig.scenes) o.paint(); }); };

  // ── what there is: dimensions, box, fields, from what the journal says of every state, without any of their arrays
  function boxes() {
    const b = new Box(), names = new Set(); let dims = 0;
    for (const { item } of things) for (const state of item.states) for (const p of partsOf(state)) {
      const shape = p.position || p.direction || p.values, D = item.kind === "image" ? (item.options.corners ? item.options.corners[0].length : 2) : shape ? shapeOf(shape)[item.kind === "volume" ? "length" : 1] || 0 : 0;
      dims = Math.max(dims, D); for (const f in p.fields || {}) names.add(f);
      if (item.options.unframed) continue;
      if (p.values) b.join(boxOf(item, p, item.kind === "volume")); else if (p.box) b.add(...p.box.map(c => rig.axes.map(a => c[a] ?? 0)));
    }
    return { b, dims, names };
  }
  function count() {
    const key = [...rig.scenes].flatMap(o => o.things).map(({ item }) => `${item.id}:${item.states.length}:${item.states.reduce((n, x) => n + x.added.length, 0)}`).join() + rig.axes;
    if (key === counted) return; counted = key;
    const own = boxes(); fields = [...own.names].sort();
    if (!chosen && options.field !== undefined) { chosen = !options.field || fields.includes(options.field); s.field = chosen && options.field || null; }
    if (!chosen) { const t = things.find(t => t.item.options.field); s.field = t && fields.includes(t.item.options.field) ? t.item.options.field : null; }
    const all = [...rig.scenes].map(o => o.boxes()), dims = Math.max(...all.map(a => a.dims));
    if (dims !== rig.dims) {
      rig.dims = dims; rig.axes = [0, 1, dims > 2 ? 2 : -1]; rig.slice = new Array(dims).fill(0); rig.camera = null; counted = "";
      return count();
    }
    const b = all.reduce((x, a) => x.join(a.b), new Box()); if (b.empty) b.add([-1, -1, dims > 2 ? -1 : 0], [1, 1, dims > 2 ? 1 : 0]);
    rig.box = b; 
    if (!rig.camera) rig.camera = new Camera(dims < 3, rig.start);
    if (b.key !== rig.key || !rig.camera.box) { rig.key = b.key; if (!rig.camera.touched) whole(); }
  }
  function whole() { if (rig.camera && !rig.box.empty) { rig.camera.size = [canvas.clientWidth || 1, canvas.clientHeight || 1]; rig.camera.fit(rig.box); } }

  // ── what is seen now
  const make = (item, state) => {
    const parts = partsOf(state); if (!parts.length) return null;
    if (item.kind === "image" || item.kind === "volume") return card.keep(state, state.added.length, () => pictureOf(view, item, parts.at(-1)));
    return card.keep(state, `${parts.length}|${rig.axes}` + (item.kind === "cells" ? rig.slice + rig.box.key : ""), () => MAKERS[item.kind](view, item, parts, { axes: rig.axes, slice: rig.slice, flat: s.flat, box: rig.box }));
  };
  const early = state => { for (const p of state ? partsOf(state) : []) for (const v of [...Object.entries(p).filter(([k]) => k !== "fields").map(e => e[1]), p.fields && p.fields[s.field]]) if (v && v.file) view.array(v, true); };
  function look() {
    if (!cut.moved) cut.at = rig.box.centre;
    const seen = []; s.settled = true; s.phase = clock.smooth ? clock.phase : 0;
    for (const t of things) {
      if (t.hidden) continue; if (t.theme !== view.theme) { t.theme = view.theme; t.colour = colourOf(t.css, box); }
      const state = t.item.state(clock.now); if (!state) { t.shown = null; continue; }
      let made = make(t.item, state); if (made) t.shown = state; else { s.settled = false; made = card.still(t.shown); }
      if (!made) continue;
      const after = clock.playing >= 0 && clock.next && t.item.state(clock.next); if (after && after !== state) early(after);
      const asked = made.parts ? [made.colours(), s.field ? made.values(s.field) : 0, typeof t.item.options.density === "string" ? made.values(t.item.options.density) : 0] : [], late = asked.filter(a => a === null).length; if (late) s.settled = false;
      const next = s.phase > 0 && after && after !== state ? make(t.item, after) : null;
      seen.push({ item: t.item, made, next, late, colour: [...t.colour.slice(0, 3), t.colour[3] * (t.item.options.opacity ?? 1)] });
    }
    return seen;
  }

  // called for anything that changed in the page: nothing is drawn again unless it is seen here
  function draw() {
    if (!card) try { card = new Card(); } catch (e) { box.textContent = words.old; return; }
    count(); card.turn++;
    const seen = look(), now = [canvas.clientWidth, canvas.clientHeight, devicePixelRatio, view.theme].join(), same = last && size === now && last.length === seen.length && seen.every((t, i) => t.made === last[i].made && t.next === last[i].next && t.late === last[i].late) && !s.phase && s.settled === s.wasSettled;
    s.things = seen; s.wasSettled = s.settled; if (same) return;
    if (size !== now) { size = now; if (!rig.camera.touched) whole(); }
    last = seen; cost = null; paintNow(); card.clean();
  }
  // the picture, `W` × `H` pixels of the card, put on `to` with the edges of the box
  function render(W, H, to) {
    const { width, height } = to.canvas; card.room(W, H); const { all, sums } = paint(s, W, H), k = width / canvas.clientWidth;
    to.imageSmoothingEnabled = W !== width; to.drawImage(card.canvas, 0, card.canvas.height - H, W, H, 0, 0, width, height);
    if (!s.flat && sums && s.look.box) {
      const [seenEdges, hiddenEdges] = boxPaths(rig.camera, all, rig.box, cut, width, height); to.strokeStyle = s.dark ? "#aaa" : "#555"; to.lineWidth = k;
      to.globalAlpha = .9; to.setLineDash([]); to.stroke(new Path2D(seenEdges)); to.globalAlpha = .45; to.setLineDash([4 * k, 4 * k]); to.stroke(new Path2D(hiddenEdges)); to.globalAlpha = 1; to.setLineDash([]);
    }
    return sums;
  }
  function paintNow(scale = fine ? coarse() : 1) {
    if (!onScreen || !canvas.clientWidth || !card || !rig.camera) { last = null; return; }
    const full = [canvas.clientWidth, canvas.clientHeight].map(v => Math.max(1, Math.round(v * devicePixelRatio))), [W, H] = full.map(v => Math.max(1, Math.round(v * scale)));
    if (canvas.width !== full[0] || canvas.height !== full[1]) { canvas.width = full[0]; canvas.height = full[1]; }
    rig.camera.size = [canvas.clientWidth, canvas.clientHeight]; rig.camera.aim = (x, y) => pick(x, y)?.p;
    s.background = colourOf(options.background || "var(--sviz-bg)", box); s.dark = s.background[0] + s.background[1] + s.background[2] < 1.5; s.ratio = devicePixelRatio * scale;
    const seen = s.things.map(t => s.field && t.made.range && t.made.parts ? t.made.range(s.field) : null), ever = s.field && joinRanges(things.map(t => everOf(t.item, s.field))), both = ever && ever[0] < 0 && ever[1] > 0;
    s.ramp = s.look.map ? s.look.map : both ? "coolwarm" : s.dark ? "onDark" : "onLight"; s.range = s.scale === "typed" ? s.typed : s.scale === "ever" ? ever : joinRanges(seen); if (s.range && s.scale !== "typed" && s.ramp === "coolwarm" && both) s.range = even(s.range); if (s.range && !(s.range[1] > s.range[0])) { const v = s.range[0], e = Math.abs(v) / 2 || .5; s.range = [v - e, v + e]; }      // ( one value: the middle colour )
    const sums = render(W, H, ink);
    sync(sums); box.dataset.drawn = +(box.dataset.drawn || 0) + 1; box.dataset.settled = s.settled;
  }

  // while it moves, fewer pixels when a whole picture is slow here: its cost is measured on the machine that shows the page
  const coarse = () => { const k = Math.max(.25, Math.sqrt(14 / Math.max(cost, 1e-3))); return k < .85 ? k : 1; };
  function moved() {
    if (cost === null && card) { const t = performance.now(); paintNow(1); card.gl.bindFramebuffer(card.gl.FRAMEBUFFER, null); card.gl.readPixels(0, 0, 1, 1, card.gl.RGBA, card.gl.UNSIGNED_BYTE, new Uint8Array(4)); cost = performance.now() - t; }
    clearTimeout(fine); fine = setTimeout(() => { fine = 0; rig.refresh(); }, 220); rig.refresh(); tip.style.display = "none";
  }
  // the same picture, `scale` pixels for each of the page, with its scales of colours
  function picture({ scale: k = 1 } = {}) {
    const out = document.createElement("canvas"), to = out.getContext("2d"), { width: w0, height: h0 } = card.canvas, most = card.gl.getParameter(card.gl.MAX_RENDERBUFFER_SIZE), W = Math.round(canvas.clientWidth * k), H = Math.round(canvas.clientHeight * k);
    if (Math.max(W, H) > most) throw new Error(`${W} × ${H} pixels: this card draws ${most} in a direction`);
    const seen = onScreen; onScreen = true; paintNow(1); out.width = W; out.height = H; s.ratio = k;
    s.fully = true; try { render(W, H, to); } finally { s.fully = false; if (W > w0 || H > h0) { card.canvas.width = w0; card.canvas.height = h0; } onScreen = seen; last = null; }
    to.scale(k, k); to.font = "12px Helvetica, Arial, sans-serif"; to.textBaseline = "middle"; const from = box.getBoundingClientRect(), [fg, bg] = ["--sviz-fg", "--sviz-bg"].map(n => getComputedStyle(box).getPropertyValue(n).trim());
    for (const e of [...stack.children, ...scales.children]) {
      const b = e.getBoundingClientRect(), [x, y] = [b.left - from.left, b.top - from.top]; to.globalAlpha = .7; to.fillStyle = bg; to.beginPath(); to.roundRect(x, y, b.width, b.height, 5); to.fill(); to.globalAlpha = 1;
      for (const c of e.children) {
        const q = c.getBoundingClientRect(), [u, v] = [q.left - from.left, q.top - from.top];
        if (c.tagName === "I") { const g = to.createLinearGradient(u, 0, u + q.width, 0), stops = RAMPS[e.row[0]] ? RAMPS[e.row[0]].map(c => `rgb(${c.map(v => Math.round(255 * v)).join()})`) : ["#5999ff", "#0000", "#ff664d"]; stops.forEach((c, i) => g.addColorStop(i / (stops.length - 1), c)); to.fillStyle = g; to.fillRect(u, v, q.width, q.height); }
        else { to.fillStyle = fg; to.fillText(c.textContent.replace(/\\\(|\\\)/g, ""), u, v + q.height / 2); }
      }
    }
    view.redraw(); return out;
  }
  const update = () => { s.top = s.look.source + s.look.show === s.shownKey ? s.top : {}; s.shownKey = s.look.source + s.look.show; paintNow(); };

  // ── what is under a pixel: the faces first, exactly, then the edges and the points near enough: { p, t, element }
  function pick(x, y, near = 18) {
    const { o, d } = rig.camera.ray(x, y), gone = p => !s.flat && cut.on && p.every((v, k) => (v - cut.at[k]) * cut.side[k] > 0); let best = Infinity, found = null;
    const part = (t, e, p) => cut.entire && t.made.middles ? t.made.middles.subarray(3 * e, 3 * e + 3) : p;
    const take = (far, t, element) => { best = far; found = { p: plus(o, d, far), t, element }; };
    for (const t of s.things) if (t.made.faces) {
      const l = t.made.faces, p = l.p;
      for (let i = 0; i < p.length; i += 9) {
        const ax = p[i], ay = p[i + 1], az = p[i + 2], ux = p[i + 3] - ax, uy = p[i + 4] - ay, uz = p[i + 5] - az, vx = p[i + 6] - ax, vy = p[i + 7] - ay, vz = p[i + 8] - az, hx = d[1] * vz - d[2] * vy, hy = d[2] * vx - d[0] * vz, hz = d[0] * vy - d[1] * vx, det = ux * hx + uy * hy + uz * hz;
        if (det === 0) continue;
        const wx = o[0] - ax, wy = o[1] - ay, wz = o[2] - az, u = (wx * hx + wy * hy + wz * hz) / det; if (u < 0 || u > 1) continue;
        const qx = wy * uz - wz * uy, qy = wz * ux - wx * uz, qz = wx * uy - wy * ux, v = (d[0] * qx + d[1] * qy + d[2] * qz) / det; if (v < 0 || u + v > 1) continue;
        const far = (vx * qx + vy * qy + vz * qz) / det; if (far > 0 && far < best && !gone([...part(t, l.of[i / 3], plus(o, d, far))])) take(far, t, l.of[i / 3]);
      }
    }
    for (const t of s.things) if (t.item.kind === "image" && !s.flat) {
      const { o: c, axes: [i, j, k], box: b } = t.made, far = (c[k] - o[k]) / d[k], q = plus(o, d, far); if (far > 0 && far < best && q[i] >= b.lo[i] && q[i] <= b.hi[i] && q[j] >= b.lo[j] && q[j] <= b.hi[j] && !gone(q)) take(far, t, -1);
    }
    for (const t of s.things) if (t.made.points) {
      const p = t.made.positions, r = t.made.radii;
      for (let i = 0; i < t.made.n; i++) {
        const ax = p[3 * i] - o[0], ay = p[3 * i + 1] - o[1], az = p[3 * i + 2] - o[2], b = ax * d[0] + ay * d[1] + az * d[2], R = r ? r[i] * s.look.size : 0, off = Math.sqrt(Math.max(0, ax * ax + ay * ay + az * az - b * b)), far = off < R && !s.flat ? b - Math.sqrt(R * R - off * off) : b;
        if (far > 0 && (far < best || s.flat && off < best2(far)) && off < R + near * rig.camera.pixel(b) && !gone([p[3 * i], p[3 * i + 1], p[3 * i + 2]])) { take(far, t, i); found.off = off; }
      }
    }
    function best2(far) { return found && found.off !== undefined ? found.off : far <= best ? Infinity : 0; }      // ( in the plane all are as far: the nearest to the pointer )
    if (!found) for (const t of s.things) if (t.made.lines) {
      const { a, b, of } = t.made.lines;
      for (let i = 0; i < a.length; i += 3) {
        const v = [b[i] - a[i], b[i + 1] - a[i + 1], b[i + 2] - a[i + 2]], q = [o[0] - a[i], o[1] - a[i + 1], o[2] - a[i + 2]], bb = dot(d, v), cc = dot(v, v), den = cc - bb * bb, k = Math.max(0, Math.min(1, Math.abs(den) < 1e-12 * cc ? 0 : (dot(v, q) - bb * dot(d, q)) / den)), p = [a[i] + k * v[0], a[i + 1] + k * v[1], a[i + 2] + k * v[2]], far = dot(plus(p, o, -1), d);
        if (far > 0 && far < best && Math.hypot(...plus(p, plus(o, d, far), -1)) < near * rig.camera.pixel(far)) take(far, t, of ? of[i / 3] : i / 3);
      }
    }
    return found;
  }

  // the value at the pointer, once it rests
  let resting = 0;
  function say(x, y) {
    const lines = []; let hit = pick(x, y, 4);
    if (s.flat && (!hit || hit.element < 0)) {
      const p = rig.camera.pointAt(x, y, rig.camera.far), t = s.things.filter(t => t.item.kind === "image" && p[0] >= t.made.box.lo[0] && p[0] < t.made.box.hi[0] && p[1] >= t.made.box.lo[1] && p[1] < t.made.box.hi[1]).at(-1); hit = t ? { p, t, element: -1 } : null;
    }
    if (!hit) { tip.style.display = "none"; return; }
    const { t, element: e, p } = hit, where = q => "( " + q.slice(0, s.flat ? 2 : 3).map(v => short(v)).join(" , ") + " )";
    if (e < 0) {                             // an image
      const { axes: [i, j], box: b, shape } = t.made, at = [i, j].map((k, n) => Math.min(shape[n] - 1, Math.floor((p[k] - b.lo[k]) / (b.hi[k] - b.lo[k]) * shape[n])));
      lines.push(t.made.rgb ? where(p) : `${short(t.made.value(...at), 3)}   ${words.at} ${where(p)}`);
    } else {
      lines.push(`${t.item.name || t.item.kind} ${e}` + (t.made.positions ? `   ${words.at} ${where([...t.made.positions.subarray(3 * e, 3 * e + 3)])}` : ""));
      for (const f of fields) { const v = t.made.read && t.made.read.get(f); if (v && v[e] > NONE) lines.push(`${f} ${short(v[e])}`); }
      if (t.made.radii) lines.push(`r ${short(t.made.radii[e])}`);
    }
    tip.textContent = lines.join("\n"); tip.style.display = "block";
    tip.style.left = Math.max(0, x + 14 + tip.offsetWidth > box.clientWidth ? x - 14 - tip.offsetWidth : x + 14) + "px"; tip.style.top = Math.max(0, Math.min(box.clientHeight - tip.offsetHeight, y + 12)) + "px";
  }

  // ── the gestures
  const at = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }, fingers = new Map();
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    if (!rig.camera || (e.pointerType === "touch" && !nav.on())) return; canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true }); const [x, y] = at(e); fingers.set(e.pointerId, [x, y]); rig.camera.stale = true; clearTimeout(resting);
    const move = s.flat || e.shiftKey || e.button === 1 || e.button === 2;
    if (fingers.size === 2) { const [a, b] = [...fingers.values()], c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; held = { two: true, apart: Math.hypot(a[0] - b[0], a[1] - b[1]), x: c[0], y: c[1], depth: rig.camera.depthAt(...c) }; }
    else held = { move, x, y, depth: move ? rig.camera.depthAt(x, y) : 0 };                                   // ( that of the point held, for the whole gesture )
  });
  canvas.addEventListener("pointermove", e => {
    const [x, y] = at(e); if (!rig.camera) return;
    if (!held) { clearTimeout(resting); tip.style.display = "none"; resting = setTimeout(say, 80, x, y); return; }
    if (!fingers.has(e.pointerId)) return; fingers.set(e.pointerId, [x, y]);
    if (held.two) {
      const [a, b] = [...fingers.values()]; if (!b) return; const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], apart = Math.hypot(a[0] - b[0], a[1] - b[1]);
      held.depth *= rig.camera.closer(held.apart / Math.max(apart, 1), ...c, held.depth); rig.camera.move(c[0] - held.x, c[1] - held.y, held.depth); Object.assign(held, { apart, x: c[0], y: c[1] });
    } else { if (held.move) rig.camera.move(x - held.x, y - held.y, held.depth); else rig.camera.orbit(x - held.x, y - held.y); held.x = x; held.y = y; }
    moved();
  });
  for (const kind of ["pointerup", "pointercancel"]) canvas.addEventListener(kind, e => { fingers.delete(e.pointerId); held = null; });
  canvas.addEventListener("pointerleave", () => { clearTimeout(resting); tip.style.display = "none"; });
  canvas.addEventListener("dblclick", () => { whole(); rig.refresh(); });
  let aimed = { x: 1e9, y: 1e9, time: -1e9, depth: 1 };
  canvas.addEventListener("wheel", e => {
    if (!nav.on()) return nav.pulse(); if (!rig.camera) return;
    e.preventDefault(); const [x, y] = at(e);
    if (Math.hypot(x - aimed.x, y - aimed.y) > 8 || e.timeStamp - aimed.time > 250) aimed.depth = rig.camera.depthAt(x, y); Object.assign(aimed, { x, y, time: e.timeStamp });
    if (e.ctrlKey || e.metaKey) aimed.depth *= rig.camera.closer(Math.exp(e.deltaY * .01), x, y, aimed.depth); else rig.camera.move(-e.deltaX, -e.deltaY, aimed.depth);
    moved();
  }, { passive: false });
  canvas.addEventListener("keydown", e => {
    const c = rig.camera, k = e.shiftKey ? 40 : 12, [X, Y] = [canvas.clientWidth / 2, canvas.clientHeight / 2]; if (!c || e.ctrlKey || e.metaKey || e.altKey) return;
    const key = { ArrowLeft: () => c.orbit(-k, 0), ArrowRight: () => c.orbit(k, 0), ArrowUp: () => c.orbit(0, -k), ArrowDown: () => c.orbit(0, k), "+": () => c.closer(1 / 1.2, X, Y), "=": () => c.closer(1 / 1.2, X, Y), "-": () => c.closer(1.2, X, Y), 0: whole, x: () => { if (!s.flat) { cut.on = !cut.on; w.panel.fill(); } }, o: () => { if (!s.flat) c.parallel = !c.parallel; },
      "[": () => { s.look.size /= 1.15; }, "]": () => { s.look.size *= 1.15; }, " ": () => clock.toggle && clock.toggle() }[e.key];
    if (key) { e.preventDefault(); key(); moved(); }
  });

  // ── the scales of colours: beside the title, or where one puts them over the scene ( dropped on the title, they go back ); a click says what they show
  const placed = new Map(), pop = view.panel(w, words.colours); pop.section("", kit => colours(kit)); let built = "", sums = null;
  addEventListener("pointerdown", e => { if (pop.open && !pop.box.contains(e.target) && !e.target.closest(".sviz-scale")) pop.toggle(false); }, true);
  function sync(now) {
    sums = now; const key = [s.flat, fields, s.look.show, s.look.source, s.field, !!sums, s.things.length, cut.on, rig.dims].join("|"); if (key !== built) { built = key; w.panel.fill(); pop.fill(); }
    const rows = []; if (s.field && s.range && !(sums && sums.clouds.length)) rows.push([s.ramp, s.range, s.field, "field"]);
    for (const t of s.things) if (t.item.kind === "image" && !t.made.rgb) rows.push([s.mapOf(t), s.rangeOf(t), t.item.name, "image " + t.item.id]);
    if (sums) rows.push(sums.source === 2 ? ["difference", [-s.shownTop, s.shownTop], words.difference, "sums"] : ["inferno", [0, s.shownTop], "", "sums"]);
    const text = JSON.stringify(rows); if (text === scales.dataset.said) return; scales.dataset.said = text; stack.textContent = scales.textContent = "";
    rows.forEach((row, k) => {
      const [map, [lo, hi], name, key] = row, at = placed.get(key), r = element("div", "sviz-scale", at ? scales : stack); r.row = row; r.tabIndex = 0; r.setAttribute("role", "button"); r.setAttribute("aria-label", words.colours);
      element("span", "", r, short(lo, 3)); element("i", "", r).style.background = RAMPS[map] ? rampStyle(map) : "linear-gradient(90deg,#5999ff,transparent,#ff664d)"; element("span", "", r, short(hi, 3)); if (name) view.write(element("span", "", r), name);
      const put = ([x, y]) => { r.classList.add("placed"); Object.assign(r.style, { left: 100 * x + "%", top: 100 * y + "%", transform: `translate(${-100 * x}%,${-100 * y}%)` }); }; if (at) put(at);      // ( parts of the room there is: it follows the size of the window )
      const ask = () => { if (pop.open && pop.of === key) return pop.toggle(false); pop.of = key; const b = r.getBoundingClientRect(), o = w.box.getBoundingClientRect(); pop.toggle(false); pop.toggle(true, b.left - o.left, b.bottom - o.top + 6); };
      view.drag(r, {
        start: () => { const b = r.getBoundingClientRect(), o = scales.getBoundingClientRect(); return { x: b.left - o.left, y: b.top - o.top, w: o.width - b.width, h: o.height - b.height }; },
        move: (dx, dy, f) => { const part = (v, room) => room > 0 ? Math.max(0, Math.min(1, v / room)) : 0, q = [part(f.x + dx, f.w), part(f.y + dy, f.h)]; if (r.parentNode !== scales) scales.append(r); placed.set(key, q); put(q); }, click: ask,
        end: m => { const h = w.title.getBoundingClientRect(); if (m.clientY > h.bottom + 4 || m.clientX > h.right + 160) return; placed.delete(key); r.classList.remove("placed"); r.removeAttribute("style"); stack.append(r); },
      });
      r.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); ask(); } };
    });
  }

  // ── what is set: first what is shown, then how
  let asked = false;                         // whether Blender was: only a page of this machine may reach it
  const has = f => things.some(f), MAPS = ["viridis", "inferno", "coolwarm", "grey"].map(m => [m, m]);
  function colours(kit) {
    const clouds = has(t => t.item.kind === "cloud" && t.item.options.density !== undefined), volume = has(t => t.item.kind === "volume"), images = things.filter(t => t.item.kind === "image" && !s.things.some(o => o.item === t.item && o.made.rgb));
    if (clouds || volume && !s.flat) kit.choice([clouds && ["spheres", words.spheres], ["cut", s.flat ? words.sum : words.onCut], !s.flat && ["through", words.through]].filter(Boolean), s.look.show, v => { s.look.show = v; if (v === "cut" && !s.flat) cut.on = true; update(); rig.refresh(); });
    if (clouds && volume && (sums || s.look.show !== "spheres")) kit.select(words.from, [["cloud", words.cloud], ["volume", words.volume], ["difference", words.difference]], s.look.source || "difference", v => { s.look.source = v; update(); });
    const coloured = fields.length && !(sums && s.things.every(t => !t.made.parts || sums.clouds.includes(t)));
    if (coloured) kit.select(words.colour, [["", words.own], ...fields.map(f => ["=" + f, f])], s.field ? "=" + s.field : "", v => { chosen = true; s.field = v.slice(1) || null; last = null; view.redraw(); update(); });
    if (coloured && s.field) kit.select(words.map, [["", words.auto], ...MAPS], s.look.map, v => { s.look.map = v; update(); });
    for (const t of images) kit.select(words.map + (images.length > 1 ? " · " + t.item.name : ""), MAPS, s.mapOf(t), v => { s.maps.set(t.item.id, v); update(); });
    if (coloured && s.field || images.length) {
      kit.select(words.scale, [["here", words.here], ["ever", words.ever], ...(s.field ? [["typed", words.typed]] : [])], s.scale, v => { if (v === "typed") s.typed = [...(s.range || [0, 1])]; s.scale = v; update(); });
      if (s.field && s.scale === "typed") { const r = kit.row(""); s.typed.forEach((v, k) => kit.number(r, v, v => { s.typed[k] = v; paintNow(); })); }
    }
    if (sums) kit.range(words.top, -2, 2, s.look.top, v => { s.look.top = v; moved(); });
  }
  w.panel.section(words.display, kit => {
    if (!rig.camera) return; if (!s.flat && !asked && view.pin.modules.blender && (/^(127\.0\.0\.1|localhost|\[::1\])$/.test(location.hostname) || /[?&]blender=/.test(location.search))) { asked = true; view.load("blender").then(m => m.attach(w)).catch(e => console.error(e)); }
    const { look } = s, slide = change => v => { change(v); moved(); }, check = (name, on, change) => kit.check(name, on, v => { change(v); paintNow(); rig.refresh(); });
    const named = things.filter(t => t.item.name); if (named.length) {
      const names = element("div", "sviz-names", kit.box);
      for (const t of named.filter((t, k) => named.findIndex(o => o.item.name === t.item.name) === k)) { const b = kit.button("", () => { const on = t.hidden; for (const o of named) if (o.item.name === t.item.name) o.hidden = !on; b.setAttribute("aria-pressed", !t.hidden); last = null; view.redraw(); }, names, !t.hidden); element("i", "sviz-dot" + (t.grid ? " grid" : ""), b).style.background = t.grid ? rampStyle(s.mapOf(t)) : t.css; view.write(element("span", "", b), t.item.name); }
    }
    colours(kit);
    const row = kit.buttons(); if (!s.flat) kit.button(words.cut, () => { cut.on = !cut.on; kit.again(); rig.refresh(); }, row, cut.on); kit.button(words.whole, () => { whole(); rig.refresh(); }, row);
    if (!s.flat && cut.on) { check(words.entire, cut.entire, v => { cut.entire = v; }); "xyz".split("").forEach((name, k) => { const i = kit.range("", rig.box.lo[k], rig.box.hi[k], cut.at[k], slide(v => { cut.at[k] = v; cut.moved = true; })); i.before(kit.button(`${name} ${cut.side[k] > 0 ? ">" : "<"}`, () => { cut.side[k] *= -1; rig.refresh(); kit.again(); }, i.parentNode)); }); }
    if (rig.dims > 3) {                      // three directions seen, the others cut somewhere
      const all = Array.from({ length: rig.dims }, (_, k) => [k, "x" + k]), r = kit.row(words.axes), change = () => { counted = ""; for (const o of scenes) o.again(); }; [0, 1, 2].map(k => kit.select("", all, rig.axes[k], v => { const other = rig.axes.indexOf(+v); if (other >= 0) rig.axes[other] = rig.axes[k]; rig.axes[k] = +v; rig.camera.touched = false; rig.key = ""; change(); }, r));
      for (const [k, name] of all) if (!rig.axes.includes(k)) kit.range(name, ...extentAlong(k), rig.slice[k] || 0, v => { rig.slice[k] = v; last = null; view.redraw(); });
    }
    if (has(t => t.item.kind === "cloud")) kit.range(words.size, -1.5, 1.5, Math.log10(look.size), slide(v => { look.size = 10 ** v; }));
    if (has(t => t.item.kind === "faces" || t.item.kind === "cells")) { kit.range(words.opacity, .05, 1, look.opacity, slide(v => { look.opacity = v; })); kit.select(words.hidden, [["ghost", words.ghost], ["removed", words.removed], ["all", words.all], ["none", words.none]], look.hidden, v => { look.hidden = v; update(); }); }
    if (!s.flat) {
      if (has(t => t.item.kind === "cloud")) check(words.depth, look.byDepth, v => { look.byDepth = v; });
      check(words.relief, look.relief, v => { look.relief = v; }); check(words.occlusion, look.occlusion, v => { look.occlusion = v; kit.again(); }); if (!look.occlusion) check(words.contact, look.contact, v => { look.contact = v; }); check(words.flat, rig.camera.parallel, v => { rig.camera.parallel = v; });
    }
    if (sums) { if (has(t => t.item.options.density !== undefined)) check(words.rims, look.rims, v => { look.rims = v; }); if (has(t => t.item.kind === "volume")) check(words.lines, look.lines, v => { look.lines = v; }); if (!s.flat) check(words.box, look.box, v => { look.box = v; }); }
  });
  const extentAlong = k => { let lo = Infinity, hi = -Infinity; for (const o of rig.scenes) for (const { item } of o.things) for (const x of item.states) for (const p of partsOf(x)) if (p.box && p.box[0][k] !== undefined) { lo = Math.min(lo, p.box[0][k]); hi = Math.max(hi, p.box[1][k]); } return lo < hi ? [lo, hi] : [-1, 1]; };

  new ResizeObserver(() => view.redraw()).observe(canvas);
  new IntersectionObserver(seen => { const now = seen.at(-1).isIntersecting; if (now && !onScreen) last = null; onScreen = now; if (now) view.redraw(); }, { rootMargin: "200px" }).observe(canvas);
  const me = [...rig.scenes].at(-1);
  return {
    item(item) {
      const grid = item.kind === "image" || item.kind === "volume", k = things.filter(t => !t.grid).length, css = item.options.color || (grid ? "var(--sviz-dim)" : `var(--sviz-${(item.hue ??= k) % 8 + 1})`);
      things.push({ item, grid, css, hidden: !!item.options.hidden, shown: null }); w.panel.fill();
    },
    draw, picture, settled: () => s.settled, solids: cameraOnly => solidsOf(s, cameraOnly),
    twin() { const { camera: c } = rig, { camera, items, uncut, ...more } = w.options; return { ...more, opacity: s.look.opacity, occlusion: s.look.occlusion, entire: cut.entire, by_depth: s.look.byDepth, rims: s.look.rims, camera: s.flat ? undefined : { toward: c.front, up: c.up, parallel: c.parallel }, cut: cut.on && (cut.moved ? cut.at.slice() : true), octant: cut.side.map(v => v > 0 ? "+" : "-").join(""), show: s.look.show, source: s.look.source, field: s.field || "" }; },
    close() { scenes.delete(s); rig.scenes.delete(me); pop.toggle(false); },
  };
}

export const inside = { Box, Camera, half, toHalf, polygon, polyhedron };      // for the tests
