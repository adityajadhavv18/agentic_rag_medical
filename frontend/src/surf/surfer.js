import * as THREE from "three";
import { bodyVert, bodyFrag, BONES } from "./shaders.js";
import { tileNoise } from "./noise.js";

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), UP = V(0, 1, 0), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const mirror = (list) => list.flatMap((p) => [p, p.map((v, i) => (i === 0 || i === 3 ? -v : v))]);

/*
 * The body is sculpted from rounded shapes melted together (a distance field), turned into one smooth skin at start-up,
 * and then bent by 16 bones. Model space: 1.8 m tall, facing +z, arms out along x, left side = +x.
 */
// [ax, ay, az, bx, by, bz, radius at a, radius at b, how softly it melts into its neighbours]
const TORSO = [[0, 0.93, -0.005, 0, 1.02, 0, 0.122, 0.118, 0.05], [0, 1.02, 0, 0, 1.16, 0.006, 0.112, 0.112, 0.05], ...mirror([
  [0.055, 0.93, -0.03, 0.07, 0.9, -0.035, 0.095, 0.092, 0.04], [0.045, 1.14, 0.0, 0.06, 1.3, -0.006, 0.098, 0.112, 0.05], [0.075, 1.32, 0.03, 0.105, 1.36, 0.022, 0.075, 0.068, 0.035],
  [0.09, 1.2, -0.03, 0.135, 1.37, -0.03, 0.05, 0.062, 0.04], [0.03, 1.47, -0.022, 0.15, 1.425, -0.02, 0.043, 0.05, 0.04], [0.035, 1.04, 0.062, 0.035, 1.18, 0.07, 0.036, 0.038, 0.025], [0.06, 1.3, -0.07, 0.1, 1.4, -0.06, 0.05, 0.045, 0.04]])];
const ARMS = mirror([[0.175, 1.415, -0.012, 0.215, 1.405, -0.012, 0.062, 0.057, 0.035], [0.2, 1.41, -0.012, 0.44, 1.41, -0.016, 0.047, 0.037, 0.03], [0.27, 1.405, 0.006, 0.36, 1.405, 0.004, 0.038, 0.035, 0.02], [0.27, 1.41, -0.035, 0.35, 1.41, -0.034, 0.036, 0.034, 0.02],
  [0.44, 1.41, -0.016, 0.54, 1.41, -0.01, 0.037, 0.04, 0.02], [0.54, 1.41, -0.01, 0.7, 1.41, 0, 0.038, 0.024, 0.02], [0.7, 1.41, 0, 0.765, 1.408, 0.004, 0.025, 0.029, 0.018],
  [0.775, 1.41, -0.022, 0.865, 1.4, -0.03, 0.013, 0.009, 0.01], [0.78, 1.412, 0.0, 0.885, 1.402, 0.0, 0.0135, 0.009, 0.01], [0.775, 1.41, 0.022, 0.865, 1.4, 0.028, 0.013, 0.009, 0.01], [0.735, 1.4, 0.025, 0.79, 1.385, 0.062, 0.015, 0.011, 0.014]]);
const LEGS = mirror([[0.088, 0.9, -0.01, 0.1, 0.52, 0.01, 0.092, 0.056, 0.04], [0.105, 0.8, 0.025, 0.1, 0.62, 0.035, 0.06, 0.05, 0.03], [0.095, 0.78, -0.035, 0.1, 0.62, -0.025, 0.058, 0.046, 0.03], [0.1, 0.52, 0.012, 0.1, 0.46, 0.01, 0.054, 0.049, 0.025],
  [0.1, 0.46, 0.0, 0.102, 0.11, -0.018, 0.047, 0.032, 0.02], [0.093, 0.4, -0.03, 0.098, 0.29, -0.034, 0.048, 0.042, 0.025], [0.102, 0.1, -0.02, 0.102, 0.045, -0.045, 0.034, 0.034, 0.02], [0.103, 0.07, -0.015, 0.108, 0.03, 0.1, 0.034, 0.026, 0.02], [0.096, 0.028, 0.1, 0.1, 0.02, 0.165, 0.024, 0.016, 0.015], [0.122, 0.026, 0.09, 0.128, 0.018, 0.14, 0.022, 0.014, 0.015]]);
const HEAD = [[0, 1.45, -0.02, 0, 1.56, -0.002, 0.056, 0.05, 0.03], [0, 1.695, -0.018, 0, 1.68, 0.0, 0.088, 0.083, 0.03], [0, 1.655, 0.03, 0, 1.6, 0.045, 0.062, 0.038, 0.03], [0, 1.665, 0.09, 0, 1.64, 0.104, 0.008, 0.012, 0.012], [0, 1.695, 0.075, 0, 1.7, 0.07, 0.02, 0.03, 0.02], ...mirror([[0.077, 1.67, -0.01, 0.083, 1.645, -0.006, 0.012, 0.01, 0.006]])];

const coneSd = (p, x, y, z) => {
  const dx = p[3] - p[0], dy = p[4] - p[1], dz = p[5] - p[2], t = clamp(((x - p[0]) * dx + (y - p[1]) * dy + (z - p[2]) * dz) / (dx * dx + dy * dy + dz * dz + 1e-9), 0, 1);
  return Math.hypot(x - p[0] - dx * t, y - p[1] - dy * t, z - p[2] - dz * t) - p[6] - (p[7] - p[6]) * t;
};
const melt = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; };
const field = (list) => (x, y, z) => { let d = 9; for (const p of list) d = melt(d, coneSd(p, x, y, z), p[8]); return d; };

/** Distance field to mesh ("surface nets"): one point per cell the surface passes through, joined into quads. */
function skinMesh(f, lo, hi, s) {
  const n = [0, 1, 2].map((i) => Math.ceil((hi[i] - lo[i]) / s) + 1), [X, Y, Z] = n, D = new Float32Array(X * Y * Z).fill(1), id = (i, j, k) => i + X * (j + Y * k), B = 4;
  for (let k = 0; k < Z; k += B) for (let j = 0; j < Y; j += B) for (let i = 0; i < X; i += B) {
    if (f(lo[0] + (i + 1.5) * s, lo[1] + (j + 1.5) * s, lo[2] + (k + 1.5) * s) > s * 4.2) continue;
    for (let c = k; c < Math.min(k + B, Z); c++) for (let b = j; b < Math.min(j + B, Y); b++) for (let a = i; a < Math.min(i + B, X); a++) D[id(a, b, c)] = f(lo[0] + a * s, lo[1] + b * s, lo[2] + c * s);
  }
  const map = new Int32Array(X * Y * Z).fill(-1), pos = [], idx = [], E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < Z - 1; k++) for (let j = 0; j < Y - 1; j++) for (let i = 0; i < X - 1; i++) {
    const v = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => D[id(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2))]); let m = 0; for (const q of v) if (q < 0) m++; if (!m || m === 8) continue;
    let x = 0, y = 0, z = 0, c = 0; for (const [a, b] of E) { if (v[a] < 0 === v[b] < 0) continue; const t = v[a] / (v[a] - v[b]); x += (a & 1) + t * ((b & 1) - (a & 1)); y += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1)); z += (a >> 2) + t * ((b >> 2) - (a >> 2)); c++; }
    map[id(i, j, k)] = pos.length / 3; pos.push(lo[0] + (i + x / c) * s, lo[1] + (j + y / c) * s, lo[2] + (k + z / c) * s);
  }
  const quad = (a, b, c, d, flip) => (flip ? idx.push(a, c, b, a, d, c) : idx.push(a, b, c, a, c, d));
  for (let k = 1; k < Z - 1; k++) for (let j = 1; j < Y - 1; j++) for (let i = 1; i < X - 1; i++) {
    const a = D[id(i, j, k)] < 0;
    if (a !== D[id(i + 1, j, k)] < 0) quad(map[id(i, j - 1, k - 1)], map[id(i, j, k - 1)], map[id(i, j, k)], map[id(i, j - 1, k)], !a);
    if (a !== D[id(i, j + 1, k)] < 0) quad(map[id(i - 1, j, k - 1)], map[id(i - 1, j, k)], map[id(i, j, k)], map[id(i, j, k - 1)], !a);
    if (a !== D[id(i, j, k + 1)] < 0) quad(map[id(i - 1, j - 1, k)], map[id(i, j - 1, k)], map[id(i, j, k)], map[id(i - 1, j, k)], !a);
  }
  const N = [], e = 0.004, ao = []; for (let i = 0; i < pos.length; i += 3) { const [x, y, z] = [pos[i], pos[i + 1], pos[i + 2]], g = V(f(x + e, y, z) - f(x - e, y, z), f(x, y + e, z) - f(x, y - e, z), f(x, y, z + e) - f(x, y, z - e)).normalize(); N.push(g.x, g.y, g.z); ao.push(clamp(0.35 + f(x + g.x * 0.04, y + g.y * 0.04, z + g.z * 0.04) / 0.04 * 0.65, 0.2, 1)); }
  const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute("normal", new THREE.Float32BufferAttribute(N, 3)); geo.setAttribute("ao", new THREE.Float32BufferAttribute(ao, 1)); geo.setIndex(idx); return geo;
}

// bones: [start, end, side: 0 middle, 1 left, -1 right]
const PEL = 0, ABD = 1, CHE = 2, HEA = 3, ARM = { 1: [4, 5, 6], "-1": [7, 8, 9] }, LEG = { 1: [10, 11, 12], "-1": [13, 14, 15] };
const REST = [[V(0, 0.93), V(0, 1.0), 0], [V(0, 1.03), V(0, 1.17), 0], [V(0, 1.22), V(0, 1.42), 0], [V(0, 1.53), V(0, 1.75), 0]];
for (const s of [1, -1]) REST.push([V(0.19 * s, 1.41, -0.012), V(0.44 * s, 1.41, -0.016), s], [V(0.44 * s, 1.41, -0.016), V(0.7 * s, 1.41, 0), s], [V(0.7 * s, 1.41, 0), V(0.87 * s, 1.4, 0), s]);
for (const s of [1, -1]) REST.push([V(0.09 * s, 0.9, 0), V(0.1 * s, 0.5, 0.01), s], [V(0.1 * s, 0.5, 0.01), V(0.102 * s, 0.09, -0.018), s], [V(0.102 * s, 0.06, -0.02), V(0.11 * s, 0.025, 0.15), s]);
const frame = (dir, hint) => { const y = dir.clone().normalize(), x = y.clone().cross(hint).normalize(), z = x.clone().cross(y); return new THREE.Matrix4().makeBasis(x, y, z); };
const HINT = REST.map((_, i) => ([6, 9].includes(i) ? V(0, 1, 0) : [12, 15].includes(i) ? V(0, 1, 0) : V(0, 0, 1)));
const INV = REST.map(([a, b], i) => frame(b.clone().sub(a), HINT[i]).setPosition(a).invert());
const RAD = [0.12, 0.11, 0.12, 0.08, 0.05, 0.04, 0.03, 0.05, 0.04, 0.03, 0.08, 0.045, 0.03, 0.08, 0.045, 0.03];

function rig(geo, tint, only) {
  const p = geo.attributes.position, bi = [], bw = [], col = [], v = V(), ab = V(), l = V();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const w = REST.map(([a, b, s], k) => {
      if (only !== undefined) return [k, k === only ? 1 : 0];
      const t = clamp(l.subVectors(v, a).dot(ab.subVectors(b, a)) / ab.lengthSq(), 0, 1), d = Math.max(0.004, l.copy(a).addScaledVector(ab, t).distanceTo(v) - RAD[k] * 0.55);
      let q = 1 / d ** 3.2; if (s) q *= clamp((v.x * s + 0.025) / 0.05, 0, 1); if (k >= 4 && k <= 9 && Math.abs(v.x) < 0.2) q *= clamp((Math.abs(v.x) - 0.12) / 0.08, 0, 1); if (k === 3 && v.y < 1.52) q *= clamp((v.y - 1.44) / 0.08, 0, 1); return [k, q];
    }).sort((a, b) => b[1] - a[1]).slice(0, 4), sum = w.reduce((a, b) => a + b[1], 0) || 1;
    for (const [k, q] of w) { bi.push(k); bw.push(q / sum); } col.push(...tint(v));
  }
  geo.setAttribute("bi", new THREE.Float32BufferAttribute(bi, 4)); geo.setAttribute("bw", new THREE.Float32BufferAttribute(bw, 4)); geo.setAttribute("tint", new THREE.Float32BufferAttribute(col, 3)); return geo;
}

export function makeSurfer(shared) {
  const root = new THREE.Group(), lit = { value: 1 }, bones = { value: REST.map(() => new THREE.Matrix4()) }, noise = tileNoise(5), meshes = [];
  const mat = (kind, skin) => new THREE.ShaderMaterial({ vertexShader: bodyVert, fragmentShader: bodyFrag, side: THREE.DoubleSide, defines: skin ? { SKIN: "" } : {}, uniforms: { ...shared, uLit: lit, uKind: { value: kind }, uBones: bones } });
  const add = (geo, kind, skin = true) => { const m = new THREE.Mesh(geo, mat(kind, skin)); m.frustumCulled = false; root.add(m); meshes.push(m); return m; };

  const all = field([...TORSO, ...LEGS, ...ARMS, ...HEAD]), low = field([...TORSO.slice(0, 1), TORSO[2], TORSO[3], ...LEGS.slice(0, 6)]), headF = field(HEAD.slice(1, 5));
  add(rig(skinMesh(all, [-0.93, -0.02, -0.16], [0.93, 1.82, 0.2], 0.0115), (v) => {
    if (v.y > 1.55) { const ex = Math.abs(Math.abs(v.x) - 0.033), ey = Math.abs(v.y - 1.672); if (v.z > 0.055 && ex < 0.013 && ey < 0.008) return [0.03, 0.02, 0.015]; if (v.z > 0.05 && ex < 0.02 && Math.abs(v.y - 1.7) < 0.007) return [0.16, 0.09, 0.04]; if (v.z > 0.07 && Math.abs(v.x) < 0.024 && Math.abs(v.y - 1.61) < 0.008) return [0.42, 0.13, 0.1]; if (v.z > 0.02) return [0.60, 0.30, 0.175]; }
    return [0.56, 0.275, 0.15]; }), 0);
  add(rig(skinMesh((x, y, z) => { const flare = 0.012 + 0.03 * clamp((0.95 - y) / 0.4, 0, 1) + 0.005 * noise(x * 26 + 90, y * 9 + z * 20 + 90, 256, 256); return Math.max(low(x, y, z) - flare, y - 1.0 - 0.02 * z, 0.565 - y); }, [-0.26, 0.52, -0.2], [0.26, 1.04, 0.2], 0.0125), () => [1, 1, 1]), 1);
  add(rig(skinMesh((x, y, z) => { const lock = 0.013 * noise(x * 34 + 90, z * 22 + y * 14 + 90, 256, 256) + 0.008 * noise(x * 70 + 90, z * 40 + y * 30, 256, 256), hair = headF(x, y, z) - 0.024 - lock; return Math.max(hair, 1.725 - y - Math.max(0, 0.03 - z) * 2.1, 1.60 - y - lock, z - 0.085 - lock); }, [-0.15, 1.52, -0.17], [0.15, 1.86, 0.15], 0.0085), () => [1, 1, 1], HEA), 2);

  // board: a pulled-in shortboard with a lifted nose
  { const L = 1.88, NU = 56, NV = 20, bp = [], ix = [];
    for (let i = 0; i <= NU; i++) for (let j = 0; j <= NV; j++) { const u = i / NU, a = (j / NV) * Math.PI * 2, tail = u > 0.94 ? 1 - ((u - 0.94) / 0.06) ** 3 * 0.55 : 1, w = 0.255 * Math.min(1, Math.pow(Math.sin(Math.PI * Math.min(0.93, 0.03 + u * 0.9) ** 0.9), 0.66)) * tail * Math.min(1, Math.pow(u * 9, 0.62)), th = 0.033 * Math.pow(Math.sin(Math.PI * clamp(u * 0.94 + 0.02, 0, 1)), 0.45), ro = 0.62 * Math.max(0, 0.42 - u) ** 2.3 + 0.22 * Math.max(0, u - 0.62) ** 2; const ca = Math.cos(a), sa = Math.sin(a); bp.push(Math.sign(ca) * Math.abs(ca) ** 0.8 * w, sa * th * (sa > 0 ? 0.75 : 1) + ro, (u - 0.5) * L); if (i < NU && j < NV) { const k = i * (NV + 1) + j, m = k + NV + 1; ix.push(k, k + 1, m, k + 1, m + 1, m); } }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(bp, 3)); g.setIndex(ix); g.computeVertexNormals(); add(g, 3, false);
    const s = new THREE.Shape(); s.moveTo(-0.055, 0.02); s.quadraticCurveTo(0.0, -0.08, 0.085, -0.115); s.quadraticCurveTo(0.05, -0.05, 0.055, 0.02);
    for (const [x, z] of [[-0.12, 0.58], [0.12, 0.58], [0, 0.74]]) { const f = add(new THREE.ShapeGeometry(s), 3, false); f.rotation.y = -Math.PI / 2; f.position.set(x, 0.0, z); } }

  const joint = (a, c, l1, l2, pole) => { const d = c.clone().sub(a); let n = d.length(); const max = (l1 + l2) * 0.996; if (n > max) { c.copy(a).addScaledVector(d, max / n); n = max; } d.normalize(); const x = (l1 * l1 - l2 * l2 + n * n) / (2 * n), h = Math.sqrt(Math.max(0, l1 * l1 - x * x)), p = pole.clone().addScaledVector(d, -pole.dot(d)).normalize(); return a.clone().addScaledVector(d, x).addScaledVector(p, h); };
  const set = (i, head, dir, hint) => bones.value[i].multiplyMatrices(frame(dir, hint).setPosition(head), INV[i]);
  const rot = (deg) => V(Math.cos(deg), 0, Math.sin(deg)); // 0 = right rail, -90 degrees = nose

  // every body part chases its target on its own spring, so nothing ever moves in lockstep
  const springs = {}; const spring = (key, target, stiff, damp, dt) => { const s = (springs[key] ||= { x: target.clone(), v: V() }), n = Math.max(1, Math.ceil(dt / 0.012)), h = dt / n; for (let i = 0; i < n; i++) { s.v.addScaledVector(target.clone().sub(s.x), stiff * h).multiplyScalar(Math.exp(-damp * h)); s.x.addScaledVector(s.v, h); } return s.x.clone(); };

  /** m: crouch 0-1, turn -1..1 (left = -), air 0-1, grab 0-1, tube 0-1, stand 0-1, stroke (paddle phase), t, push (g-force), look (-1..1) */
  function pose(m, dt) {
    const st = m.stand, L = (a, b) => a.lerp(b, st), k = m.crouch, br = Math.sin(m.t * 1.9) * 0.006;
    const hip = spring("hip", L(V(0, 0.20, 0.30), V(-0.10 - 0.10 * k + m.turn * 0.13, 0.80 - 0.36 * k + br, 0.07 + 0.05 * k - 0.04 * m.turn)), 150, 15, dt);
    const spine = spring("spine", L(V(0, 0.16 + 0.03 * Math.sin(m.stroke * 2), -1), V(0.18 + 0.40 * k + m.turn * 0.38, 1, -0.20 - 0.22 * k + 0.16 * m.air)), 110, 13, dt).normalize();
    const hipF = spring("hipF", L(V(0, -1, -0.05), rot(-0.42 - 0.25 * m.turn)), 120, 14, dt), chF = spring("chF", L(V(0.1 * Math.sin(m.stroke), -1, -0.1), rot(-0.85 - 0.55 * m.turn - 0.25 * m.air)), 85, 11, dt), look = spring("look", L(V(m.look * 0.4, 0.12, -1), V(0.1 + 0.75 * m.look, -0.12 - 0.12 * m.air, -1)), 70, 12, dt).normalize();
    const pelUp = spine.clone().lerp(L(V(0, 0, -1), UP.clone()), 0.45).normalize(), mid = hip.clone().addScaledVector(pelUp, 0.10), chest = mid.clone().addScaledVector(spine, 0.19), spine2 = spine.clone().addScaledVector(L(V(0, 0.55, 0), V(0.0, 0.12, -0.1)), 1).normalize(), neck = chest.clone().addScaledVector(spine2, 0.31);
    set(PEL, hip, pelUp, hipF); set(ABD, mid, spine, hipF.clone().add(chF)); set(CHE, chest, spine2, chF);
    const headUp = L(V(0, 1, 0.2), V(0, 1, 0)).addScaledVector(spine2, 0.55).normalize(); headUp.addScaledVector(look, -headUp.dot(look) * 0.9).normalize(); set(HEA, neck, headUp, look);
    const cX = spine2.clone().cross(chF).normalize(), cZ = cX.clone().cross(spine2), pX = pelUp.clone().cross(hipF).normalize();
    for (const s of [1, -1]) { // left (front) side, right (back) side
      const foot = s > 0 ? -0.40 : 0.36, toeS = rot(s > 0 ? -0.62 : -0.12), ankle = L(V(-0.10 * s, 0.09, 1.02), V(-0.075, 0.105, foot)), toe = L(V(0, -0.35, 1), toeS.clone()).normalize();
      const hj = hip.clone().addScaledVector(pX, 0.09 * s).addScaledVector(pelUp, -0.03), knee = joint(hj, ankle, 0.40, 0.41, L(V(0, -1, 0), s > 0 ? V(1, 0.3, -0.75) : V(0.9, 0.2, -0.65 - 0.3 * k)));
      set(LEG[s][0], hj, knee.clone().sub(hj), hipF.clone().add(toeS)); set(LEG[s][1], knee, ankle.clone().sub(knee), toe); set(LEG[s][2], ankle.clone().add(V(0, -0.03, 0)), toe.clone().add(V(0, -0.16, 0)), UP);
      const sj = chest.clone().addScaledVector(spine2, 0.19).addScaledVector(cX, 0.19 * s).addScaledVector(cZ, -0.012), w = 0.03 * Math.sin(m.t * 2.3 + s);
      const ph = m.stroke + (s > 0 ? 0 : Math.PI), paddle = V(-(0.30 + 0.05 * Math.cos(ph)) * s, 0.13 + 0.30 * Math.sin(ph), sj.z - 0.10 - 0.48 * Math.cos(ph));
      const ride = s > 0 ? sj.clone().add(V(0.10 + 0.10 * k + 0.42 * m.turn, -0.04 - 0.16 * k + 0.32 * m.air - 0.20 * m.turn + w + m.push * 0.10, -0.46 + 0.15 * Math.abs(m.turn))) : sj.clone().add(V(-0.20 - 0.26 * m.turn - 0.25 * m.tube, 0.05 + 0.10 * k + 0.32 * m.air + 0.28 * m.turn - 0.15 * m.tube - w + m.push * 0.14, 0.42 - 0.1 * m.tube));
      if (s < 0) ride.lerp(V(0.27, 0.09, 0.02), m.grab);
      const hand = spring("hand" + s, L(paddle, ride), 95, 10.5, dt), el = joint(sj, hand, 0.25, 0.26, L(V(-1.1 * s, 0.8, 0.1), V(-0.45, -0.75, 0.25 * s)));
      set(ARM[s][0], sj, el.clone().sub(sj), chF); set(ARM[s][1], el, hand.clone().sub(el), chF); const hd = hand.clone().sub(el).normalize(); set(ARM[s][2], hand, hd.clone().add(V(0, -0.1 + 0.25 * m.air, 0)), Math.abs(hd.y) > 0.8 ? V(1, 0, 0) : UP);
    }
  }
  return { root, pose, lit, meshes };
}
