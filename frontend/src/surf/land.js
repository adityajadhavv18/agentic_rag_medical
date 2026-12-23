import * as THREE from "three";
import { tileNoise } from "./noise.js";
import { landVert, landFrag } from "./shaders.js";
import { coast, COAST, smooth } from "./world.js";

const GX = 200, GZ = 400, S = COAST / GZ; // 8 m height grid; x = metres inland, z = along the coast (repeats)
const nA = tileNoise(21), nB = tileNoise(34);
let r = 77; const rnd = () => ((r = (r * 48271) % 2147483647) / 2147483647);

/** Hills first, then thousands of raindrops carve gullies and ridges into them. */
function carve() {
  const H = new Float32Array(GX * GZ), at = (x, z) => x + (((z % GZ) + GZ) % GZ) * GX;
  for (let z = 0; z < GZ; z++) for (let x = 0; x < GX; x++) {
    const d = x * S, u = z / GZ, mass = smooth(-0.35, 0.4, nA(u * 5 + 0.35, 3.3, 5, 64)); let v = 0, a = 1, f = 6, n = 0;
    for (let o = 0; o < 6; o++) { const q = nB(u * f + 4, ((d / COAST) * f) + o * 7, f, 256); v += a * (o < 2 ? 1 - Math.min(1, Math.abs(q) * 1.6) : 0.5 + q * 0.8); n += a; a *= 0.47; f *= 2; }
    const start = 70 + (1 - mass) * 260;
    H[at(x, z)] = smooth(start, start + 460, d) * (90 + 430 * mass) * (0.12 + 0.95 * (v / n) ** 1.7) * (1 - 0.35 * smooth(1000, 1590, d));
  }
  const get = (x, z) => { const i = Math.floor(x), j = Math.floor(z), u = x - i, v = z - j; const a = H[at(i, j)], b = H[at(i + 1, j)], c = H[at(i, j + 1)], d = H[at(i + 1, j + 1)]; return [a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v, (b - a) * (1 - v) + (d - c) * v, (c - a) * (1 - u) + (d - b) * u]; };
  const add = (x, z, m) => { const i = Math.floor(x), j = Math.floor(z), u = x - i, v = z - j; H[at(i, j)] += m * (1 - u) * (1 - v); H[at(i + 1, j)] += m * u * (1 - v); H[at(i, j + 1)] += m * (1 - u) * v; H[at(i + 1, j + 1)] += m * u * v; };
  for (let n = 0; n < 42000; n++) {
    let x = 9 + rnd() * (GX - 12), z = rnd() * GZ, dx = 0, dz = 0, sp = 1, wt = 1, sed = 0;
    for (let i = 0; i < 42; i++) {
      const [h, gx, gz] = get(x, z); dx = dx * 0.12 - gx * 0.88; dz = dz * 0.12 - gz * 0.88; const l = Math.hypot(dx, dz); if (l < 1e-4) break; dx /= l; dz /= l;
      const X = x + dx, Z = z + dz; if (X < 2 || X > GX - 3) break;
      const dh = get(X, Z)[0] - h, cap = Math.max(-dh, 0.05) * sp * wt * 2.2;
      if (sed > cap || dh > 0) { const m = dh > 0 ? Math.min(dh, sed) : (sed - cap) * 0.3; sed -= m; add(x, z, m); } else { const m = Math.min((cap - sed) * 0.28, -dh * 0.5); sed += m; add(x, z, -m); }
      sp = Math.sqrt(Math.max(0.05, sp * sp - dh * 0.35)); sp = Math.min(sp, 4); wt *= 0.965; x = X; z = Z;
    }
  }
  return (d, z) => {
    const q = nA((z / COAST) * 60, d / 46, 60, 256), beach = d < 0 ? d * 0.055 : 2.6 * smooth(0, 42, d) + 1.7 * smooth(38, 70, d) + q * 0.5 * smooth(8, 50, d);
    return beach + (d > 0 && d < (GX - 2) * S ? Math.max(0, get(d / S, (((z / S) % GZ) + GZ) % GZ)[0]) : 0);
  };
}

export function makeLand(uniforms) {
  const height = carve(), NX = 170, NZ = 640, pos = [], col = [], idx = [], c = new THREE.Color(), sand = new THREE.Color(0.50, 0.385, 0.25), dry = new THREE.Color(0.105, 0.108, 0.036), rock = new THREE.Color(0.066, 0.062, 0.042);
  for (let i = 0; i <= NZ; i++) for (let j = 0; j <= NX; j++) {
    const u = j / NX, d = -45 + 125 * u + 1480 * u ** 2.6, z = (i / NZ) * COAST, y = height(d, z), sl = Math.hypot(height(d + 6, z) - y, height(d, z + 6) - y) / 6, k = nA((z / COAST) * 40, d / 80, 40, 256);
    pos.push(d + coast(z), y, z);
    c.setRGB(0.032 + 0.014 * k, 0.074 + 0.026 * k, 0.017); c.lerp(dry, smooth(0.02, 0.5, k) * 0.8); c.lerp(rock, smooth(1.5, 2.6, sl) * 0.75);
    c.lerp(sand, 1 - smooth(3.4, 4.3, y + k * 0.7)); if (d < 0) c.copy(sand).multiplyScalar(0.8);
    col.push(c.r, c.g, c.b);
    if (i < NZ && j < NX) { const a = i * (NX + 1) + j, b = a + NX + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
  }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); g.computeVertexNormals();
  const ground = new THREE.ShaderMaterial({ vertexShader: landVert, fragmentShader: landFrag, uniforms, side: THREE.DoubleSide });
  const trees = (sway, low, leaf) => new THREE.ShaderMaterial({ vertexShader: landVert, fragmentShader: landFrag, uniforms, side: THREE.DoubleSide, defines: { TREES: "", SWAY: sway, LOW: low, LEAF: leaf } });
  const q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), M = (x, y, z, s, sy) => new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), q.setFromAxisAngle(up, rnd() * 6.28), new THREE.Vector3(s, sy, s));
  const palms = [], bush = [];
  for (let i = 0; i < 900; i++) { const z = rnd() * COAST, d = 36 + rnd() ** 1.6 * 75; if (nA((z / COAST) * 24, 9.1, 24, 64) < -0.15) continue; const y = height(d, z); if (y > 2.6 && y < 14) { const s = 0.75 + rnd() * 0.7; palms.push(M(d + coast(z), y - 0.4, z, s, s)); } }
  for (let i = 0; i < 2600; i++) { const z = rnd() * COAST, d = 58 + rnd() ** 1.7 * 520, y = height(d, z); if (y < 4) continue; const s = 3 + rnd() * 4.6; bush.push(M(d + coast(z), y - s * 0.25, z, s, s * (0.8 + rnd() * 0.6))); }
  const sets = [[palmGeo(), trees(".1", ".09", ".5"), palms], [bushGeo(), trees(".05", ".8", "2.1"), bush]], group = new THREE.Group();
  for (let n = 0; n < 3; n++) {
    const part = new THREE.Group(); part.add(new THREE.Mesh(g, ground));
    for (const [geo, mat, list] of sets) { const m = new THREE.InstancedMesh(geo, mat, list.length); list.forEach((t, i) => m.setMatrixAt(i, t)); m.computeBoundingSphere(); part.add(m); }
    group.add(part);
  }
  /** Copies leapfrog along the coast so there is always land ahead and behind. */
  group.userData.scroll = (z) => { const b = Math.floor(z / COAST); group.children.forEach((p, i) => { p.position.z = (b + i - 1) * COAST; }); };
  group.userData.height = (x, z) => height(x - coast(z), z);
  return group;
}

/** Small rock islands out at sea: [x, z, radius, height]. They repeat with the coast. */
export const ROCKS = [[-1500, 500, 34, 30], [-2750, 1500, 60, 62], [-3600, 2700, 44, 38], [-1950, 2350, 26, 20], [-5200, 700, 70, 75], [-4700, 2050, 38, 30]];
export function makeRocks(uniforms) {
  const group = new THREE.Group(), mat = new THREE.ShaderMaterial({ vertexShader: landVert, fragmentShader: landFrag, uniforms, side: THREE.DoubleSide });
  for (const [x, z, R, H] of ROCKS) {
    const g = new THREE.IcosahedronGeometry(1, 28), p = g.attributes.position, c = [], id = R * 3.7;
    for (let i = 0; i < p.count; i++) {
      const X = p.getX(i), Y = p.getY(i), Z = p.getZ(i); let f = 0, a = 0.5, s = 2; for (let o = 0; o < 5; o++) { f += a * (nA(X * s + 40 + id, Z * s + Y * s * 0.7 + 40, 256, 256) + nB(Y * s + 40, X * s + 40 - id, 256, 256)) * 0.6; a *= 0.5; s *= 2.1; }
      const k = 1 + f * 0.75, y = Math.max(-0.35, Y) ** 1 * k * H * (1 + 0.5 * nA(X * 1.3 + id, Z * 1.3 + 9, 256, 256)); p.setXYZ(i, X * k * R * 1.1, y - 2, Z * k * R * (0.75 + 0.3 * Math.sin(id)));
      const v = smooth(0.35, 0.75, Y + f * 0.5) * 0.85; c.push(0.105 * (1 - v) + 0.05 * v, 0.092 * (1 - v) + 0.095 * v, 0.075 * (1 - v) + 0.02 * v);
    }
    g.setAttribute("color", new THREE.Float32BufferAttribute(c, 3)); g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat); m.userData = { x, z }; group.add(m);
  }
  group.userData.scroll = (z) => group.children.forEach((m) => m.position.set(m.userData.x, 0, m.userData.z + Math.round((z - m.userData.z) / COAST) * COAST));
  return group;
}

const V = (x, y, z) => new THREE.Vector3(x, y, z);
function soup() {
  const pos = [], nor = [], col = [];
  return {
    tri(a, b, c, k) { const n = V().subVectors(b, a).cross(V().subVectors(c, a)).normalize(); for (const v of [a, b, c]) { pos.push(v.x, v.y, v.z); nor.push(n.x, n.y, n.z); col.push(...k); } },
    geo() { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); return g; },
  };
}
function palmGeo() {
  const { tri, geo } = soup(), bark = [0.15, 0.115, 0.075], mid = (t) => V(1.8 * t * t, 11 * t, 0);
  for (let i = 0; i < 6; i++) for (let k = 0; k < 6; k++) { const P = (t, a) => mid(t).add(V(Math.cos(a), 0, Math.sin(a)).multiplyScalar(0.26 - 0.13 * t)), a = k * 1.0472, b = a + 1.0472, t = i / 6, u = (i + 1) / 6; tri(P(t, a), P(u, a), P(t, b), bark); tri(P(u, a), P(u, b), P(t, b), bark); }
  const top = mid(1);
  for (let f = 0; f < 15; f++) {
    const a = f * 2.4, dir = V(Math.cos(a), 0, Math.sin(a)), side = V(-dir.z, 0, dir.x), L = 3.7 + (f % 4) * 0.35, lift = 2.4 - (f % 5) * 0.55, at = (t) => top.clone().addScaledVector(dir, L * t * (1 - 0.15 * t)).add(V(0, lift * t - (2.6 + (f % 3) * 0.5) * t * t, 0));
    for (let i = 0; i < 9; i++) { const t = 0.08 + i * 0.1, w = 1.05 * Math.sin(Math.PI * (t * 0.85 + 0.12)), k = [0.042 + 0.025 * t, 0.098 + 0.022 * (f % 2), 0.02]; for (const s of [-1, 1]) tri(at(t), at(t + 0.085), at(t + 0.12).addScaledVector(side, s * w).add(V(0, -0.45 * w, 0)), k); }
  }
  return geo();
}
/** A tree crown: a lumpy dome, no trunk needed at this distance. */
function bushGeo() {
  const g = new THREE.IcosahedronGeometry(1, 3), p = g.attributes.position, c = [], n = [], v = V();
  for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); const k = 1 + 0.42 * nA(v.x * 2.4 + 30, v.z * 2.4 + v.y * 2 + 30, 256, 256) + 0.3 * nB(v.x * 5 + 30, v.y * 5 + v.z * 3 + 30, 256, 256); n.push(v.x, v.y, v.z); v.multiplyScalar(k); if (v.y < -0.3) v.y = -0.3; p.setXYZ(i, v.x, v.y, v.z); const t = Math.max(0, v.y); c.push(0.030 + 0.022 * t, 0.066 + 0.036 * t, 0.015); }
  g.setAttribute("color", new THREE.Float32BufferAttribute(c, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(n, 3)); return g;
}
