import * as THREE from "three";
import { tileNoise } from "./noise.js";
import { landVert, landFrag, palmShadeFrag } from "./shaders.js";
import { makeFireflies } from "./night.js";
import { coast, COAST, smooth, mix } from "./world.js";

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
    const q = nA((z / COAST) * 60, d / 46, 60, 256), beach = d < 0 ? d * 0.055 : 2.6 * smooth(0, 42, d) + 1.7 * smooth(38, 70, d) + q * mix(0.14, 0.5, smooth(48, 75, d)) * smooth(8, 50, d);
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
  const q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), M = (x, y, z, s, sy, turn = rnd() * 6.28) => new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), q.setFromAxisAngle(up, turn), new THREE.Vector3(s, sy, s));
  // trees are kept in blocks along the coast: full detail in the blocks near you, light versions further off
  const CH = 16, BL = COAST / CH, block = () => Array.from({ length: CH }, () => []), palms = [block(), block(), block()], bush = block(), shrub = block(), flies = [];
  const put = (list, z, m) => list[Math.min(CH - 1, Math.floor(z / BL))].push(m), thick = (z) => nA((z / COAST) * 24, 9.1, 24, 64);
  for (let i = 0; i < 1250; i++) { const z = rnd() * COAST, d = 34 + rnd() ** 1.7 * 78; if (thick(z) < -0.22) continue; const y = height(d, z); if (y > 2.4 && y < 14) { const s = 0.8 + rnd() * 0.65; put(palms[rnd() < 0.6 ? 0 : 1], z, M(d + coast(z), y - 0.4, z, s, s)); if (rnd() < 0.3) flies.push([d + coast(z) - 3, y + 0.8 + rnd() * 3, z]); } }
  // a few palms lean far out over the sand, towards the water
  for (let i = 0; i < 70; i++) { const z = (i + rnd() * 0.8) * (COAST / 70), d = 27 + rnd() * 9, s = 0.85 + rnd() * 0.45; put(palms[2], z, M(d + coast(z), height(d, z) - 0.35, z, s, s, Math.PI + (rnd() - 0.5) * 1.7)); }
  for (let i = 0; i < 3600; i++) { const z = rnd() * COAST, d = 66 + rnd() ** 1.7 * 560, y = height(d, z); if (y < 4) continue; const s = 3 + rnd() * 4.6; put(bush, z, M(d + coast(z), y - s * 0.25, z, s, s * (0.8 + rnd() * 0.6))); }
  for (let i = 0; i < 2600; i++) { const z = rnd() * COAST, d = 41 + rnd() ** 1.5 * 34 - 7 * thick(z), y = height(d, z), s = (0.9 + rnd() * 1.5) * (0.75 + smooth(40, 62, d) * 0.9); put(shrub, z, M(d + coast(z), y - 0.15, z, s, s * (0.75 + rnd() * 0.5))); }
  const fine = [palmGeo(0), palmGeo(1), palmGeo(2)], plain = palmGeo(0, true), leafy = shrubGeo(), dome = bushGeo(3), lump = bushGeo(1), palmMat = trees(".1", ".09", ".5"), bushMat = trees(".05", ".8", "2.1"), shrubMat = trees(".12", ".55", ".7");
  const shadeMat = new THREE.ShaderMaterial({ vertexShader: landVert, fragmentShader: palmShadeFrag, uniforms, side: THREE.DoubleSide, defines: { SHADOW: "", SWAY: ".1" }, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendEquation: THREE.MinEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor });
  const group = new THREE.Group(), blocks = [], glow = [];
  const inst = (geo, mat, list) => { const m = new THREE.InstancedMesh(geo, mat, list.length); list.forEach((t, i) => m.setMatrixAt(i, t)); m.computeBoundingSphere(); return m; };
  for (let n = 0; n < 3; n++) {
    const part = new THREE.Group(); part.add(new THREE.Mesh(g, ground));
    for (let b = 0; b < CH; b++) {
      const near = [], far = [], all = palms.flatMap((p) => p[b]); palms.forEach((p, i) => { if (p[b].length) { near.push(inst(fine[i], palmMat, p[b])); const sh = inst(fine[i], shadeMat, p[b]); sh.boundingSphere.radius += 40; sh.renderOrder = 3; near.push(sh); } });
      if (all.length) far.push(inst(plain, palmMat, all)); if (shrub[b].length) near.push(inst(leafy, shrubMat, shrub[b])); if (shrub[b].length) far.push(inst(lump, bushMat, shrub[b])); if (bush[b].length) { near.push(inst(dome, bushMat, bush[b])); far.push(inst(lump, bushMat, bush[b])); }
      part.add(...near, ...far); blocks.push({ part, z: (b + 0.5) * BL, near, far });
    }
    const f = makeFireflies(uniforms, flies); f.frustumCulled = false; f.renderOrder = 7; glow.push(f); part.add(f); group.add(part);
  }
  /** Copies leapfrog along the coast so there is always land ahead and behind. */
  group.userData.scroll = (z) => { const b = Math.floor(z / COAST); group.children.forEach((p, i) => { p.position.z = (b + i - 1) * COAST; }); };
  group.userData.detail = (x, z, night) => { for (const b of blocks) { const close = Math.hypot(b.part.position.z + b.z - z, Math.max(0, 40 + coast(z) - x)) < 520; for (const m of b.near) m.visible = close; for (const m of b.far) m.visible = !close; } for (const f of glow) f.visible = night; };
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
/** kind 0 = tall, 1 = curved, 2 = leaning out over the beach. `plain` = far fewer leaves, for the distance. */
function palmGeo(kind, plain) {
  const { tri, geo } = soup(), bark = [0.15, 0.115, 0.075], mid = [(t) => V(1.8 * t * t, 11.5 * t, 0), (t) => V(4.2 * t ** 1.4, 9.6 * t - 0.8 * t * t, 0), (t) => V(8.8 * t ** 0.9, 1.5 * t + 3.6 * t ** 2.6, 0)][kind], rings = plain ? 4 : 9, sides = plain ? 4 : 6;
  for (let i = 0; i < rings; i++) for (let k = 0; k < sides; k++) { const P = (t, a) => { const c = mid(t), d = mid(t + 0.02).sub(mid(Math.max(0, t - 0.02))).normalize(), e = V(0, 0, 1), f = V().crossVectors(e, d), w = 0.27 - 0.13 * t + 0.12 * Math.exp(-t * 14) + (plain ? 0 : 0.012 * (i % 2)); return c.addScaledVector(e, Math.sin(a) * w).addScaledVector(f, Math.cos(a) * w); }, s = (Math.PI * 2) / sides, a = k * s, b = a + s, t = i / rings, u = (i + 1) / rings; tri(P(t, a), P(u, a), P(t, b), bark); tri(P(u, a), P(u, b), P(t, b), bark); }
  const top = mid(1), fronds = plain ? 9 : 19, leaves = plain ? 4 : 13;
  for (let f = 0; f < fronds; f++) {
    const a = f * 2.4, dir = V(Math.cos(a), 0, Math.sin(a)), side = V(-dir.z, 0, dir.x), L = 3.9 + (f % 4) * 0.38, lift = 2.9 - (f / fronds) * 3.3, sag = 2.5 + (f % 3) * 0.55, at = (t) => top.clone().addScaledVector(dir, L * t * (1 - 0.17 * t)).add(V(0, lift * t - sag * t * t, 0));
    for (let i = 0; i < leaves; i++) { const st = 0.92 / leaves, t = 0.06 + i * st, w = 1.12 * Math.sin(Math.PI * (t * 0.83 + 0.13)), k = [0.040 + 0.030 * t, 0.096 + 0.024 * (f % 2), 0.02]; for (const s of [-1, 1]) tri(at(t), at(t + st * (plain ? 1 : 0.78)), at(t + st * 1.5 + 0.03).addScaledVector(side, s * w).add(V(0, -0.42 * w - 0.1 * ((i * 7 + f) % 3), 0)), k); }
  }
  return geo();
}
/** Undergrowth: a low mound of separate leaves, so the edge of the beach is not made of smooth blobs. */
function shrubGeo() {
  const { tri, geo } = soup(), up = V(0, 1, 0);
  for (let i = 0; i < 150; i++) {
    const y = 1 - (i + 0.5) / 150, a = i * 2.39996, q = Math.sqrt(1 - y * y), out = V(q * Math.cos(a), y * 0.9 + 0.08, q * Math.sin(a)), k = 0.72 + 0.36 * rnd(), c = out.clone().multiplyScalar(k), dir = out.clone().add(V(rnd() - 0.5, rnd() * 0.7, rnd() - 0.5)).normalize(), side = V().crossVectors(dir, up).normalize().multiplyScalar(0.075 + 0.05 * rnd()), l = 0.26 + 0.24 * rnd(), m = c.clone().addScaledVector(dir, l * 0.45), e = c.clone().addScaledVector(dir, l).add(V(0, -0.09, 0)), t = rnd(), g = [0.032 + 0.030 * t * y, 0.080 + 0.055 * t * (0.4 + y), 0.016 + 0.012 * t];
    tri(c, m.clone().add(side), e, g); tri(c, e, m.clone().sub(side), g);
  }
  return geo();
}
/** A tree crown: a lumpy dome, no trunk needed at this distance. */
function bushGeo(detail) {
  const g = new THREE.IcosahedronGeometry(1, detail), p = g.attributes.position, c = [], n = [], v = V();
  for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); const k = 1 + 0.42 * nA(v.x * 2.4 + 30, v.z * 2.4 + v.y * 2 + 30, 256, 256) + 0.3 * nB(v.x * 5 + 30, v.y * 5 + v.z * 3 + 30, 256, 256); n.push(v.x, v.y, v.z); v.multiplyScalar(k); if (v.y < -0.3) v.y = -0.3; p.setXYZ(i, v.x, v.y, v.z); const t = Math.max(0, v.y); c.push(0.030 + 0.022 * t, 0.066 + 0.036 * t, 0.015); }
  g.setAttribute("color", new THREE.Float32BufferAttribute(c, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(n, 3)); return g;
}
