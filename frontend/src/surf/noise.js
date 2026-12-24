import * as THREE from "three";

/** Repeating 2D gradient noise. */
export function tileNoise(seed) {
  const G = new Float32Array(512);
  let r = seed * 16807 + 11;
  const rnd = () => ((r = (r * 48271) % 2147483647) / 2147483647);
  for (let i = 0; i < 256; i++) { const a = rnd() * 6.2832; G[i * 2] = Math.cos(a); G[i * 2 + 1] = Math.sin(a); }
  const P = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [P[i], P[j]] = [P[j], P[i]]; }
  const f = (t) => t * t * t * (t * (t * 6 - 15) + 10);
  return (x, y, px, py) => { // px, py = repeat length in cells
    const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    const g = (ix, iy, dx, dy) => {
      const a = ((ix % px) + px) % px, b = ((iy % py) + py) % py, h = P[(P[a & 255] + b) & 255] * 2;
      return G[h] * dx + G[h + 1] * dy;
    };
    const u = f(xf), v = f(yf);
    const a = g(xi, yi, xf, yf), b = g(xi + 1, yi, xf - 1, yf), c = g(xi, yi + 1, xf, yf - 1), d = g(xi + 1, yi + 1, xf - 1, yf - 1);
    return (a + (b - a) * u + (c + (d - c) * u - a - (b - a) * u) * v) * 1.5;
  };
}

const tex = (d, N, mips = true) => {
  const t = new THREE.DataTexture(d, N, N, THREE.RGBAFormat);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = mips; t.anisotropy = 2; t.needsUpdate = true; return t;
};
const q8 = (v) => Math.max(0, Math.min(255, Math.round(v * 255)));

/** Distance to the nearest of a set of repeating random points: high along the walls between cells, like foam. */
function cells(N, n, seed, warp) {
  let r = seed; const rnd = () => ((r = (r * 48271) % 2147483647) / 2147483647), P = new Float32Array(n * n * 2), out = new Float32Array(N * N);
  for (let i = 0; i < P.length; i++) P[i] = rnd();
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const w = warp(x / N, y / N), px = (x / N) * n + w[0] * n, py = (y / N) * n + w[1] * n, cx = Math.floor(px), cy = Math.floor(py); let m = 9, m2 = 9;
    for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) {
      const k = ((((cy + j) % n) + n) % n) * n + ((((cx + i) % n) + n) % n), dx = cx + i + P[k * 2] - px, dy = cy + j + P[k * 2 + 1] - py, d = dx * dx + dy * dy;
      if (d < m) { m2 = m; m = d; } else if (d < m2) m2 = d;
    }
    out[y * N + x] = Math.min(1, Math.sqrt(m)) * 0.75 + (1 - Math.min(1, (Math.sqrt(m2) - Math.sqrt(m)) * 2.2)) * 0.35;
  }
  return out;
}

/** One texture feeds every surface: R = soft noise, GB = its slope, A = foam lace. */
export function noiseTexture() {
  const N = 512, n1 = tileNoise(3), n2 = tileNoise(8), h = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let v = 0, a = 0.5, f = 6; for (let o = 0; o < 6; o++) { v += a * n1((x / N) * f + o * 3, (y / N) * f, f, f); a *= 0.52; f *= 2; } h[y * N + x] = v; }
  const warp = (u, v) => [0.035 * n2(u * 5, v * 5, 5, 5) + 0.014 * n2(u * 15, v * 15 + 3, 15, 15), 0.035 * n2(u * 5 + 2, v * 5 + 2, 5, 5) + 0.014 * n2(u * 15 + 5, v * 15, 15, 15)];
  const a = cells(N, 9, 91, warp), b = cells(N, 21, 17, warp), c = cells(N, 47, 53, warp), d = new Uint8Array(N * N * 4);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x, dx = h[y * N + ((x + 1) % N)] - h[y * N + ((x + N - 1) % N)], dy = h[((y + 1) % N) * N + x] - h[((y + N - 1) % N) * N + x];
    d[i * 4] = q8(h[i] * 0.85 + 0.5); d[i * 4 + 1] = q8(dx * 5 + 0.5); d[i * 4 + 2] = q8(dy * 5 + 0.5); d[i * 4 + 3] = q8((a[i] * 0.42 + b[i] * 0.34 + c[i] * 0.24) * 1.05 + h[i] * 0.22);
  }
  return tex(d, N);
}

/** Four torn puffs of spray: R = thickness, G = how much sun reaches it. */
export function puffTexture() {
  const N = 256, H = N / 2, n = tileNoise(44), d = new Uint8Array(N * N * 4), D = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const u = ((x % H) + 0.5) / H - 0.5, v = ((y % H) + 0.5) / H - 0.5, k = Math.floor(x / H) + 2 * Math.floor(y / H); let f = 0, a = 0.55, s = 3.2;
    for (let o = 0; o < 5; o++) { f += a * n(u * s + k * 13 + 20, v * s + o * 7 + 20, 256, 256); a *= 0.58; s *= 2.05; }
    const r = Math.hypot(u, v) * 2; D[y * N + x] = Math.max(0, Math.min(1, (0.74 - r + f * 1.35) * 1.25)) * Math.max(0, Math.min(1, (1 - r) * 4));
  }
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0; for (let i = 1; i < 6; i++) { const X = x - i * 4, Y = y + i * 4; if (Math.floor(X / H) === Math.floor(x / H) && Math.floor(Y / H) === Math.floor(y / H) && X >= 0 && Y < N) s += D[Y * N + X]; }
    const i = y * N + x; d[i * 4] = q8(D[i] ** 1.3); d[i * 4 + 1] = q8(Math.exp(-s * 0.42)); d[i * 4 + 3] = 255;
  }
  return tex(d, N);
}
