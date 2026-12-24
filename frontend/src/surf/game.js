import * as THREE from "three";
import { water, front, state, face, toWorld, toFlat, coast, smooth, mix, LAM, C, PEEL, PEAKS, HALF } from "./world.js";
import * as S from "./shaders.js";
import { noiseTexture, puffTexture } from "./noise.js";
import { makeLand, makeRocks, ROCKS } from "./land.js";
import { galaxyFrag, discFrag, GALAXY, nebulaFrag, galaxyFrame, makeStars, skyDir } from "./night.js";
import { makeSurfer } from "./surfer.js";
import { makeAudio } from "./audio.js";
import { makeUi } from "./ui.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), damp = (a, b, k, dt) => mix(b, a, Math.exp(-k * dt));
const vec = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), wrap = (a) => a - Math.PI * 2 * Math.round(a / (Math.PI * 2)), R = (a = 1) => (Math.random() - 0.5) * 2 * a;
const VIEWS = [{ name: "Follow", dist: 8.2, high: 0.24 }, { name: "Close", dist: 4.6, high: 0.16 }, { name: "Wide", dist: 17, high: 0.3 }, { name: "Drone", dist: 34, high: 0.62 }];

/** Puts the game inside `host` (any sized element). Returns { ready, dispose }. */
export function mountSurf(host, { onExit, night: startNight } = {}) {
  const calmMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
  renderer.autoClear = false; renderer.setClearColor(0x0a2a3c, 1); const canvas = renderer.domElement; host.appendChild(canvas);
  Object.assign(canvas.style, { position: "absolute", inset: 0, width: "100%", height: "100%", touchAction: "none", display: "block" });

  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(60, 1, 0.25, 12000), daySun = vec(-0.70, 0.47, -0.54).normalize(), sun = daySun.clone(), noise = noiseTexture();
  const rtOpts = { type: THREE.HalfFloatType, depthBuffer: false }, tile = (n) => new THREE.WebGLRenderTarget(n, n, { ...rtOpts, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 });
  const rip = [tile(256), tile(256)], shadeRt = new THREE.WebGLRenderTarget(256, 256, { depthBuffer: false });
  const WS = 110, wakes = [0, 1].map(() => new THREE.WebGLRenderTarget(1024, 1024, rtOpts));
  const u = {
    uSun: { value: sun }, uKey: { value: vec(1, 0.81, 0.58) }, uNight: { value: 0 }, uMoon: { value: 1 }, uGal: { value: null }, uNeb: { value: null }, uGalM: { value: galaxyFrame() }, uPx: { value: 1 }, uDisc: { value: null }, uSpin: { value: 0 }, uMa: { value: [0, 1, 2].map(() => vec(0, 1, 0)) }, uMb: { value: [0, 1, 2].map(() => vec(0, 1, 0.1)) }, uMk: { value: [0, 1, 2].map(() => new THREE.Vector2()) }, uNoise: { value: noise }, uT: { value: 0 }, uZ: { value: 0 }, uClouds: { value: null }, uFade: { value: 0 }, uD1: { value: rip[0].texture }, uD2: { value: rip[1].texture },
    uWake: { value: null }, uWakeC: { value: vec(0, 0, WS) }, uShade: { value: shadeRt.texture }, uShadeM: { value: new THREE.Matrix4() }, uRocks: { value: ROCKS.map(() => new THREE.Vector4()) }, uPuff: { value: puffTexture() },
  };

  // ------------------------------------------------ the sea: one shaped strip per swell, fine nearby and coarse far away
  const strip = (cols, rows, count, lite, lip) => {
    const G = [], I = [], c = []; cols.forEach((n, s) => { for (let i = 0; i <= n; i++) c.push([s, i / n]); });
    for (const z of rows) for (const [s, q] of c) G.push(s, q, z);
    for (let i = 0; i < rows.length - 1; i++) for (let j = 0; j < c.length - 1; j++) { if (c[j][0] !== c[j + 1][0]) continue; const a = i * c.length + j; I.push(a, a + c.length, a + 1, a + 1, a + c.length, a + c.length + 1); }
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute("grid", new THREE.Float32BufferAttribute(G, 3)); g.setIndex(I); g.instanceCount = 0;
    g.setAttribute("aF", new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4)); g.setAttribute("aN", new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4));
    const m = new THREE.Mesh(g, seaMat(lite, lip)); m.frustumCulled = false; scene.add(m); g.userData = { per: I.length / (rows.length - 1), rows }; return g;
  };
  const seaMat = (lite, lip) => new THREE.ShaderMaterial({ vertexShader: S.waterVert, fragmentShader: S.waterFrag, uniforms: u, side: THREE.DoubleSide, defines: { ...(lite && { LITE: "" }), ...(lip && { LIP: "" }) } });
  const rows = (n, near, far) => Array.from({ length: n + 1 }, (_, i) => { const t = (i / n) * 2 - 1; return Math.sign(t) * (near * Math.abs(t) + far * Math.abs(t) ** 4.2); });
  // the throwing lip is drawn separately from the solid water, see LIP in shaders.js
  const seaNear = strip([34, -1, -1, 44, 24], rows(280, 95, 5200), 4), seaFar = strip([9, -1, -1, 10, 6], rows(90, 160, 5200), 70, true), lipNear = strip([-1, 14, 18, -1, -1], rows(280, 95, 5200), 4, false, true), lipFar = strip([-1, 3, 4, -1, -1], rows(90, 160, 5200), 70, true, true);
  const land = makeLand(u), rocks = makeRocks(u); scene.add(land, rocks);
  const surfer = makeSurfer(u); surfer.root.scale.setScalar(1.06); scene.add(surfer.root);
  { const m = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), new THREE.ShaderMaterial({ vertexShader: S.skyVert, fragmentShader: S.skyFrag, uniforms: u, defines: { DOME: "" }, side: THREE.BackSide, depthWrite: false })); m.frustumCulled = false; m.renderOrder = 5; scene.add(m); }
  const stars = makeStars(u); scene.add(stars);

  // ------------------------------------------------ off-screen pictures: clouds (once), ripples, board track, surfer's shadow
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)), qs = new THREE.Scene(), flat = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1); quad.frustumCulled = false; qs.add(quad);
  const pass = (fragmentShader, uniforms) => new THREE.ShaderMaterial({ vertexShader: S.quadVert, fragmentShader, uniforms, depthTest: false, depthWrite: false });
  const paint = (mat, rt) => { quad.material = mat; renderer.setRenderTarget(rt); renderer.render(qs, flat); };
  // The skies are heavy to paint, so each is painted once, one small tile per frame: the one on show first, the other afterwards.
  const small = matchMedia("(pointer: coarse)").matches, skyJob = (frag, w, h, nx, ny, wrap, use) => { const t = new THREE.WebGLRenderTarget(w, h, { ...rtOpts, wrapS: wrap ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping, generateMipmaps: false, minFilter: THREE.LinearMipmapLinearFilter }); t.scissorTest = true; return { rt: t, mat: pass(frag, { uSun: { value: daySun } }), w, h, nx, ny, use, n: 0, all: nx * ny }; };
  const skies = { day: [skyJob(S.cloudFrag, 3072, 1024, 12, 4, true, "uClouds")], night: [skyJob(galaxyFrag, small ? 512 : 1024, small ? 512 : 1024, 2, 2, false, "uGal"), skyJob(discFrag, small ? 1024 : 2048, small ? 1024 : 2048, 6, 4, false, "uDisc"), skyJob(nebulaFrag, small ? 1024 : 2048, small ? 512 : 1024, 6, 2, true, "uNeb")] };
  for (const k of ["uClouds", "uGal", "uDisc", "uNeb"]) u[k].value = noise;
  const painted = (k) => skies[k].every((j) => j.n >= j.all), skyReady = () => painted(night ? "night" : "day"), allPainted = () => painted("day") && painted("night");
  function paintSky() {
    const j = [...skies[night ? "night" : "day"], ...skies[night ? "day" : "night"]].find((x) => x.n < x.all); if (!j) return;
    const w = j.w / j.nx, h = j.h / j.ny; j.rt.scissor.set(Math.floor((j.n % j.nx) * w), Math.floor(Math.floor(j.n / j.nx) * h), Math.ceil(w) + 1, Math.ceil(h) + 1);
    if (j.n === j.all - 1) j.rt.texture.generateMipmaps = true;
    paint(j.mat, j.rt); if (++j.n === j.all) u[j.use].value = j.rt.texture;
  }

  // ------------------------------------------------ day and night
  let night = !!startNight, moonAz = -34, moonEl = 12, ridgeN = 0;
  /** How high the mountains stand above the sea in one direction, in degrees. */
  function ridgeAt(az) { const a = (az * Math.PI) / 180, dx = Math.cos(a), dz = Math.sin(a); let m = 0; for (let l = 60; l < 5200; l = l * 1.035 + 6) { const x = cam.position.x + dx * l, z = cam.position.z + dz * l; m = Math.max(m, (land.userData.height(x, z) - cam.position.y) / l); if (x > 1900) break; } return (Math.atan(m) * 180) / Math.PI; }
  const moonRest = () => clamp((ridgeAt(moonAz - 1.5) + ridgeAt(moonAz) + ridgeAt(moonAz + 1.5)) / 3 + 1.5, 4.5, 19);
  /** The moon starts just clear of a nearby ridge and then keeps to the skyline as you travel, so it never gets lost behind the land. */
  function moon(dt, snap) {
    if (!night) return;
    if (snap) { let best = 1e9; for (let a = -60; a <= -36; a += 2) { const s = Math.abs(ridgeAt(a) - 13) + 0.14 * Math.abs(a + 48); if (s < best) { best = s; moonAz = a; } } moonEl = moonGoal = moonRest(); }
    else if (ridgeN++ % 40 === 0) moonGoal = moonRest();
    moonEl = damp(moonEl, moonGoal, 0.05, dt); skyDir(moonAz, moonEl, sun);
  }
  let moonGoal = 12;
  function setNight(v) {
    night = !!v; u.uNight.value = post.uniforms.uNight.value = night ? 1 : 0; stars.visible = night; if (night) u.uKey.value.set(0.26, 0.29, 0.42); else { u.uKey.value.set(1, 0.81, 0.58); sun.copy(daySun); }
    moon(0, true); post.uniforms.uDim.value = 0; ui.night(night);
  }
  // Shooting stars: now and then a long one across the sky, and between them small faint ones that slip out of the galaxy.
  const TURN = 240; // seconds for Andromeda to turn once
  const gM = galaxyFrame().elements, gAt = (x, y) => vec(GALAXY.x + gM[0] * x + gM[1] * y, GALAXY.y + gM[3] * x + gM[4] * y, GALAXY.z + gM[6] * x + gM[7] * y).normalize();
  const mets = [0, 1, 2].map((i) => ({ t: 1, wait: [9, 3, 7][i], life: 1, tail: 0.42, a: vec(), b: vec() }));
  function meteors(dt) {
    if (!night) return;
    mets.forEach((m, i) => {
      if (m.t >= 1 && (m.wait -= dt) < 0) {
        m.t = 0;
        if (!i) { const az = -82 + R(55), el = 22 + Math.random() * 26, s = Math.random() < 0.5 ? -1 : 1; m.wait = 14 + Math.random() * 18; m.life = 0.95; m.a = skyDir(az, el); m.b = skyDir(az + s * (14 + Math.random() * 12), el - 7 - Math.random() * 7); }
        else { // starts on the disc and heads outwards
          const a = Math.random() * 6.283, r = 0.12 + Math.random() * 0.22, l = 0.13 + Math.random() * 0.12, x = Math.cos(a) * r, y = Math.sin(a) * r * 0.45 + x * 0.35, d = a + R(0.35); m.wait = 8 + Math.random() * 11; m.life = 1.3 + Math.random() * 0.6; m.a = gAt(x, y); m.b = gAt(x + Math.cos(d) * l, y + Math.sin(d) * l); }
      }
      const k = u.uMk.value[i]; if (m.t >= 1) return void k.set(0, 1);
      m.t += dt / m.life; const h = Math.min(1, m.t); u.uMb.value[i].lerpVectors(m.a, m.b, h).normalize(); u.uMa.value[i].lerpVectors(m.a, m.b, Math.max(0, h - m.tail)).normalize(); k.set(Math.sin(Math.PI * h) * (i ? 0.55 : 2.2), i ? 2.6e6 : 1.6e6);
    });
  }
  let seed = 9; const rnd = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
  /** Random small waves with a wind direction; each one keeps the speed physics gives a wave of its length. */
  const ripples = rip.map((rt, n) => {
    const size = [61, 8.3][n], w = []; while (w.length < S.RIPPLES) { const m = Math.round(2 + rnd() ** 1.6 * 24), a = 0.25 + R(1) * rnd() * 1.5, i = Math.round(Math.cos(a) * m), j = Math.round(Math.sin(a) * m); if (!i && !j) continue; const l = Math.hypot(i, j), k = (6.2832 * l) / size; w.push({ v: new THREE.Vector4(i, j, (n ? 0.075 : 0.064) * (0.6 + 0.8 * rnd()), 0), o: Math.sqrt(9.8 * k + 0.00007 * k ** 3), p: rnd() * 6.28 }); }
    return { rt, w, mat: pass(S.rippleFrag, { uW: { value: w.map((x) => x.v) } }) };
  });
  const wakeMat = pass(S.wakeFrag, { uPrev: { value: null }, uShift: { value: new THREE.Vector2() }, uA: { value: new THREE.Vector2() }, uB: { value: new THREE.Vector2() }, uPen: { value: new THREE.Vector4() }, uDt: { value: 0 }, uSize: { value: WS } });
  const wc = { x: 0, z: 0, i: 0, lx: 0, lz: 0, fresh: true };
  const shadeCam = new THREE.OrthographicCamera(-3.2, 3.2, 3.2, -3.2, 0.1, 60), masks = surfer.meshes.map((m) => new THREE.ShaderMaterial({ vertexShader: S.bodyVert, fragmentShader: S.bodyFrag, uniforms: m.material.uniforms, defines: { ...m.material.defines, MASK: "" }, side: THREE.DoubleSide, depthTest: false }));
  const shadeScene = new THREE.Scene(); surfer.meshes.forEach((m, i) => { const c = new THREE.Mesh(m.geometry, masks[i]); c.matrixAutoUpdate = false; c.frustumCulled = false; c.userData.src = m; shadeScene.add(c); });

  // ------------------------------------------------ spray
  const PN = 5200, P = Array.from({ length: PN }, () => ({ life: 0, max: 1, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, size: 1, grow: 0, a: 0, lit: 1, seed: 0, g: 9 })), pg = new THREE.InstancedBufferGeometry(); let next = 0;
  pg.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); pg.setIndex([0, 1, 2, 0, 2, 3]);
  const iP = new THREE.InstancedBufferAttribute(new Float32Array(PN * 3), 3), iV = new THREE.InstancedBufferAttribute(new Float32Array(PN * 3), 3), iD = new THREE.InstancedBufferAttribute(new Float32Array(PN * 4), 4); for (const a of [iP, iV, iD]) a.setUsage(THREE.DynamicDrawUsage);
  pg.setAttribute("iP", iP).setAttribute("iV", iV).setAttribute("iD", iD);
  { const m = new THREE.Mesh(pg, new THREE.ShaderMaterial({ vertexShader: S.sprayVert, fragmentShader: S.sprayFrag, uniforms: u, transparent: true, depthWrite: false, side: THREE.DoubleSide })); m.frustumCulled = false; m.renderOrder = 10; scene.add(m); }
  const emit = (o) => Object.assign(P[(next = (next + 1) % PN)], { life: o.max, seed: Math.random(), grow: 0, g: 9, lit: 1 }, o);

  // ------------------------------------------------ state
  const G = { mode: "menu", t: 400, x: 0, y: 0, z: 0, yaw: 0, v: 12, vy: 0, turn: 0, air: null, hop: false, idle: 0, crouch: 0.4, land: 0, tube: 0, tubeT: 0, wet: 0, carve: 0, stand: 1, stroke: 0, push: 0, left: Infinity, tubeSum: 0, bestAir: 0, warm: 1, spot: "wave", w: null };
  const pos = vec(), nrm = vec(0, 1, 0), fwd = vec(0, 0, -1), eye = vec(), aim = vec(), orbit = { yaw: 0, high: 0, zoom: 1, idle: 9, view: 0 }; let camYaw = -Math.PI / 2, fov = 60, roll = 0;
  const at = (x, z) => water(x, z, G.t);
  const slope = (x, z, y) => { const e = 0.45; return vec(-(at(x + e, z).y - y) / e, 1, -(at(x, z + e).y - y) / e).normalize(); };

  /** Drop the surfer somewhere good: on a wave that is about to peel, near the beach, or far out at sea. */
  function goTo(spot) {
    G.spot = spot; G.t = 400 + Math.random() * 60; G.air = null; G.vy = 0; G.turn = 0; G.tubeT = 0; G.idle = 0; G.stand = spot === "wave" ? 1 : 0;
    if (spot === "wave") {
      let best = null; for (let k = -900; k < 400; k++) { const f = front(k, G.t); if (f.xc > -640 || f.xc < -790) continue; best = f; break; }
      if (!best) { G.t += 4; return goTo2(); }
      placeOn(best);
    } else if (spot === "beach") { G.z = 130; G.x = toWorld(-75, G.z); G.yaw = night ? -1.12 : -0.9; G.v = 6; } else { G.x = -2350; G.z = 1250; G.yaw = night ? -1.15 : Math.PI + 0.5; G.v = 10; }
    settle();
  }
  let startPhi = -1.6;
  function goTo2() { for (let i = 0; i < 40; i++) { for (let k = -60; k < 20; k++) { const f = front(k, G.t); if (f.xc < -640 && f.xc > -790) { placeOn(f); return settle(); } } G.t += 1; } settle(); }
  function placeOn(f) { // a little ahead of where it is breaking
    const c0 = f.r2 * PEAKS; let z = c0; for (let i = 0; i < 700; i++) { z = c0 - i; if (state(f, z).phi < startPhi) break; }
    const s = state(f, z); G.z = z; G.x = toWorld(f.xc + s.bend + s.W * 0.5, z); G.yaw = -Math.PI / 2; G.v = 13;
  }
  function settle() { const w = at(G.x, G.z); G.w = w; G.y = w.y; pos.set(G.x, G.y, G.z); nrm.copy(slope(G.x, G.z, w.y)); camYaw = G.yaw; orbit.yaw = orbit.high = 0; wc.fresh = true; for (const p of P) p.life = 0; placeCam(1, true); moon(0, true); }

  // ------------------------------------------------ controls
  const keys = new Set(), stick = { id: null, x: 0, y: 0, dx: 0, dy: 0 }, look = { id: null, x: 0, y: 0 };
  const jump = () => { if (G.mode === "ride" && !G.air && G.stand > 0.6) G.hop = true; };
  const down = (e) => {
    if (e.target.closest?.("button") && ["Space", "Enter"].includes(e.code)) return; if (/^(Arrow|Space)/.test(e.code)) e.preventDefault(); if (e.repeat) return; keys.add(e.code);
    if (e.code === "Space") jump(); if (e.code === "KeyC") nextView(); if (e.code === "KeyM") ui.toggleMute(); if (e.code === "KeyN") setNight(!night); if (e.code === "KeyB") ui.toggleBreath(); if (e.code === "KeyP" || e.code === "Escape") togglePause(); if (e.code === "KeyR" && G.mode === "ride") catchWave();
  };
  const up = (e) => keys.delete(e.code), blur = () => { keys.clear(); stick.id = look.id = null; stick.dx = stick.dy = 0; if (G.mode === "ride") togglePause(); }, onVis = () => document.hidden && blur();
  const pdown = (e) => { const r = host.getBoundingClientRect(); if (e.pointerType === "touch" && e.clientX - r.left < r.width / 2) Object.assign(stick, { id: e.pointerId, x: e.clientX, y: e.clientY, dx: 0, dy: 0 }); else Object.assign(look, { id: e.pointerId, x: e.clientX, y: e.clientY }); };
  const pmove = (e) => {
    if (e.pointerId === stick.id) { stick.dx = clamp((e.clientX - stick.x) / 55, -1, 1); stick.dy = clamp((e.clientY - stick.y) / 55, -1, 1); }
    else if (e.pointerId === look.id) { orbit.yaw = wrap(orbit.yaw - (e.clientX - look.x) * 0.006); orbit.high = clamp(orbit.high + (e.clientY - look.y) * 0.004, -0.5, 1.1); look.x = e.clientX; look.y = e.clientY; orbit.idle = 0; }
  };
  const pup = (e) => { if (e.pointerId === stick.id) { stick.id = null; stick.dx = stick.dy = 0; } if (e.pointerId === look.id) look.id = null; };
  const wheel = (e) => { e.preventDefault(); orbit.zoom = clamp(orbit.zoom * Math.exp(e.deltaY * 0.001), 0.5, 3); };
  const winEv = [["keydown", down], ["keyup", up], ["blur", blur], ["pointermove", pmove], ["pointerup", pup], ["pointercancel", pup]]; for (const [n, f] of winEv) addEventListener(n, f); document.addEventListener("visibilitychange", onVis);
  canvas.addEventListener("pointerdown", pdown); canvas.addEventListener("wheel", wheel, { passive: false });
  const nextView = () => { orbit.view = (orbit.view + 1) % VIEWS.length; orbit.yaw = orbit.high = 0; orbit.zoom = 1; ui.toast(VIEWS[orbit.view].name + " camera", "Drag to look around"); };
  const catchWave = () => { goTo("wave"); post.uniforms.uDim.value = 0; };

  const audio = makeAudio();
  const ui = makeUi(host, {
    start(min, spot) { Object.assign(G, { left: min ? min * 60 : Infinity, tubeSum: 0, bestAir: 0 }); if (spot !== G.spot || G.mode === "menu") { goTo(spot); post.uniforms.uDim.value = 0; } G.mode = "ride"; audio.start(); audio.pause(false); },
    spot(s) { goTo(s); post.uniforms.uDim.value = 0; }, resume: () => togglePause(), pause: () => togglePause(), jump, view: nextView, wave: catchWave, mute: (v) => audio.mute(v), night: (v) => setNight(v ?? !night), menu() { G.mode = "menu"; audio.pause(false); }, exit: onExit,
  });
  function togglePause() { if (G.mode === "ride") { G.mode = "pause"; audio.pause(true); ui.show("pause"); } else if (G.mode === "pause") { G.mode = "ride"; audio.pause(false); ui.show(null); last = performance.now(); } }

  // ------------------------------------------------ one step of the ride. Nothing here can make you fall.
  function step(dt) {
    G.t += dt; let sx = 0, sy = 0; const riding = G.mode === "ride";
    if (riding) {
      sx = (keys.has("ArrowRight") || keys.has("KeyD") ? 1 : 0) - (keys.has("ArrowLeft") || keys.has("KeyA") ? 1 : 0) + stick.dx; sy = (keys.has("ArrowUp") || keys.has("KeyW") ? 1 : 0) - (keys.has("ArrowDown") || keys.has("KeyS") ? 1 : 0) - stick.dy; sx = clamp(sx, -1, 1); sy = clamp(sy, -1, 1);
      G.left -= dt; if (G.left <= 0) { G.mode = "done"; ui.done({ tube: G.tubeSum, air: G.bestAir }); }
    }
    G.idle = Math.abs(sx) > 0.05 ? 0 : G.idle + dt;
    let w = G.w, s = w.s, d = w.d; const on = d > -4 ? smooth(-4, 1.5, d) * (1 - smooth(s.W * 0.95, s.W * 1.7 + 3, d)) * smooth(0.6, 3, s.A) * mix(0.5, 1, Math.max(s.steep, s.w)) : 0;

    if (!G.air) {
      // hands off: on a wave the board trims along it by itself, elsewhere it just keeps going
      let want = sx * 1.75;
      if (G.idle > 0.7 && on > 0.3 && s.steep > 0.25) { const dir = s.phi > -8 ? s.away : Math.sin(G.yaw) < 0 ? -1 : 1, line = clamp((s.W * (s.c > 0.4 ? 0.62 : 0.5) - d) * 0.10, -0.55, 0.55); want = clamp(wrap(Math.atan2(dir * Math.cos(line), Math.sin(line)) - G.yaw) * 2.2, -1.2, 1.2) * smooth(0.7, 1.6, G.idle); }
      const x1 = toFlat(G.x, G.z); // the beach gently turns you around
      if (x1 > -30) { const to = Math.sin(G.yaw) < 0 ? -2.0 : 2.0; if (Math.cos(G.yaw) > -0.25) want += clamp(wrap(to - G.yaw), -1, 1) * 3 * smooth(-30, -10, x1); }
      if (s.c > 0.35 && d < s.W * 0.32 && d > -3) want += clamp(wrap((Math.sin(G.yaw) < 0 ? -0.9 : 0.9) - G.yaw), -1, 1) * 4; // stay under the lip
      G.turn = damp(G.turn, want, 6.5, dt); G.yaw = wrap(G.yaw + G.turn * dt * mix(1, 0.75, smooth(14, 24, G.v)));
      const dir = vec(Math.cos(G.yaw), 0, Math.sin(G.yaw)), n = nrm, down = (n.x * dir.x + n.z * dir.z) / n.y; // + = pointing downhill
      // left alone, the board drifts back into the tube and out again, matching the speed of the break
      const glide = clamp(PEEL * (1 + (s.phi - 1.6 - 2.8 * Math.sin(G.t * 0.2)) * 0.16), 6, 17), trim = G.idle > 1.5 && sy === 0 && on > 0.4 && s.phi > -9 && s.w < 0.5;
      const cruise = trim ? glide : G.stand < 0.5 ? 6.5 : 12 + 6 * Math.max(0, sy) - 8 * Math.max(0, -sy) + on * 1.5; G.v = damp(G.v, cruise, 0.75, dt) + clamp(down, -1, 1) * 5.2 * dt - Math.abs(G.turn) * 0.7 * dt; G.v = clamp(G.v, 2.5, 25);
      if (x1 > -14) G.v = damp(G.v, 4.5, 2 * smooth(-14, -7, x1), dt);
      const y0 = G.y; G.x += (dir.x * G.v + C * on) * dt; G.z += dir.z * G.v * dt;
      if (s.c > 0.35 && d < s.W * 0.26 && d > -3) G.x += (s.W * 0.26 - d) * 3 * dt;
      const lim = toWorld(-6, G.z); if (G.x > lim) G.x = lim;
      keepOff();
      w = G.w = at(G.x, G.z); const vyW = (w.y - y0) / dt, pred = y0 + G.vy * dt - 4.6 * dt * dt;
      let fly = false, vy = clamp(G.vy, -12, 11.5);
      if (G.hop) { G.hop = false; vy = Math.max(vy, 0) * 0.8 + 5.2; fly = true; } else if (G.vy > 4.2 && pred > w.y + 0.03) fly = true; // the wave fell away underneath
      if (fly && G.stand > 0.5) { G.air = { t: 0, vy: Math.min(vy, 11.5), carry: C * on, spin: 0, vs: 0, y0: G.y }; burst(16, 0.7); }
      else { G.y = w.y; G.push = damp(G.push, clamp((vyW - G.vy) / dt / 25, -1, 1), 5, dt); G.vy = damp(G.vy, vyW, 16, dt); }
      nrm.lerp(slope(G.x, G.z, w.y), 1 - Math.exp(-13 * dt)).normalize();
      const f = vec(dir.x, 0, dir.z); f.addScaledVector(nrm, -f.dot(nrm)).normalize(); fwd.lerp(f, 1 - Math.exp(-20 * dt)).normalize();
      G.carve = damp(G.carve, clamp(Math.abs(G.turn) * 0.55 * smooth(5, 13, G.v) + Math.max(0, G.push) * 0.4, 0, 1), 7, dt);
      const inTube = w.s.c > 0.72 && w.d > 0 && w.d < w.s.W * 0.92; G.tube = damp(G.tube, inTube ? 1 : 0, 3, dt);
      if (inTube && riding) { G.tubeT += dt; G.tubeSum += dt; } else if (!inTube && G.tubeT > 0) { if (G.tubeT > 1.2) { ui.toast("Out of the tube", G.tubeT.toFixed(1) + " seconds inside"); G.wet = 0.8; } G.tubeT = 0; }
    } else {
      const a = G.air; a.t += dt; a.vy -= 8.6 * dt; a.carry = damp(a.carry, 3, 0.5, dt); G.y += a.vy * dt; G.x += (Math.cos(G.yaw) * G.v + a.carry) * dt; G.z += Math.sin(G.yaw) * G.v * dt; const lim = toWorld(-6, G.z); if (G.x > lim) G.x = lim; keepOff();
      w = G.w = at(G.x, G.z); const togo = (a.vy + Math.sqrt(Math.max(0, a.vy * a.vy + 17.2 * Math.max(0, G.y - w.y)))) / 8.6;
      a.vs = damp(a.vs, togo > 0.45 ? sx * 6 : 0, 4, dt); a.spin += a.vs * dt; const whole = Math.round(a.spin / 6.2832) * 6.2832; if (togo < 0.7) a.spin = damp(a.spin, whole, 8, dt);
      nrm.lerp(slope(G.x, G.z, w.y).lerp(vec(-0.25 * Math.sin(G.yaw), 1, 0.25 * Math.cos(G.yaw)), clamp(togo, 0, 0.8)).normalize(), 1 - Math.exp(-3.5 * dt)).normalize();
      fwd.lerp(vec(Math.cos(G.yaw), clamp(a.vy * 0.06, -0.5, 0.55), Math.sin(G.yaw)).normalize(), 1 - Math.exp(-5 * dt)).normalize(); G.turn = damp(G.turn, sx * 0.6, 4, dt); G.carve = 0; G.push = damp(G.push, -0.4, 3, dt); G.tube = damp(G.tube, 0, 3, dt);
      if (G.y <= w.y) {
        const T = a.t; G.air = null; G.y = w.y; G.vy = 0; G.land = clamp(T * 0.6, 0.2, 1); if (T > 0.7) { burst(Math.round(24 + T * 26), 0.8 + T * 0.3); G.wet = Math.max(G.wet, clamp(T * 0.35, 0, 0.9)); }
        if (riding && T > 0.9) { G.bestAir = Math.max(G.bestAir, T); const n = Math.abs(Math.round(whole / 6.2832)); ui.toast(n ? n * 360 + " spin" : T > 2 ? "Big air" : "Clean landing", T.toFixed(1) + " seconds in the air"); }
      }
    }
    pos.set(G.x, G.y, G.z);
    const slowly = !G.air && riding && G.spot !== "wave" && G.v < 8 && sy <= 0 && on < 0.2; if (sy > 0 || on > 0.35 || G.v > 8.5) G.up = true; if (slowly && sy < 0 && G.v < 5) G.up = false;
    G.stand = damp(G.stand, G.up || G.mode === "menu" ? 1 : 0, 4.5, dt); G.stroke += dt * 4.2;
    G.land = damp(G.land, 0, 3.2, dt); G.wet = Math.max(0, G.wet - dt * 0.26);
    G.crouch = damp(G.crouch, clamp(0.34 + G.carve * 0.34 + G.tube * 0.36 + G.land * 0.7 + Math.max(0, G.push) * 0.35 + (G.air ? 0.4 * smooth(0.1, 0.5, G.air.t) - 0.25 * (1 - smooth(0, 0.25, G.air.t)) : 0) + 0.05 * Math.sin(G.t * 1.1), 0, 1), 9, dt);
    spray(dt, on);
  }
  function keepOff() { for (const r of rocks.children) { const R0 = r.geometry.boundingSphere?.radius ?? 40, dx = G.x - r.position.x, dz = G.z - r.position.z, l = Math.hypot(dx, dz), m = R0 * 0.92 + 5; if (l < m) { G.x += (dx / l) * (m - l); G.z += (dz / l) * (m - l); } } }
  rocks.children.forEach((r, i) => { r.geometry.computeBoundingSphere(); r.geometry.boundingSphere.radius = ROCKS[i][2] * 1.25; r.frustumCulled = false; });

  function burst(n, k) {
    for (let i = 0; i < n; i++) { const a = Math.random() * 6.28, q = 1 + Math.random() * 3.4;
      emit({ x: pos.x + Math.cos(a) * 0.5, y: pos.y + 0.1, z: pos.z + Math.sin(a) * 0.5, vx: Math.cos(a) * q + Math.cos(G.yaw) * G.v * 0.4, vy: (2 + Math.random() * 5) * k, vz: Math.sin(a) * q + Math.sin(G.yaw) * G.v * 0.4, size: 0.02 + Math.random() * 0.035, a: 0.9, max: 0.8 + Math.random() * 0.9, seed: -1, lit: G.warm });
      if (i % 2) emit({ x: pos.x + R(0.8), y: pos.y + 0.3, z: pos.z + R(0.8), vx: Math.cos(a) * 2 + Math.cos(G.yaw) * G.v * 0.35, vy: (1 + Math.random() * 3) * k, vz: Math.sin(a) * 2 + Math.sin(G.yaw) * G.v * 0.35, size: 0.45 + Math.random() * 0.4, grow: 1.7, a: 0.3, max: 0.7 + Math.random() * 0.7, g: 4, lit: G.warm }); }
  }
  let a1 = 0, a2 = 0;
  function spray(dt, on) {
    const cs = Math.cos(G.yaw), sn = Math.sin(G.yaw);
    if (!G.air) { // water thrown off the rail, away from the turn
      a1 += dt * (12 + 460 * G.carve ** 1.25) * smooth(3, 10, G.v); const out = G.turn > 0 ? 1 : -1; // outside of the turn: right turn throws left
      while (a1 > 1) { a1--; const big = Math.random() < 0.4, o = Math.random(), up1 = (0.8 + 5.2 * G.carve * Math.random()), side = (0.8 + 6 * G.carve * Math.random()) * out, b = 0.3 + 0.5 * o;
        const e = { x: pos.x - cs * b + sn * out * 0.15 + R(0.1), y: pos.y + 0.06, z: pos.z - sn * b - cs * out * 0.15 + R(0.1), vx: sn * side + cs * G.v * (0.30 + 0.25 * o) + C * on * 0.55 + nrm.x * 1.5, vy: up1 * nrm.y + G.vy * 0.4, vz: -cs * side + sn * G.v * (0.30 + 0.25 * o) + nrm.z * 1.5, lit: G.warm };
        emit(big ? { ...e, size: 0.22 + 0.35 * Math.random(), grow: 1.4 + 2.4 * G.carve, a: 0.10 + 0.20 * G.carve, max: 0.6 + Math.random() * 0.9, g: 4.5 } : { ...e, size: 0.012 + 0.024 * Math.random(), a: 0.9, max: 0.45 + Math.random() * 0.8, seed: -1 }); }
    }
    a2 += dt * 900; const k0 = Math.round((toFlat(pos.x, pos.z) - C * G.t) / LAM);
    while (a2 > 1) { a2--; const f = front(k0 + Math.floor(Math.random() * 4) - 2, G.t), z = pos.z + R(1) * 90 + R(1) * 170 * Math.random(), s = state(f, z); if (s.steep < 0.35 && s.w < 0.2) continue;
      const near = Math.hypot(f.xc - toFlat(pos.x, pos.z), z - pos.z), big = 1 + near * 0.006, X = (d) => toWorld(f.xc + s.bend + d, z), pick = Math.random();
      if (s.c > 0.25 && pick < 0.5) { // off the top of the throwing lip, blown back out to sea
        emit({ x: X(s.W * 0.25 * Math.random() * s.c), y: s.A * (1 + 0.15 * s.c), z, vx: 1 - Math.random() * 3, vy: 1.8 + Math.random() * 4, vz: R(1.2), size: (0.7 + Math.random() * 0.9) * big, grow: 2.3, a: 0.30 * s.c, max: 1.5 + Math.random() * 1.8, g: 2.2 });
        if (Math.random() < 0.5) emit({ x: X(s.W * 0.5 * s.c), y: s.A * (1 + 0.16 * s.c), z, vx: C - 1 + R(3), vy: 1.5 + Math.random() * 3.5, vz: R(2), size: 0.02 + 0.03 * Math.random(), a: 0.8, max: 1.2 + Math.random(), seed: -1 });
      } else if (s.c > 0.7) { const d = s.W * 1.02 + R(1.3); if (near < 6) continue; // the lip exploding where it lands
        emit({ x: X(d), y: 0.5, z, vx: C * 0.75 + R(3), vy: 3 + Math.random() * 7, vz: R(1.6), size: (1 + Math.random() * 1.3) * big, grow: 3, a: 0.42, max: 1 + Math.random() * 1.3, g: 6.5, lit: 0.55 });
      } else if (s.w > 0.2) emit({ x: X(R(1) * s.W * 0.9), y: s.A * (0.5 + 0.6 * Math.random()), z, vx: C * 0.55 + R(2), vy: 1.5 + Math.random() * 3.6 * Math.min(1, s.A / 4), vz: R(1.4), size: (0.8 + Math.random() * 1.2) * big * clamp(s.A / 4, 0.3, 1), grow: 1.9, a: 0.30 * s.w * clamp(s.A / 2.5, 0, 1), max: 1 + Math.random() * 1.4, g: 4, lit: 0.8 });
      else if (s.steep > 0.7 && pick < 0.55) emit({ x: X(-0.3), y: s.A * 0.99, z, vx: -1.5 - Math.random() * 3, vy: 0.7 + Math.random() * 2, vz: R(0.8), size: (0.4 + Math.random() * 0.6) * big, grow: 1.7, a: 0.17 * s.steep, max: 1 + Math.random() * 1.5, g: 1.4 }); }
  }
  function flushSpray(dt) {
    let n = 0; const A = iP.array, B = iV.array, D = iD.array;
    for (const o of P) { if (o.life <= 0) continue; o.life -= dt; o.vy -= o.g * dt; const k = Math.exp(-(o.seed < 0 ? 0.35 : 1.25) * dt); o.vx *= k; o.vz *= k; o.x += o.vx * dt; o.y += o.vy * dt; o.z += o.vz * dt; o.size += o.grow * dt; const q = Math.max(0, o.life / o.max);
      A[n * 3] = o.x; A[n * 3 + 1] = o.y; A[n * 3 + 2] = o.z; B[n * 3] = o.vx - camV.x; B[n * 3 + 1] = o.vy - camV.y; B[n * 3 + 2] = o.vz - camV.z; D[n * 4] = o.size; D[n * 4 + 1] = o.a * (o.seed < 0 ? Math.min(1, q * 3) : Math.min(1, (1 - q) * 9) * q); D[n * 4 + 2] = o.lit; D[n * 4 + 3] = o.seed; n++; }
    pg.instanceCount = n; for (const a of [iP, iV, iD]) { a.clearUpdateRanges(); a.addUpdateRange(0, n * a.itemSize); a.needsUpdate = true; }
  }

  // ------------------------------------------------ camera: swings behind the ride, lifts over swells, and goes wherever you drag it
  const camV = vec(), prevEye = vec();
  function placeCam(dt, snap) {
    const v = VIEWS[orbit.view], tall = clamp(1.25 - cam.aspect, 0, 0.7), menu = G.mode === "menu", w = G.w, s = w.s, onWave = s.steep * smooth(-3, 2, w.d) * (1 - smooth(s.W * 1.6, s.W * 3, w.d)); orbit.idle += dt;
    if (orbit.idle > 4 && look.id === null && !menu) { orbit.yaw = damp(orbit.yaw, 0, 0.7, dt); orbit.high = damp(orbit.high, 0, 0.7, dt); }
    // on a wave, look slightly into it so the face and the breaking lip stay in view
    const into = onWave * (night ? 0.14 : 0.30) * (Math.sin(G.yaw) < 0 ? -1 : 1) * (G.tube > 0.3 ? 0.3 : 1);
    let yaw = G.yaw + into * Math.abs(Math.sin(G.yaw)); if (menu) yaw = night ? G.yaw + 0.42 + 0.16 * Math.sin(G.t * 0.05) : G.yaw - 0.75 + 0.25 * Math.sin(G.t * 0.07); camYaw = snap ? yaw : camYaw + wrap(yaw - camYaw) * (1 - Math.exp(-(G.air ? 1.1 : 2.3) * dt));
    const dist = (v.dist + tall * 4 + (G.air ? 2.4 : 0) + (menu ? 5 : 0)) * orbit.zoom * mix(1, 0.72, G.tube * (orbit.view < 2 ? 1 : 0)), high = clamp(v.high + orbit.high - G.tube * 0.12 - (G.air ? 0.16 : 0) - (menu ? 0.08 : 0), -0.25, 1.35), a = camYaw + orbit.yaw;
    const want = vec(pos.x - Math.cos(a) * Math.cos(high) * dist, pos.y + 1.1 + Math.sin(high) * dist, pos.z - Math.sin(a) * Math.cos(high) * dist);
    const k = snap ? 1 : 1 - Math.exp(-dt * 7), slip = snap ? 1 : 1 - Math.exp(-dt * 9);
    // follow the surfer's own motion exactly, smooth only the offset; this keeps the picture steady at speed
    if (!snap) { eye.x += pos.x - lastPos.x; eye.z += pos.z - lastPos.z; eye.y += (pos.y - lastPos.y) * 0.55; aim.x += pos.x - lastPos.x; aim.z += pos.z - lastPos.z; aim.y += (pos.y - lastPos.y) * 0.7; } lastPos.copy(pos);
    eye.lerp(want, k); const ahead = orbit.idle < 4 ? 0.8 : 3.2; aim.lerp(vec(pos.x + Math.cos(a) * ahead, pos.y + 1.5 + (night ? (dist * 0.11 + 0.3) * (1 - G.tube) : 0) + (G.air ? 0 : onWave * 0.9 * (orbit.view === 1 ? 0.4 : 1)), pos.z + Math.sin(a) * ahead), slip);
    const cw = at(eye.x, eye.z); if (cw.s.c > 0.5 && cw.d > 0 && cw.d < cw.s.W * 1.15 && eye.y < cw.s.A * 1.1) { const pull = clamp(cw.d, cw.s.W * 0.38, cw.s.W * 0.80) - cw.d; eye.x += pull * (snap ? 1 : 1 - Math.exp(-6 * dt)); eye.y = mix(eye.y, Math.min(eye.y, Math.max(cw.s.A * 0.72, pos.y + 1)), snap ? 1 : 1 - Math.exp(-7 * dt)); }
    eye.y = Math.max(eye.y, at(eye.x, eye.z).y + 0.85, land.userData.height(eye.x, eye.z) + 1.6);
    if (!snap) eye.y = Math.max(eye.y, prevEye.y - 16 * dt); // never drops with a jolt when a crest passes under it
    if (dt > 0 && !snap) camV.lerp(vec().subVectors(eye, prevEye).divideScalar(dt), 0.2); prevEye.copy(eye);
    cam.position.copy(eye); cam.up.set(0, 1, 0); cam.lookAt(aim); roll = damp(roll, calmMotion || menu ? 0 : -G.turn * 0.055, 3, dt); cam.rotateZ(roll);
    fov = snap ? 60 : damp(fov, 58 + tall * 14 + clamp((G.v - 12) * 0.9, -2, 11) + G.tube * 12, 2.2, dt); cam.fov = fov; cam.updateProjectionMatrix();
  }
  const lastPos = vec();

  const X = vec(), Y = vec(), Z = vec(), M4 = new THREE.Matrix4(), Q = new THREE.Quaternion();
  function placeSurfer(dt) {
    const bank = G.air ? G.turn * 0.25 : G.turn * 0.36 * smooth(4, 12, G.v) * G.stand; Y.copy(nrm).applyAxisAngle(fwd, clamp(bank, -0.72, 0.72)); Z.copy(fwd).negate(); X.crossVectors(Y, Z).normalize(); Y.crossVectors(Z, X).normalize(); M4.makeBasis(X, Y, Z); Q.setFromRotationMatrix(M4);
    if (G.air) { Q.multiply(new THREE.Quaternion().setFromAxisAngle(vec(0, 1, 0), -G.air.spin)); Q.multiply(new THREE.Quaternion().setFromAxisAngle(vec(0, 0, 1), 0.35 * Math.sin(clamp(G.air.t * 1.6, 0, 3.14)))); }
    surfer.root.quaternion.slerp(Q, 1 - Math.exp(-(G.air ? 15 : 14) * dt)); surfer.root.position.copy(pos).addScaledVector(nrm, 0.035);
    const s = G.w.s, line = pos.y + 1 - (s.A - Math.max(G.w.d, 0) * (sun.y / -sun.x)), shaded = G.air || night ? 1 : mix(1, smooth(-2.5, 1.5, line), s.steep * (G.w.d > 0 ? 1 : 0));
    G.warm = damp(G.warm, mix(0.34, 1, shaded), 5, dt); surfer.lit.value = G.warm;
    surfer.pose({ crouch: G.crouch, turn: clamp(G.turn * 0.62, -1, 1), look: clamp(G.turn * 0.7, -1, 1), air: G.air ? smooth(0, 0.35, G.air.t) : 0, grab: G.air ? smooth(0.35, 0.8, G.air.t) * smooth(0, 5, G.air.vy + 7) : 0, tube: G.tube, stand: smooth(0, 1, G.stand), stroke: G.stroke, t: G.t, push: G.push }, dt);
  }

  // ------------------------------------------------ drawing
  const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 2 }), half = [0, 1].map(() => new THREE.WebGLRenderTarget(4, 4, rtOpts)), bright = pass(S.brightFrag, { uTex: { value: rt.texture }, uPix: { value: new THREE.Vector2() } }), glow = pass(S.glowFrag, { uTex: { value: half[0].texture }, uPix: { value: new THREE.Vector2() } });
  const post = pass(S.postFrag, { uTex: { value: rt.texture }, uGlow: { value: half[1].texture }, uSharp: { value: 0 }, uRes: { value: new THREE.Vector2() }, uFocus: { value: new THREE.Vector2(0.5, 0.4) }, uSunUv: { value: vec() }, uBlur: { value: 0 }, uWet: { value: 0 }, uT: u.uT, uDim: { value: 0 }, uNight: { value: 0 } });
  const maxScale = Math.min(devicePixelRatio || 1, 1.5), minScale = maxScale > 1.2 ? 1 : 0.8;
  // start near what most laptops can hold at 60 frames a second (about 1.9 million pixels)
  let scale = clamp(Math.sqrt(1.9e6 / Math.max(1, host.clientWidth * host.clientHeight)), minScale, maxScale);
  function resize() { renderer.setPixelRatio(scale); renderer.setSize(Math.max(2, host.clientWidth), Math.max(2, host.clientHeight), false); const b = renderer.getDrawingBufferSize(new THREE.Vector2()); rt.setSize(b.x, b.y); const qx = Math.max(2, b.x >> 2), qy = Math.max(2, b.y >> 2); for (const t of half) t.setSize(qx, qy); bright.uniforms.uPix.value.set(1 / b.x, 1 / b.y); glow.uniforms.uPix.value.set(1 / qx, 1 / qy); post.uniforms.uSharp.value = 0.35 + 0.9 * smooth(1.5, 0.9, scale); post.uniforms.uRes.value.copy(b); u.uPx.value = Math.min(b.y / 675, b.x / 640); cam.aspect = b.x / b.y; cam.updateProjectionMatrix(); }
  const ro = new ResizeObserver(resize); ro.observe(host); resize();
  let frames = 0, slow = 0, raf = 0, last = performance.now(), dead = false;
  /**
   * Picture sharpness follows the machine in small steps. It never falls to a blurry level (minScale) unless the game is
   * nearly unplayable, and it climbs back by itself: a browser never shows frames faster than the screen's 60 a second, so
   * "steady at 60" is the sign to try one step up. If a step up fails, the next try waits longer.
   */
  let drops = 0, before = 0, from = scale, hold = 0, good = 0, cap = 9, wait = 5;
  function tune(ms) {
    if (!allPainted() || ms > 200) return; slow += ms; if (++frames < 45) return; const avg = slow / frames; frames = slow = 0; if (hold-- > 0) return; hold = 0;
    if (avg > 20) {
      good = 0; if (!drops) { before = avg; from = scale; if (scale <= cap) wait = 5; if (scale > cap * 0.99) wait = Math.min(80, wait * 2); cap = scale; }
      const low = avg > 40 ? 0.7 : minScale;
      if (drops >= 3 || (drops && scale <= low)) { if (avg > before * 0.93 && avg < 40) { scale = from; hold = 60; resize(); } drops = 0; return; } // no help (Low Power Mode holds every page at 30): keep it sharp
      if (scale > low) { drops++; scale = Math.max(low, scale * 0.9); resize(); }
    } else { drops = 0; if (avg < 17.8 && scale < maxScale && ++good >= (scale * 1.08 >= cap * 0.99 ? wait * 4 : 3)) { good = 0; scale = Math.min(maxScale, scale * 1.08); resize(); } }
  }

  const setInst = (g, list) => { list.forEach((k, i) => { const f = front(k, G.t), n = front(k + 1, G.t); g.attributes.aF.setXYZW(i, f.xc, f.r1, f.r2, f.r3); g.attributes.aN.setXYZW(i, n.xc, n.r1, n.r2, n.r3); }); g.attributes.aF.needsUpdate = g.attributes.aN.needsUpdate = true; g.instanceCount = list.length; };
  function layoutSea() { const k0 = Math.round((toFlat(cam.position.x, cam.position.z) - C * G.t) / LAM), near = [], far = []; for (let k = k0 - 32; k <= k0 + 32; k++) { if (k * LAM + C * G.t > HALF + 60) break; (k >= k0 - 2 && k <= k0 + 1 ? near : far).push(k); } for (const g of [seaNear, lipNear]) setInst(g, near); setInst(seaFar, far); setInst(lipFar, far.filter((k) => { const x = k * LAM + C * G.t; return x > -1000 && x < 60; }));
    // looking along the coast, the half of the sea behind you is skipped
    const d = cam.getWorldDirection(X), flat = Math.hypot(d.x, d.z), half = Math.atan(Math.tan((cam.fov * Math.PI) / 360) * Math.hypot(cam.aspect, 0.8)) + 0.12, side = Math.abs(d.y) < 0.45 && Math.acos(Math.min(1, Math.abs(d.z) / flat)) + half < 1.57 ? Math.sign(d.z) : 0;
    for (const g of [seaNear, seaFar, lipNear, lipFar]) { const r = g.userData.rows, n = r.length - 1; let a = 0, b = n; if (side < 0) while (b > 1 && r[b - 1] > 30) b--; if (side > 0) while (a < n - 1 && r[a + 1] < -30) a++; g.setDrawRange(a * g.userData.per, (b - a) * g.userData.per); } }
  function drawWake(dt) {
    const c = wakeMat.uniforms, px = WS / 1024, w = G.w, nx = Math.round(w.x0 / px) * px, nz = Math.round(G.z / px) * px; if (wc.fresh || Math.hypot(w.x0 - wc.lx, G.z - wc.lz) > 8) { wc.lx = w.x0; wc.lz = G.z; } if (wc.fresh) { wc.x = nx; wc.z = nz; }
    c.uShift.value.set(wc.fresh ? 5 : (nx - wc.x) / WS, (nz - wc.z) / WS); wc.fresh = false; wc.x = nx; wc.z = nz; c.uA.value.set(wc.lx - nx, wc.lz - nz); c.uB.value.set(w.x0 - nx, G.z - nz); wc.lx = w.x0; wc.lz = G.z;
    const on = G.air ? 0 : smooth(2.5, 9, G.v), hit = G.land > 0.3 && !G.air ? 1 : 0; c.uPen.value.set(0.26 + G.carve * 0.75 + hit * 1.1, on * (0.70 + 0.34 * G.carve), on * (0.72 + 0.4 * G.carve) + hit, 0); c.uDt.value = dt; c.uPrev.value = wakes[wc.i].texture; wc.i ^= 1; paint(wakeMat, wakes[wc.i]); u.uWake.value = wakes[wc.i].texture; u.uWakeC.value.set(nx, nz, WS);
  }
  function drawShade() {
    shadeCam.position.copy(pos).addScaledVector(sun, 20); shadeCam.up.set(0, 1, 0); shadeCam.lookAt(pos.x, pos.y, pos.z); shadeCam.updateMatrixWorld(); u.uShadeM.value.multiplyMatrices(shadeCam.projectionMatrix, shadeCam.matrixWorldInverse);
    surfer.root.updateMatrixWorld(true); for (const c of shadeScene.children) c.matrix.copy(c.userData.src.matrixWorld); renderer.setRenderTarget(shadeRt); renderer.setClearColor(0, 1); renderer.clear(); renderer.render(shadeScene, shadeCam); renderer.setClearColor(0x0a2a3c, 1);
  }
  function draw(dt) {
    u.uT.value = G.t; u.uZ.value = cam.position.z; if (painted("day")) u.uFade.value = damp(u.uFade.value, 1, 2.5, dt); moon(dt); if (!calmMotion) { meteors(dt); u.uSpin.value = (u.uSpin.value + (dt * Math.PI * 2) / TURN) % (Math.PI * 2); } land.userData.detail(cam.position.x, cam.position.z, night);
    for (const r of ripples) { for (const w of r.w) w.v.w = (w.p - w.o * G.t) % 6.2831853; paint(r.mat, r.rt); }
    drawWake(dt); drawShade(); layoutSea(); land.userData.scroll(cam.position.z); rocks.userData.scroll(cam.position.z); rocks.children.forEach((r, i) => u.uRocks.value[i].set(r.position.x, 0, r.position.z, ROCKS[i][2] * 1.05));
    cam.updateMatrixWorld(); const f = pos.clone().add(vec(0, 0.9, 0)).project(cam), o = post.uniforms; o.uFocus.value.set(f.x * 0.5 + 0.5, f.y * 0.5 + 0.5);
    const sv = cam.position.clone().addScaledVector(sun, 1000).project(cam), facing = cam.getWorldDirection(vec()).dot(sun), e = Math.max(Math.abs(sv.x), Math.abs(sv.y)); o.uSunUv.value.set(sv.x * 0.5 + 0.5, sv.y * 0.5 + 0.5, facing > 0 ? 1 - smooth(0.95, 1.3, e) : 0);
    o.uBlur.value = calmMotion || G.mode !== "ride" ? 0 : (clamp(0.004 * (G.v - 10), 0, 0.05) + G.tube * 0.02) * (night ? 0 : 1); o.uWet.value = calmMotion || night ? 0 : G.wet; if (!night || skyReady()) o.uDim.value = damp(o.uDim.value, 1, night ? 1.6 : 2.2, dt || 0.016);
    renderer.setRenderTarget(rt); renderer.clear(); renderer.render(scene, cam); paint(bright, half[0]); paint(glow, half[1]); paint(post, null);
  }
  function advance(dt) { step(dt); placeCam(dt); flushSpray(dt); placeSurfer(dt); }
  goTo("wave"); setNight(night);
  function frame(now) {
    if (dead) return; raf = requestAnimationFrame(frame); const ms = now - last; last = now; const dt = clamp(ms / 1000, 0.001, 0.05); paintSky();
    if (G.mode !== "pause") { tune(ms); advance(dt); } draw(G.mode === "pause" ? 0 : dt);
    ui.tick({ left: G.left, t: G.t, riding: G.mode === "ride" }); audio.update({ speed: G.v, carve: G.carve, tube: G.tube, air: !!G.air, near: Math.max(G.w.s.w, G.w.s.c), t: G.t });
  }
  raf = requestAnimationFrame(frame);

  return {
    /** True once the sky has finished painting (the world then fades in). */
    ready: skyReady,
    debug: { scene, renderer, seaNear, seaFar, land, G, orbit, keys, advance, draw, goTo, phi: (v) => (startPhi = v), cam, at, scale: (v) => { if (v) { scale = v; resize(); } return scale; }, setNight, spin: (v) => (u.uSpin.value = v), mets, moon: () => ({ az: moonAz, el: moonEl, goal: moonGoal }), night: () => night, ready: skyReady },
    dispose() {
      dead = true; cancelAnimationFrame(raf); ro.disconnect(); audio.dispose(); ui.dispose(); for (const [n, f] of winEv) removeEventListener(n, f); document.removeEventListener("visibilitychange", onVis);
      for (const sc of [scene, shadeScene]) sc.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); }); [rt, ...half, bright, glow, ...[...skies.day, ...skies.night].flatMap((j) => [j.rt, j.mat]), shadeRt, ...wakes, ...rip, noise, u.uPuff.value, post, wakeMat, ...ripples.map((r) => r.mat)].forEach((o) => o.dispose()); renderer.dispose(); canvas.remove();
    },
  };
}
