/** All sound is made live in the browser: surf, board hiss, and a slow soft chord bed. No audio files. */
export function makeAudio() {
  let ctx, out, surf, surfLp, hiss, hissBp, roar, pad, timer, muted = false, chord = 0;
  const CHORDS = [[146.8, 220, 277.2, 329.6], [123.5, 185, 246.9, 293.7], [98, 196, 246.9, 370], [110, 164.8, 277.2, 329.6]];
  const noise = () => {
    const n = ctx.sampleRate * 6, b = ctx.createBuffer(2, n, ctx.sampleRate);
    for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); let l = 0; for (let i = 0; i < n; i++) { const w = Math.random() * 2 - 1; l = (l + 0.03 * w) / 1.03; d[i] = l * 2.6 + w * 0.09; }
      for (let i = 0; i < 9000; i++) { const k = i / 9000; d[i] = d[i] * k + d[n - 9000 + i] * (1 - k); } }
    return b;
  };
  function start() {
    if (ctx) { ctx.resume(); return; }
    const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return;
    ctx = new AC(); out = ctx.createGain(); out.gain.value = 0; out.connect(ctx.destination); out.gain.linearRampToValueAtTime(muted ? 0 : 0.75, ctx.currentTime + 3);
    const buf = noise();
    const layer = (type, f, q, rate) => { const s = ctx.createBufferSource(); s.buffer = buf; s.loop = true; s.loopStart = 0.2; s.playbackRate.value = rate; const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; const g = ctx.createGain(); g.gain.value = 0; s.connect(b).connect(g).connect(out); s.start(); return [g, b]; };
    [surf, surfLp] = layer("lowpass", 700, 0.3, 1); [hiss, hissBp] = layer("bandpass", 2600, 0.6, 1.3); [roar] = layer("lowpass", 170, 0.8, 0.6);
    pad = ctx.createGain(); pad.gain.value = 0.10;
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 900;
    const d = ctx.createDelay(1); d.delayTime.value = 0.46; const fb = ctx.createGain(); fb.gain.value = 0.45; pad.connect(lp).connect(out); lp.connect(d).connect(fb).connect(d); d.connect(out);
    const play = () => {
      if (ctx.state !== "running") return;
      const T = ctx.currentTime;
      CHORDS[chord++ % 4].forEach((f, i) => { for (const de of [-3, 3]) { const o = ctx.createOscillator(), g = ctx.createGain(); o.type = i ? "sine" : "triangle"; o.frequency.value = f; o.detune.value = de; g.gain.setValueAtTime(0, T); g.gain.linearRampToValueAtTime(0.17, T + 4 + i * 0.5); g.gain.linearRampToValueAtTime(0, T + 13); o.connect(g).connect(pad); o.start(T); o.stop(T + 13.2); } });
    };
    play(); timer = setInterval(play, 9500);
  }
  return {
    start,
    update({ speed, carve, tube, air, near, t }) {
      if (!ctx) return; const T = ctx.currentTime, set = (p, v) => p.setTargetAtTime(v, T, 0.15);
      set(surf.gain, 0.42 + 0.13 * Math.sin(t * 0.55)); set(surfLp.frequency, (air ? 480 : 820) - tube * 420);
      set(hiss.gain, air ? 0.01 : 0.05 + carve * 0.34); set(hissBp.frequency, 1700 + speed * 60); set(roar.gain, 0.25 + near * 0.6 + tube * 0.9);
    },
    mute(v) { muted = v; if (ctx) out.gain.setTargetAtTime(v ? 0 : 0.75, ctx.currentTime, 0.2); },
    pause(v) { if (ctx) v ? ctx.suspend() : ctx.resume(); },
    dispose() { clearInterval(timer); ctx?.close(); },
  };
}
