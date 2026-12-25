const CSS = `
.sg{position:absolute;inset:0;pointer-events:none;color:#fff;font:500 16px/1.5 "Plus Jakarta Sans Variable","Plus Jakarta Sans",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.sg *{box-sizing:border-box}
.sg h1,.sg h2,.sg b,.sg .clock{font-family:"Fraunces Variable",Fraunces,"Iowan Old Style",Palatino,Georgia,serif;font-weight:500}
.sg h1{font-size:clamp(52px,8.5vw,112px);line-height:.95;letter-spacing:-.03em;margin:0 0 14px}
.sg h2{font-size:clamp(34px,5vw,56px);line-height:1.05;letter-spacing:-.02em;margin:0 0 12px}
.sg p{margin:0 0 22px;max-width:36ch;font-size:17px;text-shadow:0 1px 14px #04203a99}
.sg .panel{position:absolute;left:0;bottom:0;width:100%;padding:clamp(20px,5vw,64px);opacity:0;visibility:hidden;transition:opacity .7s,visibility .7s;background:linear-gradient(#04182a00,#04182ab8);padding-top:140px}
.sg.dark .panel{background:linear-gradient(#0a071f00,#0a071fc4)}
.sg.dark button[aria-pressed=true],.sg.dark button.go{color:#1c1440}.sg.dark button.go:hover{background:#e6d9ff}
.sg .panel.on{opacity:1;visibility:visible}
.sg .panel.on>*{pointer-events:auto}
.sg .row{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.sg button{-webkit-tap-highlight-color:transparent;font:600 16px/1 inherit;font-family:inherit;color:#fff;background:#ffffff24;border:0;border-radius:999px;min-height:46px;padding:0 20px;cursor:pointer;backdrop-filter:blur(10px);transition:background .2s,color .2s}
.sg button:hover{background:#ffffff40}
.sg button:focus-visible{outline:3px solid #ffd9a8;outline-offset:3px}
.sg button[aria-pressed=true]{background:#ffffffd9;color:#0b2f4a}
.sg button.go{background:#fff;color:#0b2f4a;padding:0 30px;min-height:54px;font-size:18px}
.sg button.go:hover{background:#ffe6c7}
.sg .pick{margin-bottom:10px}
.sg .hop{position:absolute;right:22px;bottom:84px;width:84px;height:84px;padding:0;opacity:0;visibility:hidden}.sg.play .hop{opacity:1;visibility:visible;pointer-events:auto}
.sg .keys{margin-top:24px;display:flex;flex-wrap:wrap;gap:6px 26px;font-size:14px;color:#ffffffd9}
.sg kbd{font:600 13px/1 inherit;font-family:inherit;border:1px solid #ffffff80;border-radius:6px;padding:3px 7px;margin-right:5px}
.sg .hud{position:absolute;top:0;left:0;right:0;padding:18px clamp(16px,2.6vw,30px);display:flex;justify-content:space-between;align-items:center;opacity:0;transition:opacity .8s}
.sg.play .hud{opacity:1}.sg.play .hud button{pointer-events:auto}
.sg.play.quiet .hud{opacity:.0}
.sg .clock{font-size:24px;font-variant-numeric:tabular-nums;text-shadow:0 1px 12px #04203aa0}
@media(max-width:620px){.sg .hud{align-items:flex-start}.sg .hud .row{justify-content:flex-end;max-width:250px}}.sg .hud .row{gap:8px}.sg .hud button{min-height:44px;padding:0 16px;font-size:14px}
/* phones and tablets: only the water while surfing; the buttons wait behind the small ... in the corner */
.sg .dots{position:absolute;z-index:1;top:calc(12px + env(safe-area-inset-top));right:calc(12px + env(safe-area-inset-right));width:44px;height:44px;min-height:44px;padding:0;letter-spacing:1px;opacity:0;visibility:hidden;transition:opacity .4s}
.sg.play .dots{opacity:1;visibility:visible;pointer-events:auto}.sg.play.quiet .dots{opacity:.45;background:#ffffff1a}
.sg.touch .hud{padding:calc(12px + env(safe-area-inset-top)) calc(66px + env(safe-area-inset-right)) 0 16px;align-items:flex-start;transition:opacity .25s,visibility .25s}
.sg.touch .hud .row{justify-content:flex-end}.sg.touch .clock{line-height:44px}
.sg.touch.quiet .hud{visibility:hidden}
.sg.touch.play .hop{opacity:.6}.sg.touch.play .hop:active{opacity:1}
.sg .toast{position:absolute;top:17%;left:0;right:0;text-align:center;opacity:0;transform:translateY(8px);transition:opacity .7s,transform .7s;text-shadow:0 2px 22px #04203ab0}
.sg .toast.on{opacity:1;transform:none}.sg .toast b{display:block;font-size:clamp(30px,4.4vw,48px);line-height:1.1}
.sg .breath{position:absolute;left:50%;top:44%;width:132px;height:132px;margin:-66px;border-radius:50%;border:2px solid #ffffffb0;display:none;place-items:center;font-size:15px;text-shadow:0 1px 10px #04203a}
.sg.play.breathe .breath{display:grid}
.sg.play .tip{opacity:1}.sg .tip{position:absolute;bottom:26px;left:0;right:0;text-align:center;font-size:15px;opacity:0;transition:opacity 1s;text-shadow:0 1px 12px #04203a}
.sg.play.old .tip{opacity:0}
@media(max-height:480px){.sg h1{font-size:44px}.sg p{margin-bottom:12px}.sg .keys{margin-top:12px}.sg .panel{padding-top:40px}}
@media(prefers-reduced-motion:reduce){.sg *{transition-duration:.01s!important}}
`;

export function makeUi(host, on) {
  const touch = matchMedia("(pointer: coarse)").matches;
  const el = document.createElement("div"); el.className = touch ? "sg touch quiet" : "sg";
  const keys = touch
    ? "<span>Left thumb steers</span><span>Right thumb looks around</span><span>Sound, camera and pause are under the dots, top right</span>"
    : "<span><kbd>←</kbd><kbd>→</kbd>steer</span><span><kbd>↑</kbd><kbd>↓</kbd>faster, slower</span><span><kbd>Space</kbd>jump</span><span><kbd>Drag</kbd>look around</span><span><kbd>C</kbd>camera</span><span><kbd>R</kbd>next big wave</span><span><kbd>N</kbd>day or night</span><span><kbd>B</kbd>breathing guide</span><span><kbd>M</kbd>sound</span><span><kbd>P</kbd>pause</span>";
  el.innerHTML = `<style>${CSS}</style>
  <div class="hud"><span class="clock"></span><div class="row"><button data-a="wave">Big wave</button><button data-a="view">Camera</button><button data-a="night" aria-pressed="false">Night</button><button data-a="breath" aria-pressed="false">Breathe</button><button data-a="mute" aria-pressed="false">Mute</button><button data-a="pause">Pause</button></div></div>
  <div class="toast" role="status"><b></b><span></span></div><div class="breath" aria-hidden="true"></div>
  <div class="tip">${touch ? "Drag on the left to steer, on the right to look around." : "Steer with ← and →, drag to look around. Go anywhere: out to sea, or in to the beach."}</div>
  ${touch ? '<button class="dots" data-a="opts" aria-label="Options" aria-expanded="false">•••</button>' : ""}
  ${touch ? '<button class="hop" data-a="jump">Jump</button>' : ""}
  <section class="panel on" data-p="menu"><h1>Tideline</h1><p>An open ocean, and no way to fall. Choose where to start and how long a break you want.</p>
    <div class="row pick" role="group" aria-label="Time of day"><button data-n="0" aria-pressed="true">Day</button><button data-n="1" aria-pressed="false">Night</button></div>
    <div class="row pick" role="group" aria-label="Where to start">${[["wave", "Big wave"], ["beach", "Beach"], ["deep", "Deep sea"]].map(([k, n]) => `<button data-s="${k}" aria-pressed="${k === "wave"}">${n}</button>`).join("")}</div>
    <div class="row" role="group" aria-label="Break length">${[3, 5, 10, 0].map((m) => `<button data-m="${m}" aria-pressed="${m === 5}">${m ? m + " min" : "No timer"}</button>`).join("")}<button class="go" data-a="start">Paddle out</button></div><div class="keys">${keys}</div></section>
  <section class="panel" data-p="pause"><h2>Paused</h2><p>The ocean will wait for you. You can also start again somewhere else.</p>
    <div class="row pick">${[["wave", "Big wave"], ["beach", "Beach"], ["deep", "Deep sea"]].map(([k, n]) => `<button data-go="${k}">${n}</button>`).join("")}</div><div class="row"><button class="go" data-a="resume">Keep surfing</button><button data-a="menu">End ride</button></div></section>
  <section class="panel" data-p="done"><h2>Break's over</h2><p class="sum"></p><div class="row"><button class="go" data-a="more">Surf 3 more minutes</button><button data-a="menu">Finish</button></div></section>`;
  host.appendChild(el);
  const $ = (s) => el.querySelector(s); let min = 5, spot = "wave", muted = false, tt, qt, oldT;
  if (on.exit) for (const p of el.querySelectorAll(".panel")) { const r = p.querySelector(".go").parentElement, b = document.createElement("button"); b.textContent = "Back to studying"; b.onclick = on.exit; r.append(b); }
  const show = (p) => { if (p) $(".toast").classList.remove("on");
    el.querySelectorAll(".panel").forEach((n) => n.classList.toggle("on", n.dataset.p === p)); el.classList.toggle("play", !p);
    if (touch) rest();
    if (p) $(`.panel[data-p=${p}] .go`).focus({ preventScroll: true }); else document.activeElement?.blur?.();
  };
  const begin = (m) => { show(null); if (!touch) wake(); clearTimeout(oldT); el.classList.remove("old"); oldT = setTimeout(() => el.classList.add("old"), 7000); on.start(m, spot); };
  const toggleMute = () => { muted = !muted; $("[data-a=mute]").setAttribute("aria-pressed", muted); on.mute(muted); };
  const toggleBreath = () => { const v = el.classList.toggle("breathe"); $("[data-a=breath]").setAttribute("aria-pressed", v); };
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.m) { min = +b.dataset.m; el.querySelectorAll("[data-m]").forEach((n) => n.setAttribute("aria-pressed", n === b)); return; }
    if (b.dataset.s) { spot = b.dataset.s; el.querySelectorAll("[data-s]").forEach((n) => n.setAttribute("aria-pressed", n === b)); return; }
    if (b.dataset.n) { on.night(b.dataset.n === "1"); return; }
    if (b.dataset.go) { on.spot(b.dataset.go); on.resume(); return; }
    const a = b.dataset.a; if (a === "opts") { if (el.classList.contains("quiet")) wake(); else rest(); b.blur(); return; }
    if (touch && b.closest(".hud")) wake(); // stay open while the student is choosing
    if (a === "jump") on.jump(); if (a === "view") on.view(); if (a === "wave") on.wave(); if (a === "night") on.night();
    if (a === "start") begin(min); if (a === "more") begin(3); if (a === "resume") on.resume(); if (a === "pause") on.pause();
    if (a === "menu") { show("menu"); on.menu(); } if (a === "mute") toggleMute(); if (a === "breath") toggleBreath();
    if (el.classList.contains("play")) b.blur();
  });
  // buttons fade away while you ride and come back when the mouse moves
  // on a touch screen every steer is a pointer event, so there only the ... opens them, and touching the water closes them
  const opened = (v) => { el.classList.toggle("quiet", !v); $(".dots")?.setAttribute("aria-expanded", v); };
  const rest = () => { clearTimeout(qt); opened(false); };
  const wake = () => { opened(true); clearTimeout(qt); qt = setTimeout(rest, 6000); };
  const water = (e) => { if (!e.target.closest?.(".hud,.dots")) rest(); };
  const wakers = touch ? [["pointerdown", water]] : [["pointermove", wake], ["pointerdown", wake], ["focusin", wake]];
  for (const [n, f] of wakers) host.addEventListener(n, f);
  let shown = "";
  return {
    show, toggleMute, toggleBreath,
    night(v) { el.classList.toggle("dark", v); $("[data-a=night]").setAttribute("aria-pressed", v); el.querySelectorAll("[data-n]").forEach((n) => n.setAttribute("aria-pressed", (n.dataset.n === "1") === v)); },
    toast(a, b) { const t = $(".toast"); t.children[0].textContent = a; t.children[1].textContent = b; t.classList.add("on"); clearTimeout(tt); tt = setTimeout(() => t.classList.remove("on"), 2600); },
    done({ tube, air }) {
      const bits = []; if (tube > 1) bits.push(`${Math.round(tube)} seconds inside the tube`); if (air > 0) bits.push(`${air.toFixed(1)} seconds for your longest flight`);
      $(".sum").textContent = (bits.length ? bits.join(", ") + ". " : "") + "Roll your shoulders, take one slow breath, and head back in."; show("done");
    },
    tick({ left, t, riding }) {
      const s = !riding ? shown : left === Infinity ? "" : `${Math.floor(Math.ceil(left) / 60)}:${String(Math.ceil(left) % 60).padStart(2, "0")}`;
      if (s !== shown) $(".clock").textContent = shown = s;
      if (el.classList.contains("breathe")) { const k = t % 10, i = k < 4, v = i ? k / 4 : 1 - (k - 4) / 6, e = v * v * (3 - 2 * v), b = $(".breath"); b.style.transform = `scale(${0.7 + 0.6 * e})`; const w = i ? "Breathe in" : "Breathe out"; if (b.textContent !== w) b.textContent = w; }
    },
    dispose() { clearTimeout(tt); clearTimeout(qt); clearTimeout(oldT); for (const [n, f] of wakers) host.removeEventListener(n, f); el.remove(); },
  };
}
