/**
 * The ocean's shape. Written once in JS (where surfer, camera and spray stand) and once in GLSL (what is drawn).
 * Both must stay the same, or the surfer floats above or sinks into the water.
 *
 * World: +x is the shore, -x the open sea, z runs along the coast, y is up. The waterline is near x = coast(z).
 * Swells are numbered fronts, LAM metres apart, rolling to shore at C m/s. Each one steepens over a reef, starts to
 * break at a peak, and the break then runs sideways along the wave at PEEL m/s, which is what makes it surfable.
 * `x1` below means x with the coast's bend taken out, so the shore is always at x1 = 0.
 */
export const LAM = 170, C = 9.5, PEEL = 11, PEAKS = 1500, REEF = 2400, HALF = LAM / 2;
export const COAST = 3200; // the coast repeats after this many metres

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const mix = (a, b, t) => a + (b - a) * t;
const mod = (a, b) => a - b * Math.floor(a / b);
const hash = (n) => { const x = Math.sin(n * 127.1 + 11.7) * 43758.5453; return x - Math.floor(x); };

const K = (2 * Math.PI) / COAST;
export const coast = (z) => 85 * Math.sin(z * K + 0.6) + 32 * Math.sin(z * K * 3 + 2);
coast.glsl = `85.*sin(z*${K.toFixed(8)}+.6)+32.*sin(z*${(K * 3).toFixed(8)}+2.)`; // the same line for shaders
const pull = (x1) => smooth(-900, -60, x1);
export const toWorld = (x1, z) => x1 + coast(z) * pull(x1);
export function toFlat(x, z) { const c = coast(z); let a = x; for (let i = 0; i < 7; i++) a = x - c * pull(a); return a; }

/** Smaller crossing swells: [angle, length, height]. */
const SEA = [[0.62, 97, 0.52], [-0.9, 73, 0.4], [0.2, 54, 0.3], [1.35, 41, 0.2], [-0.35, 29, 0.15], [1.0, 21, 0.1], [-1.3, 14.5, 0.06]]
  .map(([a, l, h], i) => { const k = (2 * Math.PI) / l; return { x: Math.cos(a) * k, z: Math.sin(a) * k, h, w: Math.sqrt(9.8 * k), p: i * 1.7 }; });
const sea = (x, z, t) => { let y = 0; for (const s of SEA) y += s.h * Math.sin(x * s.x + z * s.z - t * s.w + s.p); return y; };

export const front = (k, t) => ({ k, xc: k * LAM + C * t, r1: hash(k), r2: hash(k + 0.37), r3: hash(k + 0.71) });

/** What front f is doing at this z. phi = seconds since it broke here (negative = still to come). */
export function state(f, z) {
  const tt = f.xc + 880 - 120 * f.r1 + 250, m = Math.max(0, -Math.floor(tt / REEF)), local = tt + m * REEF - 250;
  const off = mod(z - f.r2 * PEAKS + PEAKS / 2, PEAKS) - PEAKS / 2, d = Math.abs(off), phi = local / C - d / PEEL;
  const g = m > 0 ? 1 - smooth(560, 760, local) : 1;
  const steep = smooth(-17, -1, phi) * g * smooth(-250, -100, local);
  const c = smooth(0, 2.8, phi) * (1 - smooth(6.4, 8.6, phi)) * g, w = smooth(6.2, 9, phi) * g;
  const A = 6 * (0.75 + 0.5 * f.r3) * (1 + 1.0 * steep) * (1 - 0.55 * w) * mix(1, 0.15, smooth(-420, -40, f.xc)) * (1 - smooth(-40, 12, f.xc))
    * (1 + 0.03 * Math.sin(z * 0.21 + f.r1 * 9) + 0.06 * Math.sin(z * 0.047 + f.r2 * 20));
  const bend = 15 * Math.sin(z * 0.0061 + f.r1 * 6.28) + 5 * Math.sin(z * 0.0213 + f.r2 * 6.28) + 1.9 * Math.sin(z * 0.071 + f.r3 * 6.28) + 0.8 * Math.sin(z * 0.173 + f.r1 * 11);
  const W = Math.max(0.6, A * mix(mix(mix(4.3, 1.55, steep), 0.95, c), 1.5, w));
  return { away: off < 0 ? -1 : 1, phi, steep, c, w, A, bend, W, g };
}
const faceMix = (s) => mix(0.55 * s.steep, 1, smooth(0, 0.6, s.c)) * (1 - 0.7 * s.w);
export function face(q, s) {
  const k = faceMix(s), a = (q * Math.PI) / 2;
  return [mix(s.W * q, s.W - s.W * Math.cos(a), k), mix(s.A * (0.5 + 0.5 * Math.cos(Math.PI * q)), s.A - s.A * Math.sin(a), k)];
}
const back = (X, s) => { const u = Math.min(1, X / HALF), L = mix(25, 1.7 * s.A + 3, s.steep); return (s.A * (1 - u * u) ** 2) / (1 + (X / L) ** 2); };
const bendFade = (d) => 1 - smooth(20, HALF, Math.abs(d));

/** Everything about the water at one spot. */
export function water(x, z, t) {
  const x1 = toFlat(x, z), k = Math.round((x1 - C * t) / LAM), f = front(k, t), s = state(f, z);
  let d = x1 - f.xc; for (let i = 0; i < 4; i++) d = x1 - f.xc - s.bend * bendFade(d);
  let y = 0, rest = d; const wl = 5 * s.c;
  if (d < 0) { y = back(-d, s); rest = -wl + (d * (HALF - wl)) / HALF; }
  else if (d < s.W) { let a = 0, b = 1; for (let i = 0; i < 13; i++) { const m = (a + b) / 2; if (face(m, s)[0] < d) a = m; else b = m; } y = face(a, s)[1]; rest = a * s.W; }
  const x0 = f.xc + rest + s.bend * bendFade(d);
  y += sea(x0, z, t) * mix(1, 0.1, smooth(-300, -30, x1)) * (1 - 0.6 * s.steep * bendFade(d)); // the calming fades out before the next swell, or the two would not meet
  return { y, d, x1, x0, f, s };
}

const g = (n) => (Number.isInteger(n) ? n + "." : String(+n.toFixed(6)));
export const WORLD_GLSL = /* glsl */ `
uniform float uT;
const float PI=3.14159265;
struct St { float phi,steep,c,w,A,bend,W,g; };
float coast(float z){ return 85.*sin(z*${g(K)}+.6)+32.*sin(z*${g(K * 3)}+2.); }
float toWorld(float x1,float z){ return x1+coast(z)*smoothstep(-900.,-60.,x1); }
float sea(float x,float z){ return ${SEA.map((s) => `${g(s.h)}*sin(x*${g(s.x)}+z*${g(s.z)}-uT*${g(s.w)}+${g(s.p)})`).join("+")}; }
St state(vec4 f,float z){
  float tt=f.x+880.-120.*f.y+250., m=max(0.,-floor(tt/${g(REEF)})), local=tt+m*${g(REEF)}-250.;
  float d=abs(mod(z-f.z*${g(PEAKS)}+${g(PEAKS / 2)},${g(PEAKS)})-${g(PEAKS / 2)});
  St s; s.phi=local/${g(C)}-d/${g(PEEL)};
  s.g=m>0.?1.-smoothstep(560.,760.,local):1.;
  s.steep=smoothstep(-17.,-1.,s.phi)*s.g*smoothstep(-250.,-100.,local);
  s.c=smoothstep(0.,2.8,s.phi)*(1.-smoothstep(6.4,8.6,s.phi))*s.g; s.w=smoothstep(6.2,9.,s.phi)*s.g;
  s.A=6.*(.75+.5*f.w)*(1.+s.steep)*(1.-.55*s.w)*mix(1.,.15,smoothstep(-420.,-40.,f.x))*(1.-smoothstep(-40.,12.,f.x))
    *(1.+.03*sin(z*.21+f.y*9.)+.06*sin(z*.047+f.z*20.));
  s.bend=15.*sin(z*.0061+f.y*6.28)+5.*sin(z*.0213+f.z*6.28)+1.9*sin(z*.071+f.w*6.28)+.8*sin(z*.173+f.y*11.);
  s.W=max(.6,s.A*mix(mix(mix(4.3,1.55,s.steep),.95,s.c),1.5,s.w));
  return s;
}
float bendFade(float d){ return 1.-smoothstep(20.,${g(HALF)},abs(d)); }
vec2 lip(float tau,St s,float z){
  float gg=smoothstep(0.,1.,s.c), al=tau*s.c*PI*.96*(1.+.05*sin(z*.33)+.04*sin(z*.83+1.)), a=.5*s.W*gg, b=.17*s.A*gg, sn=sin(al);
  return vec2(a-a*cos(al), al<PI*.5 ? s.A+b*sn : s.A+b-(b+.95*s.A*gg)*(1.-sn));
}
/** xy = place on the wave measured from the crest, z = the same water at rest */
vec3 profile(float seg,float q,St s,float z){
  float wl=5.*s.c;
  if(seg<.5){ float X=(1.-q)*(1.-q)*${g(HALF)}, u=X/${g(HALF)}, L=mix(25.,1.7*s.A+3.,s.steep), k=1.-u*u;
    return vec3(-X-.07*s.A*s.c*(1.-u), s.A*k*k/(1.+X*X/(L*L)), -wl-X*(${g(HALF)}-wl)/${g(HALF)}); }
  if(seg<2.5){ float tau=seg<1.5?q:1.-q; vec2 P=lip(tau,s,z);
    if(seg<1.5){ vec2 d=lip(tau+.02,s,z)-lip(tau-.02,s,z); d=length(d)>1e-5?normalize(d):vec2(0.,1.); P+=vec2(-d.y,d.x)*.07*s.A*s.c*(1.-.85*tau); }
    return vec3(P, seg<1.5?-wl+q*wl*.5:-wl*.5+q*wl*.5); }
  if(seg<3.5){ float k=mix(.55*s.steep,1.,smoothstep(0.,.6,s.c))*(1.-.7*s.w), a=q*PI*.5;
    return vec3(mix(vec2(s.W*q,s.A*(.5+.5*cos(PI*q))),vec2(s.W-s.W*cos(a),s.A-s.A*sin(a)),k), s.W*q); }
  float X=mix(s.W,${g(HALF)},q*(.35+.65*q)); return vec3(X,0.,X);
}
`;
