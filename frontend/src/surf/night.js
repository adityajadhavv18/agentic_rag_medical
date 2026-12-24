import * as THREE from "three";

/** Night: where the galaxy hangs, how it is painted, and the stars around it. */
const D2R = Math.PI / 180;
/** Half the width of the galaxy picture on the sky, as a tangent. */
export const EXT = 0.95;
/** A direction from compass angle (0 = towards the shore, -90 = along the coast) and height, both in degrees. */
export const skyDir = (az, el, o = new THREE.Vector3()) => o.set(Math.cos(el * D2R) * Math.cos(az * D2R), Math.sin(el * D2R), Math.cos(el * D2R) * Math.sin(az * D2R));
export const GALAXY = skyDir(-82, 21);
/** Turns a sky direction into the galaxy picture's own axes (right, up, forward). */
export const galaxyFrame = () => { const f = GALAXY, r = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 1, 0)).normalize(), u = new THREE.Vector3().crossVectors(r, f); return new THREE.Matrix3().set(r.x, r.y, r.z, u.x, u.y, u.z, f.x, f.y, f.z); };

const NOISE3 = /* glsl */ `
float h3(vec3 p){ p=fract(p*.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }
float n3(vec3 p){ vec3 i=floor(p),f=fract(p); f=f*f*f*(f*(f*6.-15.)+10.);
  return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z); }
const mat3 TW=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
float fbm(vec3 p,int n){ p+=50.; float v=0.,a=.5,s=0.; for(int i=0;i<8;i++){ if(i>=n) break; v+=a*n3(p); s+=a; a*=.54; p=TW*p*2.03+3.1; } return v/s; }
float ridge(vec3 p,int n){ p+=50.; float v=0.,a=.5,s=0.; for(int i=0;i<8;i++){ if(i>=n) break; float r=1.-abs(2.*n3(p)-1.); v+=a*r*r; s+=a; a*=.56; p=TW*p*2.03+3.1; } return v/s; }
`;

/**
 * Andromeda, looked at the way it really sits: a thin disc tipped almost edge-on. It is painted as two pictures so that it
 * can turn: the round core with its halo and companions, which looks the same from every side (galaxyFrag: rgb = light in
 * front of the disc, a = light behind it), and the disc of arms and dust seen from straight above (discFrag: rgb = light,
 * a = dust). GALAXY_GLSL tips the disc over, turns it, and lets its dust darken the light behind.
 */
export const DISC = 1.5;
const TILT = "const float CI=.33, SI=.944; const float GSIZE=.66, GPA=.52; // tilt of the disc, size on the sky, position angle\n";
export const GALAXY_GLSL = /* glsl */ `
uniform sampler2D uDisc; uniform float uSpin;
${TILT}
vec3 galaxyAt(vec3 d,float lod){
  vec3 v=uGalM*d; vec2 s=v.xy/max(v.z,.3), uv=s/${(2 * EXT).toFixed(3)}+.5, p=mat2(cos(GPA),-sin(GPA),sin(GPA),cos(GPA))*s/GSIZE, q=vec2(p.x,p.y/CI);
  float r=length(q), cs=cos(uSpin), sn=sin(uSpin); vec2 w=mat2(cs,-sn,sn,cs)*q/${(2 * DISC).toFixed(1)}+.5;
#ifdef DOME
  vec2 gx=dFdx(w), gy=dFdy(w);
#endif
  if(v.z<.3||uv.x<0.||uv.x>1.||uv.y<0.||uv.y>1.) return vec3(0.);
  vec4 core=textureLod(uGal,uv,max(lod-1.,0.)); vec3 c=core.rgb, back=mix(vec3(1.,.77,.52),vec3(.72,.50,.76),smoothstep(.22,.80,r))*core.a;
  if(r<${DISC.toFixed(1)}){
#ifdef DOME
    vec4 k=textureGrad(uDisc,w,gx,gy);
#else
    vec4 k=textureLod(uDisc,w,lod);
#endif
    k*=smoothstep(1.5,1.22,r); // blurred reflections must not end in a hard line
    back=back*exp(-k.a*vec3(17.,28.,43.))+k.rgb; }
  vec2 ed=smoothstep(vec2(1.),vec2(.72),abs(uv*2.-1.)); return (c+back)*ed.x*ed.y*smoothstep(-.02,.13,d.y); }
`;

export const discFrag = /* glsl */ `
precision highp float; varying vec2 vUv;
${NOISE3}
${TILT}const float K=4.6; // how tightly the arms are wound
// x = dust, y = arm strength, z = young blue clusters, w = pink gas clouds
vec4 disc(vec2 q){
  float r=length(q)+1e-4, th=atan(q.y,q.x), l=log(r+.03);
  float wob=fbm(vec3(q*2.6,3.),4)-.5, w=th+l*K+wob*2.3;
  vec3 sp=vec3(cos(w),sin(w),0.)*1.9+vec3(0.,0.,l*3.4)+vec3(q*1.6,0.); // stretched along the arms
  vec3 warp=vec3(fbm(vec3(q*7.,9.),3),fbm(vec3(q*7.,19.),3),fbm(vec3(q*7.,29.),3))-.5;
  float arm=.5+.5*cos(2.*w), arm2=.5+.5*cos(2.*w+1.15);
  float fil=ridge(sp*2.1+warp*1.7,8), fine=ridge(vec3(q*21.,2.)+warp*4.,6), cl=fbm(vec3(q*8.,5.)+warp*2.,5);
  float env=smoothstep(.07,.30,r)*smoothstep(1.35,.62,r);
  float dust=env*(.16+1.25*pow(arm2,2.2))*(smoothstep(.34,.78,fil*.68+fine*.32)*1.5+.14)*smoothstep(.22,.62,cl+.10);
  dust+=.42*smoothstep(.62,.86,fil)*smoothstep(.03,.12,r)*smoothstep(.45,.18,r); // thin threads near the core
  float knots=smoothstep(.60,.78,fbm(vec3(q*38.,1.),4));
  float young=pow(arm,1.6)*smoothstep(.24,.62,r)*smoothstep(1.35,.85,r)*(.30+1.5*smoothstep(.40,.70,fbm(vec3(q*11.,8.)+warp,5)));
  float pink=knots*smoothstep(.45,.95,arm*.6+arm2*.55)*smoothstep(.22,.42,r)*smoothstep(1.25,.95,r);
  return vec4(dust,arm,young,pink);
}
void main(){
  vec2 q=(vUv-.5)*${(2 * DISC).toFixed(1)}; float r=length(q); if(r>1.47){ gl_FragColor=vec4(0.); return; }
  vec4 d=disc(q); float old=exp(-r*2.5)*smoothstep(1.45,.75,r), tau=d.x*.140; vec3 T=exp(-tau*vec3(17.,28.,43.)), half_=.5+.5*T, in_=mix(vec3(1.),T,.45);
  vec3 e=mix(vec3(1.,.54,.29),vec3(.60,.40,.86),smoothstep(.16,.78,r))*old*d.y*.207*half_;
  e+=vec3(.26,.40,1.)*d.z*exp(-r*.8)*(.066*half_+.055*in_);
  e+=vec3(1.,.16,.36)*d.w*exp(-r*.8)*.121*in_;
  e+=vec3(1.,.30,.12)*d.x*exp(-r*2.6)*.060*in_; // dust close in glows like embers
  vec2 g=vUv*700.; vec2 id=floor(g), f=fract(g)-.5; float h=h3(vec3(id,4.)); vec2 o=vec2(h3(vec3(id,5.)),h3(vec3(id,6.)))-.5; // faint resolved stars
  e+=mix(vec3(.7,.8,1.),vec3(1.,.8,.7),h3(vec3(id,7.)))*step(.82,h)*exp(-dot(f-o*.5,f-o*.5)*18.)*.30*smoothstep(1.4,.3,r)*pow(h3(vec3(id,8.)),3.);
  gl_FragColor=vec4(e/CI,tau);
}`;

export const galaxyFrag = /* glsl */ `
precision highp float; varying vec2 vUv;
${TILT}
void main(){
  vec2 s=(vUv-.5)*2.*${EXT.toFixed(3)}, p=mat2(cos(GPA),-sin(GPA),sin(GPA),cos(GPA))*s/GSIZE; vec3 front=vec3(0.); float back=0.; const int N=60;
  for(int i=0;i<N;i++){
    float u=1.-2.*(float(i)+.5)/float(N), z=.34*sign(u)*pow(abs(u),2.6), dz=.34*2.6*pow(abs(u),1.6)*2./float(N)/CI; vec2 q=vec2(p.x,(p.y-z*SI)/CI); float r=length(q), r3=length(vec3(q,z*1.55));
    vec3 e=vec3(1.,.77,.52)*(22.*exp(-r3*34.)+3.3*exp(-r3*10.)+.42*exp(-r3*4.));
    e+=mix(vec3(1.,.54,.29),vec3(.60,.40,.86),smoothstep(.16,.78,r))*exp(-r*2.5)*smoothstep(1.45,.75,r)*exp(-abs(z)/.030)*2.76;
    if(z>0.) front+=e*dz; else back+=dot(e,vec3(.437))*dz; }
  // wide soft halo, then the two companions (M32 and M110)
  float R=length(vec2(p.x,p.y/.52)); vec3 col=front+vec3(.30,.20,.42)*.050*exp(-R*2.6)+vec3(.10,.10,.30)*.016*exp(-R*1.5);
  vec2 c1=p-vec2(-.12,.44), c2=p-vec2(.30,-.68); c2=mat2(.8,.6,-.6,.8)*c2;
  col+=vec3(1.,.86,.72)*(1.1*exp(-length(c1)*52.)+.32*exp(-length(c1)*20.))+vec3(.86,.82,1.)*(.60*exp(-length(c2*vec2(1.,1.9))*30.)+.22*exp(-length(c2*vec2(1.,1.9))*11.));
  vec2 ed=smoothstep(vec2(1.),vec2(.80),abs(vUv*2.-1.)); gl_FragColor=vec4(col,back)*ed.x*ed.y;
}`;

/** The rest of the sky: a dim star-cloud band and drifting violet, rose and blue gas, painted once on a wrap-around map. */
export const nebulaFrag = /* glsl */ `
precision highp float; varying vec2 vUv;
${NOISE3}
void main(){
  float az=(vUv.x-.5)*6.2831853, el=vUv.y*vUv.y*1.5708; vec3 d=vec3(cos(el)*cos(az),sin(el),cos(el)*sin(az));
  vec3 o=d; d=TW*(TW*d)+vec3(3.37,1.71,2.53); // off the noise grid, which otherwise shows as straight edges
  vec3 w=vec3(fbm(d*2.2,5),fbm(d*2.2+7.,5),fbm(d*2.2+15.,5))-.5;
  float a=fbm(d*2.4+w*1.7,7), b=fbm(d*3.1+w*2.2+21.,7), c=fbm(d*1.8+w*1.4+43.,6), t=ridge(d*4.2+w*2.6,7);
  d=o; float band=exp(-pow((dot(d,normalize(vec3(.42,.52,.74)))+w.x*.35)/.30,2.));
  vec3 col=vec3(.050,.026,.120)*smoothstep(.44,.74,a)*1.25+vec3(.150,.024,.070)*smoothstep(.54,.80,b)*1.0+vec3(.014,.048,.130)*smoothstep(.46,.76,c);
  col+=band*(vec3(.085,.060,.130)*(.35+1.2*smoothstep(.35,.7,a))+vec3(.12,.05,.05)*smoothstep(.55,.8,b));
  col*=mix(1.,.30,smoothstep(.45,.78,t)*smoothstep(.35,.62,c+band*.3));                                // dark dust threads
  col+=vec3(.16,.045,.150)*smoothstep(.50,.80,a*.5+t*.5)*exp(-max(d.y,0.)*5.5)*.75;                     // rosier near the horizon
  gl_FragColor=vec4(col*col/(col+.045)*.50,1.); // keep the gaps between clouds truly dark
}`;

export const starVert = /* glsl */ `
attribute vec4 aS; attribute vec3 aC; // aS: size, brightness, twinkle speed, phase (size > 8 = a bright star with a halo)
uniform float uT,uPx; uniform vec3 uSun; varying vec3 vC; varying float vBig;
void main(){
  vec3 d=position; float low=smoothstep(.0,.16,d.y), tw=1.-(.22+.40*(1.-low))*(.5+.5*sin(uT*aS.z+aS.w)*sin(uT*aS.z*.37+aS.w*3.));
  vC=aC*aS.y*tw*smoothstep(-.01,.10,d.y); vBig=step(8.,aS.x);
  vec4 p=projectionMatrix*mat4(mat3(viewMatrix))*vec4(d,1.); gl_Position=p.xyww; gl_PointSize=max(aS.x*uPx,1.5);
  if(dot(d,uSun)>.99860||d.y<-.01) gl_Position=vec4(2.,2.,2.,1.); }`;
export const starFrag = /* glsl */ `
precision highp float; varying vec3 vC; varying float vBig;
void main(){ vec2 q=gl_PointCoord*2.-1.; float r=length(q), a;
  if(vBig>.5){ a=exp(-r*r*300.)*3.2+exp(-r*13.)*.8+exp(-r*5.)*.16+(exp(-abs(q.x)*70.)*exp(-abs(q.y)*9.)+exp(-abs(q.y)*70.)*exp(-abs(q.x)*9.))*.35; a*=smoothstep(1.,.55,r); vec3 c=mix(vC,vec3(dot(vC,vec3(.33))),exp(-r*16.)); gl_FragColor=vec4(c*a,1.); }
  else { a=exp(-r*r*3.2)*smoothstep(1.,.7,r); gl_FragColor=vec4(vC*a,1.); } }`;

/** About fourteen thousand stars, thicker along a faint band, plus a few dozen bright ones with coloured halos. */
export function makeStars(uniforms) {
  let r = 4242; const rnd = () => ((r = (r * 48271) % 2147483647) / 2147483647), P = [], A = [], C = [], pole = new THREE.Vector3(0.42, 0.52, 0.74).normalize(), v = new THREE.Vector3();
  const TINT = [[0.72, 0.82, 1], [0.9, 0.94, 1], [1, 0.95, 0.88], [1, 0.78, 0.55], [1, 0.62, 0.62], [0.82, 0.72, 1]];
  const put = (size, bright, tint) => { P.push(v.x, v.y, v.z); A.push(size, bright, 0.7 + rnd() * 2.6, rnd() * 6.28); C.push(...tint); };
  for (let n = 0; n < 14000;) {
    const y = rnd() * 1.01 - 0.01, a = rnd() * 6.2832, q = Math.sqrt(1 - Math.min(1, y * y)); v.set(q * Math.cos(a), y, q * Math.sin(a)); const band = Math.exp(-((v.dot(pole) / 0.3) ** 2)); if (rnd() > 0.42 + 0.58 * band) continue; n++;
    const m = rnd() ** 7; put(1.7 + 1.9 * m + rnd() * 0.3, 0.16 + 0.5 * rnd() ** 2 + 2.6 * m, TINT[Math.floor(rnd() * 6)]);
  }
  for (let n = 0; n < 64; n++) { const y = 0.05 + rnd() * 0.9, a = rnd() * 6.2832, q = Math.sqrt(1 - y * y); v.set(q * Math.cos(a), y, q * Math.sin(a)); const m = rnd() ** 2.5; put(26 + 46 * m, 0.35 + 0.65 * m, [[1, 0.52, 0.52], [1, 0.66, 0.52], [0.62, 0.76, 1], [0.92, 0.6, 0.95]][Math.floor(rnd() * 4)]); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3)); g.setAttribute("aS", new THREE.Float32BufferAttribute(A, 4)); g.setAttribute("aC", new THREE.Float32BufferAttribute(C, 3));
  const m = new THREE.Points(g, new THREE.ShaderMaterial({ vertexShader: starVert, fragmentShader: starFrag, uniforms, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor }));
  m.frustumCulled = false; m.renderOrder = 6; return m;
}

/** Fireflies under the palms. */
export function makeFireflies(uniforms, spots) {
  const g = new THREE.BufferGeometry(), S = []; spots.forEach((_, i) => S.push(Math.sin(i * 12.9) * 0.5 + 0.5, (i * 0.618) % 1)); g.setAttribute("position", new THREE.Float32BufferAttribute(spots.flat(), 3)); g.setAttribute("aR", new THREE.Float32BufferAttribute(S, 2));
  return new THREE.Points(g, new THREE.ShaderMaterial({ uniforms, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    vertexShader: `attribute vec2 aR; uniform float uT,uPx; varying float vA; void main(){ float a=aR.x*6.28,b=aR.y*6.28; vec3 p=position+vec3(sin(uT*.31+a)*2.,sin(uT*.47+b)*.8,cos(uT*.27+a+b)*2.); vec4 v=modelViewMatrix*vec4(p,1.); vA=pow(.5+.5*sin(uT*(.6+aR.y)+a*3.),3.)*smoothstep(420.,60.,-v.z); gl_Position=projectionMatrix*v; gl_PointSize=clamp(260./-v.z,2.5,16.)*uPx; }`,
    fragmentShader: `precision highp float; varying float vA; void main(){ float r=length(gl_PointCoord*2.-1.); gl_FragColor=vec4(vec3(1.,.78,.30)*vA*(exp(-r*r*18.)*2.5+exp(-r*4.)*.35)*smoothstep(1.,.6,r),1.); }` }));
}
