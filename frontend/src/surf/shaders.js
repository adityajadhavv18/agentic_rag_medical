import { WORLD_GLSL, C, LAM } from "./world.js";

/** Light and sky shared by every material, so sea, land, surfer and spray sit in the same afternoon. */
export const SKY = /* glsl */ `
uniform vec3 uSun; uniform sampler2D uClouds; uniform float uFade;
const vec3 SUNC=vec3(1.,.81,.58);
vec3 skyBase(vec3 d){
  float h=max(d.y,0.), m=max(dot(d,uSun),0.);
  vec3 c=mix(vec3(.43,.54,.62),vec3(.12,.29,.56),smoothstep(0.,.22,h));
  c=mix(c,vec3(.022,.092,.30),smoothstep(.1,.68,h));
  c+=vec3(1.,.79,.52)*(.17*pow(m,6.)+.42*pow(m,38.));
  c+=vec3(.30,.19,.07)*exp(-h*10.)*(.22+.78*m*m);
  return c;
}
vec4 cloudAt(vec3 d,float lod){ return textureLod(uClouds,vec2(atan(d.z,d.x)/6.2831853+.5,sqrt(clamp(asin(clamp(d.y,0.,1.))/1.5708,0.,1.))),lod)*uFade; }
vec3 skyFull(vec3 d,float lod){ vec4 k=cloudAt(d,lod); return skyBase(d)*(1.-k.a)+k.rgb; }
vec3 haze(vec3 col,vec3 rd,float dist,float k){ return mix(col,skyBase(normalize(vec3(rd.x,.03,rd.z)))*.95,1.-exp(-dist*k)); }
`;

export const quadVert = /* glsl */ `varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.,1.); }`;

/** Ripples: dozens of small waves, each moving at its true speed, summed into a repeating tile every frame. */
export const RIPPLES = 36;
export const rippleFrag = /* glsl */ `
precision highp float; varying vec2 vUv; uniform vec4 uW[${RIPPLES}];
void main(){ vec3 o=vec3(0.); for(int i=0;i<${RIPPLES};i++){ vec4 w=uW[i]; float a=6.2831853*dot(vUv,w.xy)+w.w, s=sin(a); float e=exp(s-1.);
  o.xy+=w.xy/length(w.xy)*w.z*cos(a)*e*1.6; o.z+=w.z*(e-.45)/length(w.xy); } gl_FragColor=vec4(o,1.); }`;

/** The board's track, kept as a moving map of foam that slowly dissolves. */
export const wakeFrag = /* glsl */ `
precision highp float; varying vec2 vUv; uniform sampler2D uPrev; uniform vec2 uShift,uA,uB; uniform vec4 uPen; uniform float uDt,uSize;
void main(){
  vec2 p=vUv+uShift; vec4 o=vec4(0.);
  if(p.x>0.&&p.x<1.&&p.y>0.&&p.y<1.){ vec2 e=vec2(1./512.,0.); o=texture2D(uPrev,p);
    vec4 b=(texture2D(uPrev,p+e)+texture2D(uPrev,p-e)+texture2D(uPrev,p+e.yx)+texture2D(uPrev,p-e.yx))*.25; o=mix(o,b,min(1.,uDt*2.2)); }
  o.x*=exp(-uDt/5.5); o.y*=exp(-uDt/1.1);
  vec2 w=(vUv-.5)*uSize, ab=uB-uA; float h=clamp(dot(w-uA,ab)/max(dot(ab,ab),1e-5),0.,1.), d=length(w-uA-ab*h);
  o.x=max(o.x,smoothstep(uPen.x,uPen.x*.35,d)*uPen.y); o.y=max(o.y,smoothstep(uPen.x*.8,0.,d)*uPen.z);
  gl_FragColor=o;
}`;

// ---------------------------------------------------------------- water
export const waterVert = /* glsl */ `
${WORLD_GLSL}
attribute vec3 grid; attribute vec4 aF, aN; // this swell, and the next one towards shore
uniform float uZ; uniform sampler2D uNoise;
varying vec3 vW,vN,vT; varying vec4 vS,vK; varying vec3 vR; varying float vX1;
vec3 at(float q,float z,St s,out float rest,out float x1){
  vec3 p=profile(grid.x,q,s,z); float b=s.bend*bendFade(p.x);
  rest=aF.x+p.z+b; x1=aF.x+p.x+b;
  p.y+=sea(rest,z)*mix(1.,.1,smoothstep(-300.,-30.,x1))*(1.-.6*s.steep);
  // broken water is lumpy, not smooth
  float lump=s.w*smoothstep(-16.,-1.,p.z)*(1.-smoothstep(s.W*.9,s.W*1.7,p.z));
  if(lump>.01){ float n=textureLod(uNoise,vec2(rest+uT*3.,z)/37.,1.).x+.5*textureLod(uNoise,vec2(rest,z-uT*2.)/13.,1.).x-.5; p.y+=lump*n*(.5+s.A*.42); }
  // the crest is never a ruler-straight line
  if(grid.x<3.5&&s.steep>.05){ float n=textureLod(uNoise,vec2(rest*.6,z)/47.,1.).x-.5; p.y+=n*.17*s.A*s.steep*smoothstep(.45,1.,p.y/max(s.A,.1)); }
  return vec3(toWorld(x1,z),p.y,z);
}
void main(){
  float q=grid.y,z=uZ+grid.z,e=.014,dz=max(.4,abs(grid.z)*.006),r,x1,t1,t2;
  St s=state(aF,z);
  vec3 P=at(q,z,s,r,x1);
  float q0=max(q-e,0.),q1=min(q+e,1.);
  
#ifdef LITE
  vec3 du=at(q1,z,s,t1,t2)-at(q0,z,s,t1,t2), dv=at(q,z+dz,state(aF,z+dz),t1,t2)-P;
#else
  vec3 du=at(q1,z,s,t1,t2)-at(q0,z,s,t1,t2), dv=at(q,z+dz,state(aF,z+dz),t1,t2)-at(q,z-dz,state(aF,z-dz),t1,t2);
#endif
 
  vec3 n=cross(dv,du); vN=length(n)>1e-6?normalize(n):vec3(0.,1.,0.); vT=length(du)>1e-6?normalize(du):vec3(1.,0.,0.);
  vec3 pr=profile(grid.x,q,s,z);
  vW=P; vR=vec3(r,z,pr.z); vX1=x1; vS=vec4(s.A,s.c,s.w,s.steep);
  // foam left on the water by this swell (behind it) and by the one ahead
  St nx=state(aN,z); float a1=max(0.,-pr.z)/${C}, a2=(${LAM}.-pr.z)/${C};
  float left=smoothstep(3.,7.,s.phi-a1)*s.g*exp(-a1/8.)*step(pr.z,2.)+smoothstep(3.,7.,nx.phi-a2)*nx.g*exp(-a2/8.)*step(0.,pr.z);
  vK=vec4(grid.x,q,pr.x,left);
  gl_Position=projectionMatrix*viewMatrix*vec4(P,1.);
}`;

export const waterFrag = /* glsl */ `
precision highp float;
${SKY}
uniform float uT; uniform sampler2D uNoise,uD1,uD2,uWake,uShade; uniform vec3 uWakeC; uniform mat4 uShadeM; uniform vec4 uRocks[6];
varying vec3 vW,vN,vT; varying vec4 vS,vK; varying vec3 vR; varying float vX1;
vec4 nz(vec2 p){ return texture2D(uNoise,p); }
void main(){
  float seg=vK.x,q=vK.y; vec2 R0=vR.xy;
  float A=vS.x,c=vS.y,w=vS.z,steep=vS.w;
  bool lipT=seg>.5&&seg<1.5, lipB=seg>1.5&&seg<2.5;
  if(lipT||lipB){ float e=lipT?q:1.-q; float t=nz(vec2(R0.y*.071,e*.5-uT*.35)).x*.55+nz(vec2(R0.y*.23,e*1.3-uT*.9)).x*.45; if(e>.60+t*.62) discard; }
  vec3 V=cameraPosition-vW; float dist=length(V); V/=dist;
  float hgt=clamp(vW.y/max(A,.5),0.,1.2), face=(seg>1.5&&seg<3.5)?1.:0.;
  float onFace=seg<1.5?0.:(1.-smoothstep(max(A,1.)*.9,max(A,1.)*2.1,vK.z))*steep;

  // --- surface: real ripples at three scales
  mat2 r1=mat2(.8,.6,-.6,.8);
  vec4 a=texture2D(uD1,R0/61.), b=texture2D(uD1,r1*R0/23.7), f=texture2D(uD2,R0/8.3), f2=texture2D(uD2,r1*R0/2.9);
  float n1=1.-smoothstep(60.,420.,dist), n2=1.-smoothstep(12.,90.,dist), shoalK=mix(1.,.45,smoothstep(-260.,-30.,vX1));
  vec2 sl=(a.xy*.85+(b.xy*r1)*.62+f.xy*.62*n1+(f2.xy*r1)*.42*n2)*shoalK*mix(1.,.72,onFace);
  vec3 N=normalize(vN); if(lipB&&dot(N,V)<0.) N=-N;
  vec3 T=normalize(vT-N*dot(vT,N)), B=normalize(cross(T,N));
  float graz=mix(.35,1.,smoothstep(.0,.3,abs(dot(N,V))));
  vec3 n=normalize(N-(T*sl.x+B*sl.y)*graz); n=normalize(n+V*max(0.,.04-dot(n,V)));
  vec3 soft=normalize(N-(T*sl.x+B*sl.y)*graz*.45);

  // --- sun and shade: the wave stands between the sun and its own foot
  float sx=uSun.y/max(-uSun.x,.05), big=nz(R0/310.).x, med=nz(R0/83.).x;
  float line=vW.y-(A*(1.+.17*c)*(.9+.22*med)-max(vK.z,0.)*sx);
  float lit=vK.z>0.?smoothstep(-1.3,1.3,line+(a.z)*2.):1.; if(lipT) lit=1.;
  lit=mix(lit,1.,1.-smoothstep(.15,.6,steep+w));
  vec4 sp=uShadeM*vec4(vW,1.); float shade=1.;
  if(abs(sp.x)<1.&&abs(sp.y)<1.&&sp.z>-.37){ vec2 u=sp.xy*.5+.5; float o=0.; for(int i=0;i<5;i++) o+=texture2D(uShade,u+vec2(float(i-2)*.006,float((i*2)%5-2)*.006)).r; shade=1.-.72*o/5.*smoothstep(1.,.8,max(abs(sp.x),abs(sp.y))); }
  lit*=shade;
  float ndl=max(dot(n,uSun),0.);

  // --- colour of the water itself
  vec3 navy=vec3(.0018,.0150,.0330), blue=vec3(.0035,.058,.083), teal=vec3(.005,.215,.235), aqua=vec3(.02,.50,.46);
  vec3 body=mix(navy,blue,clamp(.34+(big-.5)*1.1+(med-.5)*.7+a.z*.45+lit*.26,0.,1.));
  // light passing through the thin top of a wave
  float thin=pow(clamp(hgt,0.,1.),2.5)*max(face,seg<.5?.25:0.)*smoothstep(.1,.8,steep+.25*smoothstep(2.,5.,A));
  float through=.45+.85*pow(max(dot(-V,normalize(vec3(uSun.x,.25,uSun.z))),0.),2.);
  float veil=smoothstep(.22,.78,nz(vec2(R0.x*.004+vW.y*.010,R0.y*.021)).x*.65+med*.35);
  body+=mix(teal,aqua,c*.7+.25*pow(hgt,6.))*thin*through*(.20+1.35*veil*veil)*(.85+.9*a.z+.5*b.z);
  float sheet=nz(vec2(R0.y*.043,q*.22-uT*.10)).x*.6+nz(vec2(R0.y*.151,q*.5-uT*.22)).x*.4;
  if(lipB) body+=mix(teal,aqua,sheet)*c*(.06+.40*smoothstep(.28,.72,sheet)*pow(1.-q*.75,1.2));
  if(lipT) body+=aqua*.16*c;
  // small crests glow a little too
  body+=teal*clamp(a.z*.9+b.z*.4,0.,1.)*.30*(.3+.7*lit)*n1;
  float shoal=smoothstep(-330.,-60.,vX1), shallow=smoothstep(-55.,-6.,vX1);
  body=mix(body,vec3(.006,.098,.112)*(.5+.6*lit)+teal*.14*med,shoal*.7);
  body=mix(body,vec3(.085,.215,.190)*(.5+.6*lit),shallow*.8);

  // --- what it mirrors
  vec3 R=reflect(-V,n); R.y=abs(R.y)+.01; R=normalize(R);
  float rough=.06+.16*smoothstep(20.,900.,dist);
  // rough water never becomes a full mirror near the horizon, because you mostly see the near sides of ripples
  float nv=max(dot(n,V),0.); nv=mix(nv,max(nv,.20),.55+.45*smoothstep(10.,200.,dist)); float F=.02+.90*pow(1.-nv,5.);
  F*=mix(1.,.45,onFace);
  vec4 ck=cloudAt(R,3.5+5.*rough); vec3 refl=skyBase(R)*(1.-ck.a*.75)+ck.rgb*.42;
  float occ=0.;
  if(vK.z>-.5&&seg>1.5){ occ=smoothstep(-.3,.4,(A-vW.y)/max(vK.z,.8)-R.y/max(-R.x,.02))*step(R.x,0.)*smoothstep(.1,.6,steep); refl=mix(refl,navy+teal*.16*(1.+c),occ); }
  vec3 col=mix(body*(.6+.4*shade),refl,clamp(F,0.,1.));

  // --- sun glitter
  vec3 H=normalize(uSun+V); float nh=max(dot(n,H),0.), al=.006+.05*rough, dn=nh*nh*(al-1.)+1.;
  float D=al/(3.1416*dn*dn), Fh=.02+.98*pow(1.-max(dot(V,H),0.),5.);
  col+=SUNC*min(D*Fh*.42*smoothstep(0.,.15,dot(n,uSun)),14.)*lit*(1.-occ);

  // --- foam
  vec2 drift=vec2(a.z,b.z)*.7; vec2 fp=R0+drift;
  float lace=nz(fp/11.3).w*.6+nz(r1*fp/4.1).w*.4, fine=nz(fp/1.7).w, lump=nz(fp/7.).x;
  float tex=mix(lace,lace*.72+fine*.28,n2); if(lipT||lipB){ float ql=lipT?q:1.-q; tex=nz(vec2(R0.y*.19,ql*.9-uT*.45)).w*.55+nz(vec2(R0.y*.47,ql*2.-uT)).w*.45; }
  float cov=vK.w*.95;                                             // left behind by broken waves
  cov=max(cov,smoothstep(.60,.80,nz(R0/173.+.3).x)*.40*(.4+.6*n1));   // old drifting patches
  cov=max(cov,smoothstep(.20,.42,a.z+b.z*.5)*.34);                    // small whitecaps
  float boil=w*smoothstep(-22.,-2.,vR.z)*(1.-smoothstep(max(A,1.)*1.25,max(A,1.)*1.8,vK.z)); cov=max(cov,boil*1.35);
  float splash=c*smoothstep(3.6,.2,abs(vK.z-A*.98))*step(2.5,seg); cov=max(cov,splash*1.2);
  if(seg<.5) cov=max(cov,smoothstep(.80,1.,hgt)*(.25*steep+.8*c));
  if(lipT) cov=max(cov,.50+.70*q);
  if(lipB) cov=max(cov,smoothstep(.62,.12,q+(sheet-.5)*.9)*1.12);
  if(face>.5&&!lipB) cov=max(cov,smoothstep(.10,.0,q)*.55*steep*(1.-c));
  // streaks pulled up the face
  float st=nz(vec2(R0.x*.012,R0.y*.055)).w*.6+nz(vec2(R0.x*.03,R0.y*.14)).w*.4; cov=max(cov,smoothstep(.62,.86,st)*onFace*.78*smoothstep(.05,.5,hgt));
  vec2 wu=(R0-uWakeC.xy)/uWakeC.z+.5; vec4 wk=vec4(0.); if(wu.x>0.&&wu.x<1.&&wu.y>0.&&wu.y<1.) wk=texture2D(uWake,wu);
  cov=max(cov,max(wk.x*.98,wk.y*1.15));
  float edge=-7.+3.5*sin(uT*.42+R0.y*.021)+2.*sin(uT*.27+R0.y*.057); cov=max(cov,smoothstep(edge-7.,edge,vX1)*.9);
  for(int i=0;i<6;i++){ float rd=length(vW.xz-uRocks[i].xz)-uRocks[i].w; cov=max(cov,smoothstep(16.,1.,rd+5.*sin(uT*.6+R0.y*.1))*.95); }
  float k=smoothstep(1.02-cov,1.30-cov*.80,tex)*step(.02,cov);
  float thick=smoothstep(.55,1.2,cov);
  vec2 lg=(nz(fp/7.).yz-.5)*2.2+(nz(fp/2.3).yz-.5)*1.5*n2; vec3 fn=normalize(N-(T*lg.x+B*lg.y)*.85);
  float fl=clamp(dot(fn,uSun)*.75+.25,0.,1.);
  vec3 fc=SUNC*1.18*fl*lit+mix(vec3(.13,.19,.28),vec3(.27,.36,.48),fn.y*.5+.5); fc*=.62+.5*lump;
  if(lipB) fc=mix(fc,aqua*.8+.20,.42);
  col=mix(col,fc,k*mix(.72,.97,thick));
  // milky water where bubbles hang under the surface
  col+=teal*.42*smoothstep(.25,1.,cov)*(1.-k)*(.35+.65*lit);

  col=haze(col,-V,dist,.00021);
  if(!(col.r+col.g+col.b<1e4)) col=skyBase(vec3(-V.x,.03,-V.z))*.6;
  gl_FragColor=vec4(col,1.);
}`;

// ---------------------------------------------------------------- sky
export const skyVert = /* glsl */ `varying vec3 vD; void main(){ vD=position; vec4 p=projectionMatrix*mat4(mat3(viewMatrix))*vec4(position,1.); gl_Position=p.xyww; }`;
export const skyFrag = /* glsl */ `
precision highp float;
${SKY}
uniform sampler2D uNoise; uniform float uT; varying vec3 vD;
void main(){
  vec3 d=normalize(vD), c=skyBase(d); float m=max(dot(d,uSun),0.);
  vec2 w=d.xz/(d.y+.16);
  float s=nzz(w);
  c=mix(c,mix(vec3(.55,.64,.76),vec3(1.2,1.,.8),pow(m,3.)),s*.5);
  c+=vec3(1.,.88,.68)*(smoothstep(.99945,.9997,m)*14.+pow(m,900.)*4.);
  vec4 k=cloudAt(d,0.); k*=smoothstep(-.002,.012,d.y); c=c*(1.-k.a)+k.rgb;
  gl_FragColor=vec4(c,1.);
}`.replace("void main(){", `float nzz(vec2 w){ float s=texture2D(uNoise,vec2(w.x*.10+w.y*.05,w.y*.026-w.x*.012)+uT*.0003).x*.6+texture2D(uNoise,vec2(w.x*.31+w.y*.2,w.y*.08)).x*.4; return smoothstep(.54,.82,s); }
void main(){`).replace("s*.5);", "s*.5*smoothstep(.06,.26,d.y));");

/** Flat-bottomed cumulus, marched through 3D noise once into a wrap-around picture of the sky. */
export const cloudFrag = /* glsl */ `
precision highp float;
uniform vec3 uSun; varying vec2 vUv;
float h3(vec3 p){ p=fract(p*.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }
float n3(vec3 p){ vec3 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z); }
const float BASE=720., TOP=1950.;
float dens(vec3 p,int o){
  float y=(p.y-BASE)/(TOP-BASE); if(y<0.||y>1.) return 0.;
  vec3 q=p+vec3(4100.,0.,900.);
  float cov=n3(vec3(q.xz/1900.,1.7))*.6+n3(vec3(q.xz/760.,7.3))*.4;
  cov=smoothstep(0.,.25,cov-mix(.70,.555,smoothstep(1000.,7500.,length(p.xz)))); if(cov<.02) return 0.;
  float d=cov*1.05-y-.08; if(d<-.35) return 0.;
  float f=0.,a=.5; vec3 r=q/390.; for(int i=0;i<6;i++){ if(i>=o) break; float v=1.-abs(2.*n3(r)-1.); f+=a*v*v; r=r*2.11+3.7; a*=.52; }
  d+=(f-.47)*.95*smoothstep(0.,.35,cov); return clamp(d*8.,0.,1.)*smoothstep(0.,.03,y);
}
void main(){
  float az=(vUv.x-.5)*6.2831853, el=vUv.y*vUv.y*1.5708; vec3 d=vec3(cos(el)*cos(az),sin(el),cos(el)*sin(az));
  float t0=BASE/max(d.y,.012); if(t0>26000.){ gl_FragColor=vec4(0.); return; }
  float t1=min(min(TOP/max(d.y,.012),t0+9000.),30000.); const int N=100; float dt=(t1-t0)/float(N), t=t0+dt*h3(vec3(gl_FragCoord.xy,3.));
  vec3 c=vec3(0.); float tr=1., m=max(dot(d,uSun),0.), first=0.;
  for(int i=0;i<N;i++){ vec3 p=d*t; float r=dens(p,6);
    if(r>.01){ if(first==0.) first=t;
      float s=dens(p+uSun*70.,5)*.8+dens(p+uSun*190.,4)*1.3+dens(p+uSun*480.,3)*1.6, y=(p.y-BASE)/(TOP-BASE);
      float sun=exp(-s*1.15)*(1.-.5*exp(-r*5.));
      vec3 L=vec3(1.75,1.42,1.05)*sun*(1.+1.1*pow(m,8.))+mix(vec3(.17,.215,.31),vec3(.36,.46,.62),clamp(y*2.,0.,1.));
      float a=1.-exp(-r*dt*.014); c+=tr*a*L; tr*=1.-a; if(tr<.02) break; }
    t+=dt; }
  float al=1.-tr, fog=1.-exp(-max(first-5000.,0.)/24000.);
  c=mix(c,vec3(.66,.62,.56)*al,fog); gl_FragColor=vec4(c,al);
}`;

// ---------------------------------------------------------------- land
export const landVert = /* glsl */ `
attribute vec3 color; varying vec3 vC,vN,vW; varying vec2 vL;
#ifdef TREES
uniform float uT; varying float vTop;
#endif
void main(){ vC=color; vec4 p=vec4(position,1.); vN=normal;
#ifdef TREES
  mat3 m=mat3(instanceMatrix); vN=normalize(m*normal); vTop=position.y; float k=position.y*SWAY; p.x+=sin(uT*1.3+instanceMatrix[3].z)*k*k*.12; p=instanceMatrix*p; vC*=.75+.5*fract(instanceMatrix[3].x*3.7);
#endif
  vec4 w=modelMatrix*p; vW=w.xyz; vL=p.xz; gl_Position=projectionMatrix*viewMatrix*w; }`;
export const landFrag = /* glsl */ `
precision highp float;
${SKY}
uniform sampler2D uNoise; uniform float uT; varying vec3 vC,vN,vW; varying vec2 vL;
#ifdef TREES
varying float vTop;
#endif
void main(){
  vec3 V=cameraPosition-vW; float dist=length(V); V/=dist; vec3 n=normalize(vN), c=vC; float ao=1., tr=0.;
#ifdef TREES
  if(dot(n,V)<0.) n=-n;
  vec4 a=texture2D(uNoise,vec2(vL.x+vW.y,vL.y+vW.y*.6)/5.)*.45+texture2D(uNoise,vec2(vL.x-vW.y*.8,vL.y+vW.y)/1.7)*.55; n=normalize(n+vec3(a.y-.5,a.x-.5,a.z-.5)*LEAF); ao=(.35+.65*clamp(vTop*LOW,0.,1.))*(.6+.8*a.x); tr=.35;
#else
  vec2 q=vec2(vL.x+vW.y*.8,vL.y); vec4 a=texture2D(uNoise,q/190.), b=texture2D(uNoise,q/53.), d=texture2D(uNoise,q/14.), e=texture2D(uNoise,q/2.7);
  float veg=smoothstep(0.,.05,c.g-c.r*.92), near=1.-smoothstep(120.,700.,dist);
  n=normalize(n+vec3(a.y-.5+(b.y-.5)*1.5+(d.y-.5)*1.3*near,0.,a.z-.5+(b.z-.5)*1.5+(d.z-.5)*1.3*near)*mix(.10,1.25,veg)+vec3(e.y-.5,0.,e.z-.5)*.5*near*(1.-veg));
  ao=mix((.72+.35*d.x)*(.9+.2*e.x),(.35+.6*a.x+.5*b.x)*(.40+1.05*d.x),veg);
  float wet=1.-smoothstep(.15,1.5,vW.y+.35*sin(uT*.42+vW.z*.021)); c=mix(c,c*vec3(.42,.42,.46),wet*(1.-veg));
  if(wet>.05){ float F=pow(1.-max(dot(n,V),0.),5.); vec3 R=reflect(-V,normalize(vec3(n.x*.2,1.,n.z*.2))); c+=skyBase(R)*F*wet*.5; }
#endif
  float s=max(dot(n,uSun),0.); s=mix(s,.5+.5*s,tr);
  c*=ao*(SUNC*2.5*s+mix(vec3(.12,.15,.13),vec3(.30,.42,.60),n.y*.5+.5)+vec3(.09,.08,.04));
  c+=vC*vec3(.9,1.,.3)*tr*pow(max(dot(-V,uSun),0.),3.)*.8;
  gl_FragColor=vec4(haze(c,-V,dist,.00019),1.);
}`;

// ---------------------------------------------------------------- surfer: a skinned body
export const BONES = 16;
export const bodyVert = /* glsl */ `
varying vec3 vN,vW,vO,vC; varying float vAo;
#ifdef SKIN
attribute vec4 bi,bw; attribute vec3 tint; attribute float ao; uniform mat4 uBones[${BONES}];
#endif
void main(){ vO=position; vec4 p=vec4(position,1.); vec3 n=normal; vC=vec3(1.); vAo=1.;
#ifdef SKIN
  mat4 m=uBones[int(bi.x)]*bw.x+uBones[int(bi.y)]*bw.y+uBones[int(bi.z)]*bw.z+uBones[int(bi.w)]*bw.w; p=m*p; n=mat3(m)*n; vC=tint; vAo=ao;
#endif
  vec4 w=modelMatrix*p; vW=w.xyz; vN=normalize(mat3(modelMatrix)*n); gl_Position=projectionMatrix*viewMatrix*w; }`;
export const bodyFrag = /* glsl */ `
precision highp float;
${SKY}
uniform sampler2D uNoise; uniform float uLit,uKind; varying vec3 vN,vW,vO,vC; varying float vAo;
void main(){
#ifdef MASK
  gl_FragColor=vec4(1.);
#else
  vec3 V=normalize(cameraPosition-vW), n=normalize(vN); if(dot(n,V)<0.) n=-n; vec3 c=vC; float gl=.35, sss=0.;
  if(uKind<.5){ vec4 k=texture2D(uNoise,vO.xy*2.3); c*=.9+.22*k.x; sss=1.; n=normalize(n+vec3(k.y-.5,k.z-.5,0.)*.10); gl=.55; }
  else if(uKind<1.5){ float s=smoothstep(.52,.56,texture2D(uNoise,vec2(vO.x+vO.z,vO.y)*.95).x); c=mix(vec3(.030,.040,.055),vec3(.30,.085,.05),s*.8); c*=.8+.4*texture2D(uNoise,vO.xy*3.).x; gl=.25;
    n=normalize(n+vec3(texture2D(uNoise,vec2(atan(vO.z,vO.x-sign(vO.x)*.1)*.2,vO.y*.5)).yz-.5,0.)*.55); }
  else if(uKind<2.5){ float s=texture2D(uNoise,vec2(atan(vO.x,vO.z)*1.1,vO.y*.9)).x; c=mix(vec3(.30,.19,.085),vec3(.42,.28,.125),s); gl=.3; }
  else { float z=vO.z, e=smoothstep(.28,.80,abs(z+.04)); c=mix(vec3(.80,.80,.78),vec3(.70,.055,.035),e*.95); if(vO.y>.0) c*=mix(1.,.9,step(abs(vO.x),.006)); if(z>.52&&z<.80&&abs(vO.x)<.13&&n.y>0.) c=vec3(.05); gl=.45; }
  float d=dot(n,uSun);
  vec3 wrap=mix(vec3(max(d,0.)),clamp(vec3(d*.72+.28,d*.86+.14,d*.92+.08),0.,1.),sss);
  vec3 L=SUNC*2.7*wrap*uLit+mix(vec3(.035,.115,.15),vec3(.27,.38,.53),n.y*.5+.5); c*=L*mix(1.,vAo,.75);
  vec3 H=normalize(uSun+V); float fr=pow(1.-max(dot(n,V),0.),4.);
  c+=SUNC*(pow(max(dot(n,H),0.),46.)*gl+pow(max(dot(n,H),0.),9.)*.05)*uLit*smoothstep(0.,.2,d);
  c+=skyBase(reflect(-V,n))*fr*.30*gl*vAo;
  gl_FragColor=vec4(c,1.);
#endif
}`;

// ---------------------------------------------------------------- spray: soft mist puffs and streaking drops
export const sprayVert = /* glsl */ `
attribute vec3 iP,iV; attribute vec4 iD; // size, alpha, light, seed (negative = drop)
varying vec2 vQ; varying vec4 vD; varying float vF;
void main(){ vQ=position.xy; vD=iD; vec4 v=viewMatrix*vec4(iP,1.); vec2 o;
  if(iD.w<0.){ vec2 s=(mat3(viewMatrix)*iV).xy; float l=length(s); vec2 d=l>.01?s/l:vec2(1.,0.); o=(d*position.x*(1.+min(l*.7,5.))+vec2(-d.y,d.x)*position.y)*iD.x; }
  else { float a=iD.w*6.28, cs=cos(a), sn=sin(a); o=mat2(cs,sn,-sn,cs)*position.xy*iD.x; }
  vF=smoothstep(3.,iD.w<0.?8.:15.,-v.z); v.xy+=o; gl_Position=projectionMatrix*v; if(iD.y<.003) gl_Position=vec4(2.,2.,2.,1.); }`;
export const sprayFrag = /* glsl */ `
precision highp float; uniform sampler2D uPuff; uniform vec3 uSun; varying vec2 vQ; varying vec4 vD; varying float vF;
void main(){ float a; vec3 c;
  if(vD.w<0.){ float r=length(vQ); a=smoothstep(1.,.1,r); c=mix(vec3(.45,.60,.70),vec3(1.5,1.3,1.08),vD.z); }
  else { float s=floor(vD.w*4.); vec4 p=texture2D(uPuff,(vQ*.49+.5+vec2(mod(s,2.),floor(s/2.)))*.5); a=p.r; c=mix(vec3(.20,.29,.39),mix(vec3(.55,.56,.60),vec3(1.22,1.02,.80),p.g),vD.z); }
  gl_FragColor=vec4(c,a*vD.y*vF); }`;

// ---------------------------------------------------------------- final picture
export const postFrag = /* glsl */ `
precision highp float;
uniform sampler2D uTex; uniform vec2 uRes,uFocus; uniform vec3 uSunUv; uniform float uBlur,uWet,uT,uDim; varying vec2 vUv;
float h1(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
vec2 drops(vec2 uv,out float mask){ vec2 off=vec2(0.); mask=0.;
  for(int L=0;L<2;L++){ float sc=L==0?6.:15.; vec2 g=uv*vec2(uRes.x/uRes.y,1.)*sc; g.y+=uT*(L==0?.07:0.); vec2 id=floor(g),f=fract(g)-.5; float h=h1(id+float(L)*17.);
    vec2 c=(vec2(h1(id+3.),h1(id+9.))-.5)*.5; float r=(.07+.22*h1(id+5.))*smoothstep(1.-uWet*.45,1.05-uWet*.35,h); vec2 d=f-c; float l=length(d*vec2(1.,.86)),m=smoothstep(r,r*.7,l)*step(.01,r);
    off-=d*m*(L==0?.30:.12)*(.4+l/max(r,.01)); mask=max(mask,m*smoothstep(r*.4,r,l)); }
  return off; }
void main(){
  vec2 uv=vUv; float dm=0.; if(uWet>.01) uv+=drops(vUv,dm);
  vec2 d=uv-uFocus; float r=length(d*vec2(uRes.x/uRes.y,1.)), k=uBlur*smoothstep(.18,1.,r), j=h1(gl_FragCoord.xy+fract(uT))-.5; vec3 c=vec3(0.);
  if(k>.001){ for(int i=0;i<7;i++) c+=min(texture2D(uTex,uv-d*k*((float(i)+j)/7.)).rgb,vec3(8.)); c/=7.; } else c=texture2D(uTex,uv).rgb;
  // light bleeding from bright spray and glitter
  vec3 bl=vec3(0.); for(int i=0;i<12;i++){ float a=float(i)*2.4+j, q=sqrt(float(i)+.5)*.0042; bl+=max(min(texture2D(uTex,uv+vec2(cos(a),sin(a)*uRes.x/uRes.y)*q).rgb,vec3(6.))-1.,0.); } c+=bl/12.*.42;
  c*=1.-dm*.22;
  if(uSunUv.z>0.){ vec2 s=clamp(uSunUv.xy,.002,.998); float vis=smoothstep(1.2,5.,texture2D(uTex,s).r)*uSunUv.z; vec2 e=(vUv-uSunUv.xy)*vec2(uRes.x/uRes.y,1.); c+=vec3(1.,.8,.55)*vis*(.13*exp(-dot(e,e)*9.)+.05*exp(-dot(e,e)*1.6)); }
  c*=1.22; c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14); c=pow(clamp(c,0.,1.),vec3(1./2.2));
  float l=dot(c,vec3(.3,.59,.11)); c=mix(vec3(l),c,1.04); c=mix(c,c*c*(3.-2.*c),.25); c*=mix(vec3(.97,1.,1.03),vec3(1.03,1.,.96),smoothstep(.2,.8,l));
  vec2 q=vUv-.5; c*=1.-.5*dot(q,q); c+=(h1(gl_FragCoord.xy+uT)-.5)*.014; gl_FragColor=vec4(c*uDim,1.);
}`;
