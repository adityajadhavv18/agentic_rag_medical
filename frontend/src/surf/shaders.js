import { WORLD_GLSL, C, LAM, coast } from "./world.js";
import { GALAXY_GLSL } from "./night.js";

/** Light and sky shared by every material, so sea, land, surfer and spray sit in the same afternoon, or the same night. */
export const SKY = /* glsl */ `
uniform vec3 uSun,uKey; uniform sampler2D uClouds,uGal,uNeb; uniform float uFade,uNight,uMoon; uniform mat3 uGalM;
#define SUNC uKey
#define DUSK(day,night) (uNight>.5?(night):(day))
#define GALDIR vec3(uGalM[0][2],uGalM[1][2],uGalM[2][2])
/** Clear night air: near-black indigo overhead, violet and rose at the horizon, silver around the moon. */
vec3 nightBase(vec3 d){
  float h=max(d.y,0.), m=max(dot(d,uSun),0.);
  vec3 c=mix(vec3(.040,.021,.082),vec3(.0085,.0070,.030),smoothstep(0.,.24,h)); c=mix(c,vec3(.0022,.0025,.0120),smoothstep(.14,.75,h));
  return c+vec3(.62,.50,.80)*(.020*pow(m,9.)+.055*pow(m,70.))+vec3(1.,.82,.86)*.16*pow(m,600.);
}
vec3 nebulaAt(vec3 d,float lod){ return textureLod(uNeb,vec2(atan(d.z,d.x)/6.2831853+.5,sqrt(clamp(asin(clamp(d.y,0.,1.))/1.5708,0.,1.))),max(lod-1.,0.)).rgb; }
${GALAXY_GLSL}
vec3 nightSky(vec3 d,float lod){ return nightBase(d)+nebulaAt(d,lod)+galaxyAt(d,lod)*.86; }
vec3 skyBase(vec3 d){
  if(uNight>.5) return nightBase(d);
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
  p.y+=sea(rest,z)*mix(1.,.1,smoothstep(-300.,-30.,x1))*(1.-.6*s.steep*bendFade(p.x));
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
#ifdef LIP // only the lip has holes: anything that can discard stops the graphics chip from skipping hidden water
  if(lipT||lipB){ float e=lipT?q:1.-q; float t=nz(vec2(R0.y*.071,e*.5-uT*.35)).x*.55+nz(vec2(R0.y*.23,e*1.3-uT*.9)).x*.45; if(e>.60+t*.62) discard; }
#endif
  vec3 V=cameraPosition-vW; float dist=length(V); V/=dist;
  float hgt=clamp(vW.y/max(A,.5),0.,1.2), face=(seg>1.5&&seg<3.5)?1.:0.;
  float onFace=seg<1.5?0.:(1.-smoothstep(max(A,1.)*.9,max(A,1.)*2.1,vK.z))*steep;

  // --- surface: real ripples at three scales
  mat2 r1=mat2(.8,.6,-.6,.8);
  vec4 a=texture2D(uD1,R0/61.), b=texture2D(uD1,r1*R0/23.7), f=texture2D(uD2,R0/8.3), f2=texture2D(uD2,r1*R0/2.9);
  float n1=1.-smoothstep(60.,420.,dist), n2=1.-smoothstep(12.,90.,dist), shoalK=mix(1.,.45,smoothstep(-260.,-30.,vX1));
  vec2 sl=(a.xy*.85+(b.xy*r1)*.62+f.xy*.62*n1+(f2.xy*r1)*.42*n2)*shoalK*mix(1.,.72,onFace)*DUSK(1.,.62);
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
  if(uNight>.5) lit=mix(.55,1.,shade)*(1.-.6*c*face);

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

  float lagK=smoothstep(-420.,-90.,vX1);
  // --- night: luminous blue shallows over pale sand, dark reef, and waves that glow where they are thin
  if(uNight>.5){
    vec3 nd=vec3(.0012,.0042,.0170), nb=vec3(.0040,.0230,.0640), nt=vec3(.008,.125,.270), na=vec3(.035,.40,.56);
    body=mix(nd,nb,clamp(.32+(big-.5)*1.2+(med-.5)*.9+a.z*.55,0.,1.));
    body+=mix(nt,na,c*.6+.35*pow(hgt,5.))*thin*(.22+1.25*veil*veil)*(.85+.9*a.z+.5*b.z);
    if(lipB) body+=mix(nt,na,sheet)*c*(.08+.45*smoothstep(.28,.72,sheet)*pow(1.-q*.75,1.2));
    if(lipT) body+=na*.14*c;
    body+=nt*clamp(a.z*.9+b.z*.4,0.,1.)*.20*n1;
    float reef=smoothstep(.50,.64,nz(R0/vec2(88.,151.)).x*.7+nz(R0/31.).x*.3), lag=smoothstep(-420.,-110.,vX1);
    vec3 lagoon=mix(vec3(.010,.105,.290),vec3(.045,.270,.560),smoothstep(-170.,-20.,vX1))*(.82+.36*med+.5*a.z);
    body=mix(body,lagoon,lag*.92); body=mix(body,vec3(.012,.022,.095),reef*lag*(1.-shallow)*.80);
    body=mix(body,vec3(.17,.33,.60),smoothstep(-24.,-2.,vX1)*.75);
  }

  // --- what it mirrors
  vec3 R=reflect(-V,n); R.y=DUSK(abs(R.y)+.01,sqrt(R.y*R.y+.004)); /* rounded, or the fold shows as thin lines */ R=normalize(R);
  float rough=.06+.16*smoothstep(20.,900.,dist);
  // rough water never becomes a full mirror near the horizon, because you mostly see the near sides of ripples
  float nv=max(dot(n,V),0.); nv=mix(nv,max(nv,.20),.55+.45*smoothstep(10.,200.,dist)); float F=.02+.90*pow(1.-nv,5.);
  F*=mix(1.,.45,onFace);
  vec3 refl;
  if(uNight>.5){ // stretch the reflection downwards, the way rippled water draws lights out into long streaks
    F=clamp((.035+.80*pow(1.-nv,3.1))*mix(1.,.55,onFace),0.,.92); refl=vec3(0.); float up=.05+.05*smoothstep(10.,200.,dist);
    for(int i=0;i<3;i++){ vec3 r=normalize(R+vec3(0.,(float(i)-.9)*up*1.3,0.)); r.y=sqrt(r.y*r.y+.004); refl+=galaxyAt(r,3.4+5.*rough); } refl=(refl*.29+nightBase(R)+nebulaAt(R,3.5+5.*rough))*1.7;
  } else { vec4 ck=cloudAt(R,3.5+5.*rough); refl=skyBase(R)*(1.-ck.a*.75)+ck.rgb*.42; }
  float occ=0.;
  if(vK.z>-.5&&seg>1.5){ occ=smoothstep(-.3,.4,(A-vW.y)/max(vK.z,.8)-R.y/max(-R.x,.02))*step(R.x,0.)*smoothstep(.1,.6,steep); refl=mix(refl,DUSK(navy+teal*.16*(1.+c),vec3(.004,.030,.075)*(1.+c)),occ); }
  vec3 col=mix(body*(.6+.4*shade),refl,clamp(F,0.,1.));

  // --- sun glitter
  vec3 H=normalize(uSun+V); float nh=max(dot(n,H),0.), al=.006+.05*rough, dn=nh*nh*(al-1.)+1.;
  float D=al/(3.1416*dn*dn), Fh=.02+.98*pow(1.-max(dot(V,H),0.),5.);
  col+=SUNC*min(D*Fh*.42*smoothstep(0.,.15,dot(n,uSun)),14.)*lit*(1.-occ);

  if(uNight>.5){
    // the moon's path: wider and softer than the sun's
    float al2=.012+.055*rough, dn2=nh*nh*(al2-1.)+1.; col+=vec3(.90,.84,1.)*min(al2/(3.1416*dn2*dn2)*(.05+.95*pow(1.-max(dot(V,H),0.),5.))*.40,1.25)*mix(1.,.22,onFace)*uMoon*(1.-occ);
    // starlight caught on ripples: pinpoints that stay small at any distance
    float lv=log2(max(dist,5.)*.050), l0=floor(lv); for(int j=0;j<2;j++){ float cs=exp2(l0+float(j)); vec2 g=R0/cs, id=floor(g); vec4 h=fract(sin(vec4(dot(id,vec2(127.1,311.7)),dot(id,vec2(269.5,183.3)),dot(id,vec2(419.2,371.9)),dot(id,vec2(83.7,241.1)))+l0+float(j))*43758.5453);
      float dd=length((g-id-.15-.7*h.xy)*vec2(1.,1.)), tw=pow(.5+.5*sin(uT*(1.2+3.*h.z)+h.w*6.28),6.); col+=mix(vec3(.55,.85,1.),vec3(1.,.80,1.),h.x)*exp(-dd*dd*1500.)*tw*step(.52,h.z)*(j==0?1.-(lv-l0):lv-l0)*(1.1+2.2*lagK)*(1.-occ); }
  }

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
  if(uNight>.5){ float holes=smoothstep(.30,.62,nz(fp/5.3).w*.6+nz(r1*fp/1.9).w*.4); k*=mix(.30,1.,holes)*(.62+.38*max(max(splash,wk.y),c)); }
  vec3 fc=SUNC*1.18*fl*lit+DUSK(mix(vec3(.13,.19,.28),vec3(.27,.36,.48),fn.y*.5+.5),mix(vec3(.03,.05,.15),vec3(.15,.19,.38),fn.y*.5+.5)+vec3(.14,.09,.18)*max(dot(fn,GALDIR),0.)); fc*=.62+.5*lump;
  if(lipB) fc=mix(fc,DUSK(aqua*.8+.20,vec3(.05,.26,.42)),.42);
  col=mix(col,fc,k*mix(.72,.97,thick));
  // milky water where bubbles hang under the surface
  col+=DUSK(teal*.42,vec3(.004,.10,.21)*.55)*smoothstep(.25,1.,cov)*(1.-k)*(.35+.65*lit);
  if(uNight>.5){ // plankton that lights up wherever the water is stirred
    float grain=nz(R0/1.3+uT*.05).x*nz(r1*R0/.47).x*2.6, stir=max(max(wk.y*1.5,wk.x*.40),max(splash*.75,boil*.20)); if(lipB) stir=max(stir,.40*c*smoothstep(.8,.2,q)); if(lipT) stir=max(stir,.30*c*q); if(seg<.5) stir=max(stir,.55*c*smoothstep(.80,1.,hgt));
    stir=max(stir,exp(-pow((vX1-edge+3.)/3.2,2.))*.55);
    col+=vec3(.012,.34,.86)*stir*(.25+1.25*grain)+vec3(.25,.75,1.)*pow(clamp(grain,0.,1.2),6.)*stir*1.2;
  }

  col=haze(col,-V,dist,DUSK(.00021,.00013));
  if(!(col.r+col.g+col.b<1e4)) col=skyBase(vec3(-V.x,.03,-V.z))*.6;
  gl_FragColor=vec4(col,1.);
}`;

// ---------------------------------------------------------------- sky
export const skyVert = /* glsl */ `varying vec3 vD; void main(){ vD=position; vec4 p=projectionMatrix*mat4(mat3(viewMatrix))*vec4(position,1.); gl_Position=p.xyww; }`;
export const skyFrag = /* glsl */ `
precision highp float;
${SKY}
uniform sampler2D uNoise; uniform float uT; uniform vec3 uMa[3],uMb[3]; uniform vec2 uMk[3]; varying vec3 vD;
void main(){
  vec3 d=normalize(vD); float m=max(dot(d,uSun),0.);
  if(uNight>.5){
    vec3 c=nightSky(d,0.), r=normalize(cross(vec3(0.,1.,0.),uSun)), u=cross(uSun,r); vec2 p=vec2(-dot(d,r),dot(d,u))/.0500; float l=length(p);
    if(l<1.06&&m>.9){ // the moon: dark plains, bright ray craters, soft shading towards the edge
      vec3 n=vec3(p,sqrt(max(1.-l*l,0.))); vec2 s=p*(1.+.25*l*l);
      float sea=smoothstep(.47,.62,texture2D(uNoise,s*.105+vec2(.37,.62)).x*.75+texture2D(uNoise,s*.31+.2).x*.25-.05*p.x), rough=texture2D(uNoise,s*.55+.1).x, cr=0.;
      vec2 t=p-vec2(-.18,-.62); float tl=length(t); cr+=exp(-tl*tl*300.)*.35+.10*exp(-tl*3.)*smoothstep(.45,.75,texture2D(uNoise,vec2(atan(t.y,t.x)*.9,.3)).x);
      t=p-vec2(-.42,.10); cr+=.22*exp(-dot(t,t)*90.); t=p-vec2(.30,-.28); cr+=.10*exp(-dot(t,t)*200.);
      vec3 mc=mix(vec3(1.,.93,.88),vec3(.50,.50,.62),sea*.95)*(.78+.40*rough)+cr; mc*=pow(clamp(dot(n,normalize(vec3(-.32,.34,.88))),0.,1.),.38)*1.22; mc*=mc*.85; mc+=c*.6; mc=mix(mc,vec3(1.35,.95,.90)*dot(mc,vec3(.33)),smoothstep(.30,.04,d.y)*.35);
      c=mix(c,mc,smoothstep(1.02,.975,l)); }
    for(int i=0;i<3;i++){ if(uMk[i].x<.004) continue; // shooting stars; x = brightness, y = how thin
      vec3 ab=uMb[i]-uMa[i]; float k=clamp(dot(d-uMa[i],ab)/max(dot(ab,ab),1e-7),0.,1.), dd=length(d-uMa[i]-ab*k); c+=vec3(.8,.9,1.)*exp(-dd*dd*uMk[i].y)*k*k*uMk[i].x; }
    gl_FragColor=vec4(c,1.); return; }
  vec3 c=skyBase(d);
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
#if defined(TREES)||defined(SHADOW)
uniform float uT; varying float vTop;
#endif
#ifdef SHADOW
uniform vec3 uSun;
float coastZ(float z){ return ${coast.glsl}; }
#endif
void main(){ vC=color; vec4 p=vec4(position,1.); vN=normal;
#if defined(TREES)||defined(SHADOW)
  mat3 m=mat3(instanceMatrix); vN=normalize(m*normal); vTop=position.y; float k=position.y*SWAY; p.x+=sin(uT*1.3+instanceMatrix[3].z)*k*k*.12; p=instanceMatrix*p; vC*=.75+.5*fract(instanceMatrix[3].x*3.7);
#endif
  vec4 w=modelMatrix*p;
#ifdef SHADOW
  // the same palm, pressed flat onto the sand along the light
  vec3 l=normalize(vec3(uSun.x,max(uSun.y,.50),uSun.z)); w.xz-=l.xz/l.y*max(w.y-instanceMatrix[3].y,0.); float sd=w.x-coastZ(w.z); w.y=2.6*smoothstep(0.,42.,sd)+1.7*smoothstep(38.,70.,sd)+.10; vTop=smoothstep(2.,9.,sd)*(1.-smoothstep(62.,74.,sd));
  vW=w.xyz; w.xyz=mix(w.xyz,cameraPosition,.05); gl_Position=projectionMatrix*viewMatrix*w; return;
#endif
  vW=w.xyz; vL=p.xz; gl_Position=projectionMatrix*viewMatrix*w; }`;
export const palmShadeFrag = /* glsl */ `
precision highp float;
${SKY}
varying vec3 vC,vN,vW; varying vec2 vL; varying float vTop;
void main(){ vec3 V=cameraPosition-vW; float dist=length(V); V/=dist; if(vTop<.02) discard;
  vec3 c=haze(DUSK(vec3(.150,.140,.125),vec3(.120,.075,.185)),-V,dist,.00019); gl_FragColor=vec4(mix(vec3(3.),c,smoothstep(0.,.6,vTop)*smoothstep(700.,350.,dist)),1.); }`;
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
  if(wet>.05){ float F=pow(1.-max(dot(n,V),0.),5.); vec3 R=reflect(-V,normalize(vec3(n.x*.2,1.,n.z*.2))); c+=DUSK(skyBase(R),nightSky(R,4.)*2.2)*DUSK(F,.10+F)*wet*.5; }
  if(uNight>.5){ float sand=(1.-veg)*smoothstep(.12,.30,vC.r); c*=mix(vec3(.80,.95,1.35),vec3(1.40,1.20,2.50),sand); }
#endif
  float s=max(dot(n,uSun),0.); s=mix(s,.5+.5*s,tr);
  c*=DUSK(1.,.8)*ao*(SUNC*2.5*s+DUSK(mix(vec3(.12,.15,.13),vec3(.30,.42,.60),n.y*.5+.5),mix(vec3(.06,.07,.15),vec3(.34,.34,.56),n.y*.5+.5)+vec3(.50,.36,.50)*max(dot(n,GALDIR)*.85+.15,0.))+DUSK(vec3(.09,.08,.04),vec3(0.)));
  c+=vC*DUSK(vec3(.9,1.,.3),vec3(.5,.7,.9))*tr*pow(max(dot(-V,uSun),0.),3.)*.8;
  gl_FragColor=vec4(haze(c,-V,dist,DUSK(.00019,.00016)),1.);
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
  vec3 L=SUNC*2.7*wrap*uLit+DUSK(mix(vec3(.035,.115,.15),vec3(.27,.38,.53),n.y*.5+.5),mix(vec3(.05,.13,.26),vec3(.28,.27,.46),n.y*.5+.5)+vec3(.42,.30,.44)*max(dot(n,GALDIR)*.7+.3,0.)); c*=L*mix(1.,vAo,.75);
  vec3 H=normalize(uSun+V); float fr=pow(1.-max(dot(n,V),0.),4.);
  c+=SUNC*(pow(max(dot(n,H),0.),46.)*gl+pow(max(dot(n,H),0.),9.)*.05)*uLit*smoothstep(0.,.2,d);
  c+=skyBase(reflect(-V,n))*fr*DUSK(.30,1.6)*gl*vAo+uNight*vec3(.30,.26,.50)*fr*.35*vAo;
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
precision highp float; uniform sampler2D uPuff; uniform vec3 uSun; uniform float uNight; varying vec2 vQ; varying vec4 vD; varying float vF;
void main(){ float a; vec3 c;
  if(vD.w<0.){ float r=length(vQ); a=smoothstep(1.,.1,r); c=mix(vec3(.45,.60,.70),vec3(1.5,1.3,1.08),vD.z); }
  else { float s=floor(vD.w*4.); vec4 p=texture2D(uPuff,(vQ*.49+.5+vec2(mod(s,2.),floor(s/2.)))*.5); a=p.r; c=mix(vec3(.20,.29,.39),mix(vec3(.55,.56,.60),vec3(1.22,1.02,.80),p.g),vD.z); }
  if(uNight>.5) c=vD.w<0.?mix(vec3(.10,.42,.80),vec3(.55,.75,1.),vD.z):c*vec3(.34,.42,.74)+vec3(.0,.03,.07);
  gl_FragColor=vec4(c,a*vD.y*vF); }`;

// ---------------------------------------------------------------- final picture
/** Light bleeding from bright spray, glitter and the moon: a small bright-parts copy, then a soft blur of it. */
export const brightFrag = /* glsl */ `
precision highp float; uniform sampler2D uTex; uniform vec2 uPix; varying vec2 vUv;
void main(){ vec3 c=vec3(0.); for(int i=0;i<4;i++) c+=max(min(texture2D(uTex,vUv+uPix*(vec2(float(i-(i/2)*2),float(i/2))*2.-1.)).rgb,vec3(6.))-1.,0.); gl_FragColor=vec4(c*.25,1.); }`;
export const glowFrag = /* glsl */ `
precision highp float; uniform sampler2D uTex; uniform vec2 uPix; varying vec2 vUv;
void main(){ vec3 c=vec3(0.); float s=0.; for(int i=0;i<18;i++){ float a=float(i)*2.39996, r=sqrt(float(i)+.5), w=exp(-r*r*.10); c+=texture2D(uTex,vUv+vec2(cos(a),sin(a))*r*1.7*uPix).rgb*w; s+=w; } gl_FragColor=vec4(c/s,1.); }`;

export const postFrag = /* glsl */ `
precision highp float;
uniform sampler2D uTex,uGlow; uniform vec2 uRes,uFocus; uniform float uSharp; uniform vec3 uSunUv; uniform float uBlur,uWet,uT,uDim,uNight; varying vec2 vUv;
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
  if(uSharp>.01){ // crisp edges: push each pixel away from its neighbours, but never past the brightest or darkest of them
    vec2 e=1./uRes; vec3 n=texture2D(uTex,uv+vec2(0.,e.y)).rgb, t=texture2D(uTex,uv-vec2(0.,e.y)).rgb, r=texture2D(uTex,uv+vec2(e.x,0.)).rgb, l=texture2D(uTex,uv-vec2(e.x,0.)).rgb;
    c=clamp(c+(c-(n+t+r+l)*.25)*uSharp*smoothstep(.004,.0,k),min(c,min(min(n,t),min(r,l))),max(c,max(max(n,t),max(r,l)))); }
  c+=texture2D(uGlow,uv).rgb*.42;
  c*=1.-dm*.22;
  if(uSunUv.z>0.){ vec2 s=clamp(uSunUv.xy,.002,.998); float vis=smoothstep(uNight>.5?.5:1.2,uNight>.5?1.4:5.,texture2D(uTex,s).r)*uSunUv.z; vec2 e=(vUv-uSunUv.xy)*vec2(uRes.x/uRes.y,1.); c+=(uNight>.5?vec3(.40,.34,.55):vec3(1.,.8,.55))*vis*(.13*exp(-dot(e,e)*9.)+.05*exp(-dot(e,e)*1.6)); }
  c*=uNight>.5?1.45:1.22; c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14); c=pow(clamp(c,0.,1.),vec3(1./2.2));
  float l=dot(c,vec3(.3,.59,.11)); c=mix(vec3(l),c,uNight>.5?1.12:1.04); c=mix(c,c*c*(3.-2.*c),.25); c*=mix(vec3(.97,1.,1.03),vec3(1.03,1.,.96),smoothstep(.2,.8,l));
  vec2 q=vUv-.5; c*=1.-.5*dot(q,q); c+=(h1(gl_FragCoord.xy+uT)-.5)*.014; gl_FragColor=vec4(c*uDim,1.);
}`;
