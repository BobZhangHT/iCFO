// Classic script for offline use. Also works as a side-effect ES import and CommonJS.
(function () {
'use strict';
const {log, log1p, exp, expm1, abs, min, max, sqrt, floor} = Math;
const sum = xs => xs.reduce((s,x)=>s+x,0);
const zeros = n => Array(n).fill(0);
function check(ok, message='Invalid design parameters') {
  if (!ok) throw new RangeError(message);
}
function cache(fn, limit=4096) {
  const map = new Map();
  return (...args) => {
    const key = args.join(',');
    if (!map.has(key)) {
      const value = fn(...args);
      if (map.size >= limit) map.clear();
      map.set(key,value);
    }
    return map.get(key);
  };
}
function add(x,y) {
  return min(x,y) === -Infinity ? max(x,y) : max(x,y)+log1p(exp(-abs(x-y)));
}

// Lanczos g=607/128. Combine the logarithms before subtracting the
// normalization term to avoid cancellation for disparate shapes.
const g = 607/128-.5;
const coeff = [57.1562356658629235,-59.5979603554754912,14.1360979747417471,
  -.4919138160976202,.3399464998481189e-4,.4652362892704858e-4,
  -.9837447530487956e-4,.1580887032249125e-3,-.2102644417241049e-3,
  .2174396181152126e-3,-.1643181065367639e-3,.8441822398385274e-4,
  -.2619083840158141e-4,.3689918265953162e-5];
function lanczos(x) {
  let s=.9999999999999971;
  for(let i=coeff.length-1;i>=0;i--) s+=coeff[i]/(x+i);
  return s;
}
function betaln(a,b) {
  check(a>0 && b>0 && Number.isFinite(a+b),'Invalid beta shapes');
  const t=a+b+g;
  return .9189385332046727-g-.5*log(t)
    -(a-.5)*log1p(b/(a+g))-(b-.5)*log1p(a/(b+g))
    +log(lanczos(a)*lanczos(b)/lanczos(a+b));
}
function fraction(a,b,x) {
  const safe = z => abs(z)<1e-300 ? 1e-300 : z;
  let c=1, d=1/safe(1-(a+b)*x/(a+1)), h=d;
  for(let i=1;i<=10000;i++) {
    const u=a+2*i;
    let f=i*(b-i)*x/((u-1)*u);
    d=1/safe(1+f*d); c=safe(1+f/c); h*=c*d;
    f=-(a+i)*(a+b+i)*x/(u*(u+1));
    d=1/safe(1+f*d); c=safe(1+f/c); h*=c*d;
    if(abs(c*d-1)<4e-16) return h;
  }
  throw Error('Beta fraction failed to converge');
}
function logCDF(a,b,lx,ly,norm) {
  if(lx===-Infinity) return -Infinity;
  if(ly===-Infinity) return 0;
  const x=exp(lx), lead=a*lx+b*ly-norm;
  if(x>(a+1)/(a+b+2)) {
    const q=lead-log(b)+log(fraction(b,a,exp(ly)));
    return log(-expm1(min(0,q)));
  }
  if(lead < -690 || lx < -230) {
    let term=1,s=1;
    for(let k=0;k<10000;k++) {
      term*=x*((a+b+k)/(a+1+k)); s+=term;
      if(term<=1e-16*s) return lead-log(a)+log(s);
    }
  }
  return lead-log(a)+log(fraction(a,b,x));
}
function beta(a,b,x,upper) {
  check(x>=0 && x<=1,'Invalid beta argument');
  const l=log(x), r=log1p(-x), norm=betaln(a,b);
  if(x>(a+1)/(a+b+2)) {
    const q=logCDF(b,a,r,l,norm);
    return upper ? exp(q) : -expm1(q);
  }
  const p=logCDF(a,b,l,r,norm);
  return upper ? -expm1(p) : exp(p);
}
const betainc=(a,b,x)=>beta(a,b,x,false);
const betaincc=(a,b,x)=>beta(a,b,x,true);

// Gauss-Legendre on (0,1), storing log weights.
const nodes=cache(n=>{
  const grid=Array(n);
  for(let i=0;i<(n+1)/2;i++) {
    let z=Math.cos(Math.PI*(i+.75)/(n+.5)), dp;
    for(let k=0;k<30;k++) {
      let p=1,q=0;
      for(let j=1;j<=n;j++) [p,q]=[((2*j-1)*z*p-(j-1)*q)/j,p];
      dp=n*(q-z*p)/(1-z*z);
      const next=z-p/dp;
      if(abs(next-z)<2e-16) break;
      z=next;
    }
    const lw=-log((1-z*z)*dp*dp);
    grid[i]=[(1-z)/2,lw]; grid[n-i-1]=[(1+z)/2,lw];
  }
  return grid;
},128);
const grid=cache((x,y,p,n)=>nodes(n).map(([t,w])=>{
  const l=log(t);
  return [log(x)+p*l,log(y-x*expm1(p*l)),w+log(p)-l];
}),256);
function triangle(x,y,a,b,c,d) {
  const n=max(96,floor(12*sqrt(max(a+b,c+d))));
  const ab=betaln(a,b), cd=betaln(c,d);
  let base=-Infinity, points;
  if(x>.9) {
    base=triangle(.5,.5,a,b,c,d);
    const span=log(.5)-log(y);
    points=nodes(max(128,n)).map(([t,w])=>{
      const v=log(.5)-span*t, u=log(-expm1(v));
      return [u,v,w+log(span)+v-u];
    });
  } else if(a+c<1e-4) {
    const cut=min(log(x),-45-log(max(1,b,d))), span=log(x)-cut;
    base=(a+c)*cut-log(a+c)-log(a)-ab-cd;
    if(!span) return base;
    points=nodes(max(n,192)).map(([t,w])=>{
      const u=cut+span*t;
      return [u,log(-expm1(u)),w+log(span)];
    });
  } else {
    const p=max(4,Math.ceil(6/(a+c)));
    points=grid(x,y,p,max(n,floor(7*sqrt(p*x/y))));
  }
  let total=base;
  for(const [u,v,w] of points)
    total=add(total,w+c*u+(d-1)*v-cd+logCDF(a,b,u,v,ab));
  return total;
}
const logMasses=cache((p,a,b,c,d)=>{
  check(p>0 && p<1);
  const q=1-p, u=log(p), v=log1p(-p);
  return Object.freeze([triangle(p,q,a,b,c,d),
    logCDF(a,b,u,v,betaln(a,b))+logCDF(d,c,v,u,betaln(d,c)),
    triangle(q,p,d,c,b,a)]);
},65536);
function odds([l,r,h],side) {
  check(side==='L'||side==='R');
  return (side==='R'?1:-1)*((add(l,r)-h)+(l-add(r,h)));
}
function logOddsRatioJoint4(phi,states,logs,side) {
  check(states.length===logs.length && logs.length>=1 && logs.length<=4 &&
    abs(sum(logs.map(exp))-1)<=1e-12,'Invalid mixture');
  let masses=Array(3).fill(-Infinity);
  logs.forEach((w,i)=>{
    if(w!==-Infinity) masses=logMasses(phi,...states[i]).map((v,j)=>add(masses[j],w+v));
  });
  return odds(masses,side);
}
const shape=(p,x,n)=>[p+x,1-p+(n-x)];
function binom(x,n,p) {
  if(p===0 || p===1) return +(x===n*p);
  return exp(-betaln(x+1,n-x+1)-log(n+1)+x*log(p)+(n-x)*log1p(-p));
}
function margin(x,n,l,h) {
  const a=x+1,b=n-x+1,t=betainc(a,b,l);
  return (t>.5 ? betaincc(a,b,l)-betaincc(a,b,h) : betainc(a,b,h)-t)/((h-l)*(n+1));
}
const optimLogGamma=cache((n,m,p,side)=>{
  if(!n&&!m) return -Infinity;
  const rows=[];
  for(let i=0;i<=n;i++) for(let j=0;j<=m;j++){
    const r=odds(logMasses(p,...shape(p,i,n),...shape(p,j,m)),side);
    const a=binom(i,n,p)*margin(j,m,p,min(2*p,1));
    const b=margin(i,n,0,p)*binom(j,m,p);
    rows.push(side==='L'?[r,a,b]:[r,b,a]);
  }
  rows.sort((a,b)=>a[0]-b[0]);
  let tail=0,left=0,best=Infinity,idx=0,delta=0;
  for(let i=rows.length-1;i>=0;i--) {
    rows[i].push(tail); tail+=rows[i][2];
  }
  for(let i=0;i<rows.length-1;i++){
    const [,a,b,right]=rows[i];
    left+=a; delta+=a-b;
    const err=left+right;
    if(err<best || (err===best && delta<0)) {
      best=err; idx=i; delta=0;
    }
  }
  // Match cfo._threshold: largest tied cutoff at the symmetric target.
  if(p===.5 && n===m){
    left=0;
    for(let i=0;i<rows.length-1;i++){
      left+=rows[i][1];
      if(left+rows[i][3]<=best+1e-12) idx=i;
    }
  }
  return best>1 ? -Infinity : rows[idx][0];
});

function pavaIsotonic(values,weights) {
  check(weights.length===values.length);
  const blocks=[];
  values.forEach((v,i)=>{
    let w=weights[i], n=1;
    check(w>0);
    while(blocks.length && blocks.at(-1)[0]>v) {
      const [u,t,k]=blocks.pop();
      v=(u*t+v*w)/(w+t); w+=t; n+=k;
    }
    blocks.push([v,w,n]);
  });
  return blocks.flatMap(([v,,n])=>Array(n).fill(v));
}
function fit(phi,means,weights,m,mask) {
  const idx=m.map((_,i)=>i).filter(i=>m[i] && !mask[i] && !mask[0]);
  const fitted=m.map(()=>null);
  let mtd=-1,best=Infinity;
  pavaIsotonic(idx.map(i=>means[i]),idx.map(i=>weights[i])).forEach((v,j)=>{
    const i=idx[j],d=abs(v+1e-10*(i+1)-phi);
    fitted[i]=v;
    if(d<best) {mtd=i; best=d;}
  });
  return {mtd,fitted,means,weights};
}
function betaVariance(a,b,n=a+b) {
  return a*b/(n*n*(n+1));
}
function cfoFit(p,x,m,mask=zeros(m.length),tau=.95) {
  const a=x.map(y=>y+p), b=m.map((n,i)=>(n-x[i])+(1-p));
  const first=m.findIndex((n,i)=>n>=3 && tail(a[i],b[i],p)>=tau);
  const excluded=mask.slice();
  if(first>=0) excluded.fill(true,first);
  return fit(p,a.map((v,i)=>v/(m[i]+1)),
    a.map((v,i)=>1/betaVariance(v,b[i],m[i]+1)),m,excluded);
}
const selectMtdCfo=(...args)=>cfoFit(...args).mtd;
function boinFit(p,x,m,mask=zeros(m.length)) {
  return fit(p,x.map((y,i)=>(y+.05)/(m[i]+.1)),
    m.map((n,i)=>(n+.1)**2*(n+1.1)/((x[i]+.05)*(n-x[i]+.05))),m,mask);
}
const selectMtdIcfo=(...args)=>fit(...args).mtd;
const selectMtdBoin=(...args)=>boinFit(...args).mtd;
function mulberry32(seed) {
  return ()=>{
    let t=seed=(seed+0x6D2B79F5)|0;
    t=Math.imul(t^(t>>>15),t|1);
    t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296;
  };
}
function counts(x,m) {
  check(m.length && x.length===m.length && m.every((n,i)=>Number.isSafeInteger(n)
    && Number.isSafeInteger(x[i]) && x[i]>=0 && x[i]<=n),'Require integer counts with 0 ≤ DLTs ≤ N.');
}
const tail=cache((a,b,p)=>betaincc(a,b,p));
function weight(p,e) {
  const on=log(p)+e,off=log1p(-p),t=add(on,off);
  return {p:e?exp(on-t):p,on:on-t,off:off-t};
}
class CFO {
  constructor(phi=.3,{coherenceGuard=false,tauElim=.95}={}) {
    check(phi>0 && phi<1 && tauElim>0 && tauElim<1);
    Object.assign(this,{phi,coherenceGuard,tauElim});
  }
  weights(x,m) {
    counts(x,m);
    return {omega:zeros(m.length),omega_g:null,local:zeros(m.length)};
  }
  base(x,n) { return shape(this.phi,x,n); }
  posterior(x,m) {
    counts(x,m);
    return x.map((y,i)=>{
      const [a,b]=this.base(y,m[i]);
      return {mean:a/(a+b),tail:tail(a,b,this.phi),borrowed:0};
    });
  }
  step(c,x,m,mask) {
    const w=this.weights(x,m);
    if(m[c]>=3 && this.unsafe(c,x,m,w)) mask.fill(true,c);
    return this.transition(c,x,m,mask,w);
  }
  transition(c,x,m,mask,w) {
    const p=this.phi;
    if(mask[0]) return -1;
    if(mask[c]) {
      while(mask[c]) c--;
      return c;
    }
    const guard=this.coherenceGuard && m[c], rate=x[c]/m[c];
    const vote=(side,i)=>this.pair(side,i,x,m,w)>optimLogGamma(m[i],m[i+1],p,side);
    const left=c>0 && (!guard||rate>p) && vote('L',c-1);
    const right=c+1<m.length && !mask[c+1] && (!guard||rate<p) && vote('R',c);
    return c+Number(right)-Number(left);
  }
  pair(side,i,x,m) {
    return odds(logMasses(this.phi,...this.base(x[i],m[i]),...this.base(x[i+1],m[i+1])),side);
  }
  unsafe(i,x,m) {return tail(...this.base(x[i],m[i]),this.phi)>=this.tauElim;}
  decision(c,x,m,mask=m.map(()=>false)) {
    check(Number.isInteger(c) && c>=0 && c<m.length && !mask[c] && mask.length===m.length &&
      mask.every((v,i)=>v || !mask[i-1]),'Select an eligible current dose. Eliminate all higher levels together.');
    const eliminated=mask.slice(),next_dose=this.step(c,x,m,eliminated);
    return {next_dose,eliminated,early_stop:next_dose===-1,...this.weights(x,m)};
  }
  selection(x,m,mask) {return cfoFit(this.phi,x,m,mask,this.tauElim);}
  selectMtd(x,m,mask=zeros(m.length)) {return this.selection(x,m,mask).mtd;}
  finish(x,m,mask) {return {mtd:this.selectMtd(x,m,mask)};}
  simulateTrial(p,{seed=20261225,ncohort=8,cohortSize=3,start=0,U=null}={},steps=null) {
    check(p.length && p.every(v=>v>=0 && v<=1) && [ncohort,cohortSize].every(n=>Number.isInteger(n)&&n>0)
      && Number.isInteger(start) && start>=0 && start<p.length);
    const random=mulberry32(seed);
    U??=p.map(()=>Array.from({length:ncohort*cohortSize},random));
    const x=zeros(p.length),m=zeros(p.length),eliminated=p.map(()=>false),trajectory=[];
    let c=start;
    for(let t=0;t<ncohort && c>=0;t++) {
      trajectory.push(c);
      const dose=c,before=x[c];
      for(let j=0;j<cohortSize;j++) x[c]+=Number(U[c][m[c]++]<p[c]);
      c=this.step(c,x,m,eliminated);
      if(steps) {
        const w=this.weights(x,m);
        const action=c<0?'Stop trial':eliminated[dose]?'Eliminate':c<dose?'De-escalate':c>dose?'Escalate':'Stay';
        steps.push({cohort:t+1,dose,dlts:x[dose]-before,cumX:x.slice(),cumM:m.slice(),
          omega_g:w.omega_g??0,omega_c:w.omega[dose],nextDose:c,action,eliminated:eliminated.slice()});
      }
    }
    const w=this.weights(x,m),treated=w.omega.filter((_,i)=>m[i] && this.cap?.[i]);
    return {x,m,eliminated,trajectory,early_stop:eliminated[0],mtd:this.selectMtd(x,m,eliminated),
      final_omega_g:w.omega_g,mean_omega_treated:treated.length?sum(treated)/treated.length:null};
  }
}
function traceTrial(design,pTrue,opts={}) {
  const steps=[];
  const {mtd,early_stop,eliminated,x,m}=design.simulateTrial(pTrue,opts,steps);
  return {mtd,early_stop,eliminated,x,m,steps};
}

function safetyEliminationTable(phi,tauElim,minM=3,maxM=18) {
  check(phi>0 && phi<1 && tauElim>=0 && tauElim<=1 &&
    Number.isSafeInteger(minM) && Number.isSafeInteger(maxM) && minM>=0 && maxM>=minM);
  return Array.from({length:maxM-minM+1},(_,i)=>{
    const m=minM+i;
    for(let x=0;x<=m;x++) {
      const tailProb=tail(...shape(phi,x,m),phi);
      if(tailProb>=tauElim) return {m,xElim:x,tailProb};
    }
    return {m,xElim:null,tailProb:null};
  });
}
class ICFO extends CFO {
  constructor(hx,hm,phi=.3,{mMax=6,piG=.5,piL=.8,borrowingMode='global_local',
    coherenceGuard=true,safetyGuard=true,tauElim=.95,mtdMode='icfo_pava'}={}) {
    super(phi,{coherenceGuard,tauElim});
    counts(hx,hm);
    check(mMax>=0 && [piG,piL].every(v=>v>=0 && v<=1) &&
      ['global_local','local_only'].includes(borrowingMode) &&
      ['icfo_pava','current_pava'].includes(mtdMode));
    this.mtdMode=mtdMode;
    this.piG=borrowingMode==='local_only'?1:piG;
    this.safetyGuard=safetyGuard;
    this.cap=hm.map(n=>min(n,mMax));
    this.prior=hm.map((n,i)=>{
      const eta=n?this.cap[i]/n:0;
      return [phi+eta*hx[i],1-phi+eta*(n-hx[i])];
    });
    this.evidence=cache((i,x,n)=>{
      const info=this.info(i,x,n),base=this.base(x,n);
      const lr=this.cap[i] && n ? (betaln(...info)-betaln(...this.prior[i]))
        -(betaln(...base)-betaln(phi,1-phi)):0;
      const p=this.cap[i]?piL:0;
      return {lr,term:lr?add(log(p)+lr,log1p(-p)):0,...weight(p,lr)};
    });
  }
  info(i,x,n) {
    const [a,b]=this.prior[i];
    return [a+x,b+(n-x)];
  }
  weights(x,m) {
    counts(x,m); check(m.length===this.cap.length);
    const locals=x.map((y,i)=>this.evidence(i,y,m[i]));
    const global=weight(this.piG,sum(locals.map(v=>v.term)));
    return {global,locals,omega_g:global.p,omega:locals.map(v=>v.p*global.p),
      local:locals.map(v=>v.p),bf:locals.map(v=>exp(v.lr))};
  }
  dose(i,x,n,w) {
    const [a,b]=this.info(i,x,n),[c,d]=this.base(x,n),z=w.omega[i];
    const g=w.global,l=w.locals[i],current=tail(c,d,this.phi);
    const mu1=a/(a+b),mu0=c/(n+1),delta=mu1-mu0;
    const variance=z*betaVariance(a,b)+(1-z)*betaVariance(c,d,n+1)+z*(1-z)*delta*delta;
    return {mean:z*mu1+(1-z)*mu0,variance,borrowed:z*this.cap[i],current,
      tail:exp(g.on+l.on)*tail(a,b,this.phi)+exp(add(g.off,g.on+l.off))*current};
  }
  posterior(x,m) {
    const w=this.weights(x,m);
    return x.map((y,i)=>this.dose(i,y,m[i],w));
  }
  unsafe(i,x,m,w) {
    return (this.safetyGuard && super.unsafe(i,x,m)) || this.dose(i,x[i],m[i],w).tail>=this.tauElim;
  }
  screen(x,m,mask,w) {
    const first=m.findIndex((n,i)=>!mask[i] && n>=3 && this.unsafe(i,x,m,w));
    if(first>=0) mask.fill(true,first);
  }
  step(c,x,m,mask) {
    const w=this.weights(x,m);
    this.screen(x,m,mask,w);
    return this.transition(c,x,m,mask,w);
  }
  pair(side,i,x,m,w) {
    const g=w.global,l=w.locals[i],r=w.locals[i+1];
    if(g.on===-Infinity || (l.on===-Infinity && r.on===-Infinity)) return super.pair(side,i,x,m);
    const logs=[g.on+l.on+r.on,g.on+l.on+r.off,g.on+l.off+r.on,add(g.off,g.on+l.off+r.off)];
    const a=this.info(i,x[i],m[i]),b=this.info(i+1,x[i+1],m[i+1]);
    const u=this.base(x[i],m[i]),v=this.base(x[i+1],m[i+1]);
    return logOddsRatioJoint4(this.phi,[a.concat(b),a.concat(v),u.concat(b),u.concat(v)],logs,side);
  }
  selection(x,m,mask=zeros(m.length)) {
    const w=this.weights(x,m);
    mask=mask.slice();
    this.screen(x,m,mask,w);
    if(this.mtdMode==='current_pava') return super.selection(x,m,mask);
    const post=x.map((y,i)=>this.dose(i,y,m[i],w));
    return fit(this.phi,post.map(v=>v.mean),post.map(v=>1/v.variance),m,mask);
  }
}
const boundaries=cache((p,n,q,s)=>{
  const lo=.6*p,hi=1.4*p,prior=[0,0,0];
  for(let i=0;i<=s;i++) {
    const likelihood=[p,lo,hi].map(t=>t**i*(1-t)**(s-i));
    const scale=binom(i,s,q)/sum(likelihood);
    likelihood.forEach((v,k)=>prior[k]+=v*scale);
  }
  const [a,b,c]=prior;
  let e=(log((1-lo)/(1-p))+log(b/a)/n)/log(p*(1-lo)/(lo*(1-p)));
  let d=(log((1-p)/(1-hi))+log(a/c)/n)/log(hi*(1-p)/(p*(1-hi)));
  if(e>d) e=d=(e+d)/2;
  return [e,d].map(t=>max(0,min(1,t)));
});
class BOIN extends CFO {
  constructor(p=.3,skeleton=[],pess=0) {
    super(p);
    this.q=skeleton;
    this.s=Array.isArray(pess)?pess:skeleton.map(()=>pess);
    check(p<1/1.4 && skeleton.length===this.s.length && skeleton.every(v=>v>=0&&v<=1)
      && this.s.every(v=>Number.isInteger(v)&&v>=0),'BOIN requires φ < 1/1.4 and valid priors.');
  }
  selection(x,m,mask) {return boinFit(this.phi,x,m,mask);}
  base(y,n) {return [1+y,1+n-y];}
  step(i,x,m,mask) {
    counts(x,m); check(!this.q.length || this.q.length===m.length);
    const n=m[i],r=x[i]/n;
    if(n>=3 && tail(...this.base(x[i],n),this.phi)>.95) mask.fill(true,i);
    if(mask[0]) return -1;
    if(mask[i]) return i-1;
    const [e,d]=boundaries(this.phi,n,this.q[i]??this.phi,this.s[i]??0);
    if(r<e && i+1<m.length && !mask[i+1]) return i+1;
    return r>d?max(0,i-1):i;
  }
}
class iBOIN extends BOIN {
  constructor(p,q,s=3) {super(p,q,s);}
}
class iBOINR extends iBOIN {
  constructor(p,q,s=3) {
    super(p,q,s);
    const dist=q.map(t=>abs(t-p)),stop=1+dist.findIndex(t=>t<=min(...dist)+Number.EPSILON);
    if(2*stop>=q.length) this.s=this.s.slice().fill(0,stop);
  }
}
const api={traceTrial,safetyEliminationTable,betaln,betainc,betaincc,nodes,logMasses,logOddsRatioJoint4,optimLogGamma,
  pavaIsotonic,selectMtdIcfo,selectMtdCfo,selectMtdBoin,ICFO,CFO,BOIN,iBOIN,iBOINR,'iBOIN-R':iBOINR,mulberry32};
if(typeof window!=='undefined') window.ICFOEngine=api;
if(typeof module!=='undefined') module.exports=api;
})();
