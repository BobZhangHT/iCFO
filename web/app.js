'use strict';
const E=window.ICFOEngine, $=id=>document.getElementById(id);
const presets=[
  ['Eribulin',['0.7','1.0','1.4','2.0'],[0,0,0,1],[0,3,0,7],[0,0,0,3],[3,3,3,3],3,[.05,.12,.30,.75]],
  ['Edotecarin',['8','11','13','15'],[0,0,1,4],[3,6,9,9],[0,1,0,0],[3,6,3,3],3,[.03,.11,.14,.33]],
  ['S1',['d1','d2','d3','d4','d5'],[0,1,4,3,2],[6,9,12,6,3],[0,0,1,0,0],[3,3,3,0,0],2,[.05,.15,.30,.45,.60]]
];
const curves=[
  [['Eribulin Redesign (Upward Shift)',presets[0][7]],['Concordant',[.05,.10,.18,.30]],['Downward Shift',[.03,.06,.12,.22]]],
  [['Edotecarin Redesign (Concordant)',presets[1][7]],['Upward Shift',[.15,.30,.45,.65]],['Downward Shift',[.02,.05,.10,.18]]],
  [['S1 Concordant',presets[2][7]],['Upward Shift',[.15,.30,.45,.60,.75]],['Downward Shift',[.02,.08,.15,.30,.45]]]
];
const navy='#0f3d5e';
const parameters=[
  ['phi','Target DLT rate φ',.30,0,1],
  ['mMax','Historical ESS cap Mₘₐₓ',6,0,1000],
  ['piG','Global prior πɢ',.5,0,1],
  ['piL','Local prior πʟ',.8,0,1],
  ['tauElim','Elimination cutoff τ',.95,.001,.999]
];
const settings=[['size','Cohort size',3,1,12],['cohorts','Max cohorts',8,1,60],['seed','Random seed',20261225,0,4294967295]];
const input=([id,label,v,min,max],step='any')=>`<label>${label}<input type="number" id="${id}" value="${v}" min="${min}" max="${max}" required step="${step}"></label>`;
$('parameters').innerHTML=parameters.map(a=>input(a)).join('');
$('simulation').innerHTML=settings.map(a=>input(a,1)).join('')+
  '<label>Replicates / scenario<select id="reps"><option>200</option><option selected>500</option><option>1000</option><option>2000</option></select></label><label class="option"><input type="checkbox" id="local"> Include iCFO (Local-Only)</label>';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const fmt=(v,d=3)=>v==null?'—':v.toFixed(d);
const blue='#0072b2',teal='#00867b',red='#bf492d',slate='#74899c',gold='#b2720b';
let version=0,summary='',protocol='';
let cohortLog=[];
// The visible suffix includes permanent iCFO exclusions. Only manual ones apply to both designs.
let manualCut=Infinity;
const trialName=()=>$('trialName').value?.trim()||'Untitled trial';
const slug=()=>trialName().toLowerCase().replace(/[^\p{L}\p{N}]+/gu,'-').replace(/^-|-$/g,'')||'trial';
function load() {
  const j=$('preset').selectedIndex;
  const zeros=Array(5).fill(0);
  const [name,labels,hx,hm,x,m,c]=presets[j]??[
    j===3?'New Phase I Trial':'New First-in-Human Trial',
    zeros.map((_,i)=>'Dose '+(i+1)),zeros,zeros,zeros,zeros,0
  ];
  const scenarios=curves[j]??[
    ['Concordant',[.05,.15,.30,.45,.60]],['Upward Shift',[.15,.30,.45,.60,.75]],
    ['Downward Shift',[.02,.08,.15,.30,.45]]
  ];
  const params=Object.fromEntries(parameters.map(([id,,value])=>[id,value]));
  if(j===4) params.mMax=0;
  restore({
    trialName:name+(j<2?' Bridging':''),
    params:{...params,borrowingMode:'global_local',safetyGuard:true,coherenceGuard:j!==4},
    doses:labels.map((l,i)=>({label:l+(j<2?' mg/m²':''),hx:hx[i],hm:hm[i],x:x[i],m:m[i],current:i===c,eliminated:false})),
    simulation:{cohortSize:3,ncohort:j===0?6:8,seed:20261225,reps:500,includeLocal:false,
      scenarios:[...scenarios.map(([name,p])=>({name,p,target:'auto'})),
        {name:'All Toxic',p:[.45,.55,.65,.75,.85].slice(0,labels.length),target:-1}]},
    cohortLog:[]
  });
}
function restore({trialName,params,doses,simulation,cohortLog:log,manualCut:savedCut}) {
  $('trialName').value=trialName;
  for(const [id] of parameters) $(id).value=params[id];
  $('mode').value=params.borrowingMode;
  $('coherence').checked=params.coherenceGuard;
  $('safety').checked=params.safetyGuard;
  $('counts').replaceChildren();
  for(const d of doses) append(d.label,d.hx,d.hm,d.x,d.m,d.current,d.eliminated);
  $('size').value=simulation.cohortSize;
  $('cohorts').value=simulation.ncohort;
  $('seed').value=simulation.seed;
  $('reps').value=simulation.reps;
  $('local').checked=simulation.includeLocal;
  $('truth').replaceChildren();
  $('trialScenario').replaceChildren();
  for(const {name,p,target} of simulation.scenarios) addScenario(name,p,target);
  $('trialSeed').value=simulation.trialSeed??simulation.seed;
  cohortLog=log;
  // Older v1 files retain the pre-recording cutoff in the undo history.
  let cut=savedCut??cutoff(doses.map(d=>d.eliminated));
  if(savedCut===undefined) {
    for(let i=log.length-1;i>=0 && log[i].before?.afterCut===cut;i--) cut=log[i].before.cut;
  }
  manualCut=cut<doses.length?cut:Infinity;
  $('logN').value=3;
  $('logDlt').value=0;
  refresh();
  if(simulation.trialScenario) {
    $('trialScenario').selectedIndex=simulation.trialScenario;
    trace();
  }
}
function serializeTrial() {
  const {labels,hx,hm,x,m,mask,c,opts}=read();
  const scenarios=Array.from($('truth').rows,row=>{
    const data=scenario(row,opts.phi);
    if(row.querySelector('select').value==='auto') data.target='auto';
    return data;
  });
  const state={schema:'icfo-trial-v1',trialName:$('trialName').value.trim(),params:opts,
    doses:labels.map((label,i)=>({label,hx:hx[i],hm:hm[i],x:x[i],m:m[i],eliminated:mask[i],current:c===i})),
    simulation:{...dimensions(),seed:number($('seed')),reps:+$('reps').value,includeLocal:$('local').checked,
      scenarios,trialSeed:number($('trialSeed')),trialScenario:$('trialScenario').selectedIndex},cohortLog};
  if(cutoff(mask)<Math.min(manualCut,mask.length)) state.manualCut=Math.min(manualCut,mask.length);
  validateTrial(state);
  return JSON.stringify(state,null,2);
}
function validateTrial(state) {
  const check=(ok,field)=>{if(!ok) throw Error('Check '+field+'.');};
  const str=(v,n)=>typeof v==='string'&&v.trim()&&v.length<=n&&!/[\x00-\x1f]/.test(v);
  const bool=v=>typeof v==='boolean';
  const int=(v,min=0,max=Number.MAX_SAFE_INTEGER)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
  const range=(v,min,max)=>Number.isFinite(v)&&v>=min&&v<=max;
  check(state?.schema==='icfo-trial-v1','the trial file version (expected icfo-trial-v1)');
  const {params:o,doses,simulation:s,cohortLog:log}=state;
  check(str(state.trialName,80),'the trial name');
  for(const [id,label,,min,max] of parameters) check(range(o?.[id],min,max),label);
  check(o.phi>0&&o.phi<1,'the target rate (strictly between 0 and 1)');
  check(['global_local','local_only'].includes(o.borrowingMode)&&bool(o.safetyGuard)&&bool(o.coherenceGuard),'decision settings');
  check(Array.isArray(doses)&&int(doses.length,2,12),'the dose count (2–12)');
  const J=doses.length;
  if(state.manualCut!==undefined) check(int(state.manualCut,cutoff(doses.map(d=>d.eliminated)),J),'manual exclusions');
  doses.forEach((d,i)=>{
    check(str(d?.label,36)&&int(d.m)&&int(d.x,0,d.m)&&int(d.hm)&&int(d.hx,0,d.hm)
      &&bool(d.eliminated)&&bool(d.current)&&(!doses[i-1]?.eliminated||d.eliminated),'dose '+(i+1)+' and exclusions');
  });
  check(new Set(doses.map(d=>d.label.trim())).size===J&&doses.filter(d=>d.current).length===1,'dose labels and current dose');
  check(int(s?.cohortSize,1,12)&&int(s.ncohort,1,60)&&s.cohortSize*s.ncohort<=60&&int(s.seed,0,4294967295)
    &&[200,500,1000,2000].includes(s.reps)&&bool(s.includeLocal),'simulation settings');
  check(Array.isArray(s.scenarios)&&int(s.scenarios.length,1,8)
    &&int(s.trialSeed??0,0,4294967295)&&int(s.trialScenario??0,0,s.scenarios.length-1),'simulation scenarios');
  s.scenarios.forEach((r,i)=>check(str(r?.name,60)&&Array.isArray(r.p)&&r.p.length===J
    &&r.p.every(v=>range(v,0,1))&&(r.target==='auto'||int(r.target,-1,J-1)),'scenario '+(i+1)));
  check(Array.isArray(log),'the cohort history');
  log.forEach((r,i)=>{
    check(r?.step===i+1&&str(r.doseLabel,36)&&int(r.n,1,20)&&int(r.dlts,0,r.n)
      &&int(r.cumM,r.n)&&int(r.cumX,r.dlts,r.cumM-r.n+r.dlts),'cohort '+(i+1));
    if(r.before!==undefined) check(int(r.before?.current,0,J-1)&&int(r.before.cut,0,J)
      &&int(r.before.afterCut,0,r.before.cut),'undo data for cohort '+(i+1));
  });
}
function deserializeTrial(json) {
  let state;
  try {state=JSON.parse(json);}
  catch {throw Error('Invalid JSON. Choose a saved iCFO trial file.');}
  validateTrial(state);
  restore(state);
}
window.ICFODashboard={serializeTrial,deserializeTrial};
function reportError(e) {
  $('error').textContent=e.message;
  $('error').scrollIntoView({block:'nearest'});
}
$('saveTrial').onclick=()=>{
  try {
    download('icfo-trial-'+slug()+'.json',serializeTrial(),'application/json');
    $('error').textContent='';
  }
  catch(e) {reportError(e);}
};
$('loadTrial').onclick=()=>$('trialFile').click();
$('trialFile').onchange=async e=>{
  const file=e.target.files[0];
  if(!file) return;
  e.target.value='';
  try {deserializeTrial(await file.text());}
  catch(e) {reportError(Error('Could not load trial. '+e.message));}
};
function append(label,hx,hm,x,m,current,eliminated=false) {
  const i=$('counts').rows.length+1;
  const tr=$('counts').insertRow();
  tr.innerHTML=`<td><input aria-label="Dose ${i}" maxlength="36" value="${esc(label)}"></td>`+
    [hx,hm,x,m].map((v,k)=>`<td><input type="number" aria-label="${['Historical DLTs','Historical N','DLTs','N'][k]} dose ${i}" min="0" step="1" required value="${v}"></td>`).join('')+
    `<td><input type="checkbox" ${eliminated?'checked':''} aria-label="Eliminate dose ${i}"></td><td><input type="radio" name="current" aria-label="Current dose ${i}" ${current?'checked':''}></td>`;
}
function number(el) {
  if(!el.validity.valid) throw Error('Check '+(el.getAttribute('aria-label')||el.parentNode.textContent)+' and enter a value from '+el.min+' to '+(el.max||'a valid integer')+'.');
  return el.valueAsNumber;
}
function read() {
  const rows=Array.from($('counts').rows,r=>Array.from(r.querySelectorAll('input')));
  const labels=rows.map(r=>r[0].value.trim());
  if(labels.includes('')||new Set(labels).size!==labels.length) throw Error('Enter a unique label for each dose.');
  const [hx,hm,x,m]=[1,2,3,4].map(j=>rows.map(r=>number(r[j])));
  const mask=rows.map(r=>r[5].checked),c=rows.findIndex(r=>r[6].checked);
  const opts=Object.fromEntries(parameters.map(([id])=>[id,number($(id))]));
  Object.assign(opts,{borrowingMode:$('mode').value,safetyGuard:$('safety').checked,coherenceGuard:$('coherence').checked});
  if(opts.phi<=0||opts.phi>=1) throw Error("Enter a target DLT rate strictly between 0 and 1.");
  const design=new E.ICFO(hx,hm,opts.phi,opts);
  const post=design.posterior(x,m);
  const manualMask=mask.map((_,i)=>i>=manualCut);
  return {labels,hx,hm,x,m,mask,manualMask,c,opts,design,post};
}
const table=(headers,rows)=>`<div class="scroll"><table><thead><tr>${headers.map(h=>'<th>'+h+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
const legend=items=>'<div class="legend">'+items.map(([label,color])=>`<span><i style="background:${color}"></i>${esc(label)}</span>`).join('')+'</div>';
const svg=(title,w,h,body)=>`<div class="scroll"><svg role="img" aria-label="${esc(title)}" viewBox="0 0 ${w} ${h}"><title>${esc(title)}</title>${body}</svg></div>`;
const text=(x,y,t,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}">${esc(t)}</text>`;
const bar=(x,y,w,h,color)=>`<rect x="${x}" y="${y}" width="${w}" height="${Math.max(0,h)}" rx="2" fill="${color}"/>`;
const line=(x,y,u,v,color,dash='')=>`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="1.5" stroke-dasharray="${dash}"/>`;
function bars(title,labels,a,b,maxB,notes=[]) {
  const w=Math.max(460,40+labels.length*104),step=(w-40)/labels.length;
  let body='';
  labels.forEach((l,i)=>{
    const x=20+step*(i+.5);
    for(const [v,k,color,scale] of [[a[i],-1,blue,1],[b[i],1,teal,maxB]]) {
      const h=119*v/scale;
      const center=x+21*k;
      body+=bar(center-15,146-h,30,h,color)+text(center,138-h,fmt(v,2));
    }
    body+=text(x,165,l)+text(x,182,notes[i]||'');
  });
  return svg(title,w,190,body+line(16,146,w-16,146,slate));
}
function curve(labels,series,rules,mask=[],mtd=-1) {
  const w=Math.max(mask.length?820:460,labels.length*100),h=mask.length?270:190;
  const step=(w-48)/labels.length,X=i=>36+(i+.5)*step,Y=v=>h-32-(h-50)*v;
  let body='';
  labels.forEach((l,i)=>{
    if(mask[i]) body+=bar(X(i)-step/2,8,step,h-36,'#fce9e3');
    body+=text(X(i),h-10,l);
  });
  for(const v of [0,.25,.5,.75,1]) body+=line(36,Y(v),w-12,Y(v),'#e4ebf1')+text(30,Y(v)+4,v*100+'%','end');
  for(const [v,color] of rules) body+=line(36,Y(v),w-12,Y(v),color,'6 4');
  for(const [values,color] of series) {
    let last;
    values.forEach((v,i)=>{
      if(v==null) return;
      if(last!=null) body+=line(X(last),Y(values[last]),X(i),Y(v),color);
      body+=`<circle cx="${X(i)}" cy="${Y(v)}" r="5" fill="${color}" stroke="white"><title>${esc(labels[i])} · ${fmt(v)}</title></circle>`;
      last=i;
    });
  }
  if(mtd>=0) body+=`<text x="${X(mtd)}" y="${Y(series.at(-1)[0][mtd])+8}" text-anchor="middle" style="font-size:26px;fill:${gold};stroke:white;stroke-width:1">★</text>`;
  return svg('DLT probabilities by dose',w,h,body);
}
function review({design,x,m,mask,c}) {
  const start=!m.some(Boolean)&&!mask[0];
  const pending=!start&&!mask[0]&&(mask[c]||!m[c]);
  const d=start||pending||mask[0]
    ?{...design.weights(x,m),next_dose:start?0:-1,eliminated:mask.slice()}
    :design.decision(c,x,m,mask);
  if(pending) design.screen(x,m,d.eliminated,d);
  return {start,pending,d};
}
// Exclusions always form a suffix. Its first index is enough to restore it.
const cutoff=mask=>mask.indexOf(true)<0?mask.length:mask.indexOf(true);
function setConduct(index,x,m,current,cut) {
  Array.from($('counts').rows).forEach((row,i)=>{
    const cells=row.cells;
    if(i===index) {
      cells[3].firstChild.value=x;
      cells[4].firstChild.value=m;
    }
    cells[5].firstChild.checked=i>=cut;
    cells[6].firstChild.checked=i===current;
  });
  refresh();
}
function syncEntry(s,{d}) {
  const select=$('logDose');
  select.replaceChildren(...s.labels.map((label,i)=>{
    const opt=new Option(label,i);
    opt.disabled=d.eliminated[i];
    return opt;
  }));
  select.selectedIndex=d.next_dose;
  $('recordCohort').disabled=d.eliminated[0];
  $('history').hidden=!cohortLog.length;
  $('entries').innerHTML=cohortLog.length?table(['Step','Dose','DLTs / N','Cumulative at dose'],
    cohortLog.map(r=>[r.step,r.doseLabel,r.dlts+' / '+r.n,r.cumX+' / '+r.cumM])):'';
  $('undoCohort').disabled=!canUndo(s);
}
function canUndo(s) {
  const r=cohortLog.at(-1),i=s.c;
  return !!r?.before&&r.doseLabel===s.labels[i]&&s.x[i]===r.cumX&&s.m[i]===r.cumM&&cutoff(s.mask)===r.before.afterCut;
}
$('recordCohort').onclick=()=>{
  try {
    const s=read(),{d}=review(s),i=$('logDose').selectedIndex;
    const n=number($('logN')),dlts=number($('logDlt'));
    if(!Number.isInteger(n)||n<1||n>20) throw Error('Enter a cohort size from 1 to 20.');
    if(!Number.isInteger(dlts)||dlts<0||dlts>n) throw Error('DLTs observed must be a whole number and cannot exceed cohort N or be negative.');
    if(i<0||d.eliminated[i]) throw Error('Select an eligible dose before recording.');
    const cumX=s.x[i]+dlts,cumM=s.m[i]+n;
    if(!Number.isSafeInteger(cumM)) throw Error('Check the cumulative sample size.');
    const before={current:s.c,cut:cutoff(s.mask),afterCut:cutoff(d.eliminated)};
    cohortLog.push({step:cohortLog.length+1,doseLabel:s.labels[i],dlts,n,cumX,cumM,before});
    $('logDlt').value=0;
    setConduct(i,cumX,cumM,i,before.afterCut);
  } catch(e) {reportError(e);}
};
$('undoCohort').onclick=()=>{
  const s=read();
  if(!canUndo(s)) return;
  const r=cohortLog.pop();
  setConduct(s.c,r.cumX-r.dlts,r.cumM-r.n,r.before.current,r.before.cut);
};
$('clearLog').onclick=()=>{
  if(!window.confirm('Clear cohort history and undo data? Counts and exclusions will stay unchanged.')) return;
  cohortLog=[];
  refresh();
};
function invalidateUndo() {
  for(const r of cohortLog) delete r.before;
}
function render(s,decision=review(s)) {
  const {design,labels,hx,hm,x,m,c,mask,post,opts:o}=s;
  const {phi,tauElim}=o;
  const {start,pending,d}=decision;
  const total=m.reduce((a,b)=>a+b,0);
  $('scenario').textContent=trialName()+' · N = '+total;
  const next=d.next_dose,out=d.eliminated,removed=out[c];
  const action=start?'Start at lowest dose':out[0]?'Stop trial':pending?(removed?'Select an eligible dose':'Awaiting current data'):removed?'Eliminate & de-escalate':next<c?'De-escalate':next===c?'Stay':'Escalate';
  const coherence=removed?'Safety override':!o.coherenceGuard?'Off':!m[c]?'Awaiting data':x[c]/m[c]===phi?'Stay only':x[c]/m[c]>phi?'No escalation':'No de-escalation';
  const baseline=new E.CFO(phi,{tauElim});
  const refMask=(s.manualMask??mask).slice();
  const unsafe=m.findIndex((n,i)=>n>=3 && baseline.unsafe(i,x,m));
  if(unsafe>=0) refMask.fill(true,unsafe);
  const dest=m[c]||refMask[c]?baseline.transition(c,x,m,refMask):null;
  const reference=refMask[0]?'Stop trial':!total?'Start → '+labels[0]:
    !m[c]&&!refMask[c]?'Awaiting current data':
    (refMask[c]?'Eliminate':dest<c?'De-escalate':dest===c?'Stay':'Escalate')+' → '+labels[dest];
  const cards=[['iCFO action',action],['iCFO next dose',labels[next]??'None'],['CFO (no history)',reference],['Global concordance ω̃G',fmt(d.omega_g)],['Current weight ω̃C',fmt(d.omega[c])],['Clinical coherence',coherence]];
  const means=post.map(v=>v.mean),borrow=post.map(v=>v.borrowed);
  const head=['Dose','BF rₖ','Local ω̃L','Weight ω̃ₖ','Borrowed ESS','Mean DLT','Current tail','iCFO tail','Status'];
  const rows=labels.map((l,i)=>[l,...[d.bf[i],d.local[i],d.omega[i],borrow[i],means[i],post[i].current,post[i].tail].map(v=>fmt(v)),out[i]?'Eliminated':m[i]?'Treated':'Untreated']);
  const counts=labels.map((l,i)=>[l,hx[i]+' / '+hm[i],x[i]+' / '+m[i],mask[i]?'Yes':'No',i===c?'Yes':'']);
  const countHead=['Dose','Historical DLTs / N','Current DLTs / N','Prior exclusion','Current'];
  const designNote='Target '+phi+' · Cutoff '+tauElim+' · ESS cap '+o.mMax+
    ' · Global prior '+design.piG+' · Local prior '+o.piL+' · Safety guard '+(o.safetyGuard?'on':'off')+
    ' · Coherence guard '+(o.coherenceGuard?'on':'off');
  $('memo').innerHTML='<p>'+esc(designNote)+'</p>'+table(countHead,counts);
  summary=[$('scenario').textContent,'iCFO | Current dose '+labels[c],designNote,
    countHead.join('\t'),...counts.map(r=>r.join('\t')),
    ...cards.map(a=>a.join('  ')),head.join('\t'),...rows.map(r=>r.join('\t'))].join('\n');
  const cap=Math.max(1,...design.cap);
  $('diagnostics').innerHTML=`<div class="cards">${cards.map(([a,b],i)=>`<div class="kpi ${!i&&removed?'alert':''}"><small>${a}</small><b>${esc(b)}</b></div>`).join('')}</div>
    <div class="charts"><article><h2>Historical borrowing</h2>
    ${legend([['Weight (0 to 1)',blue],['Borrowed ESS (0 to '+cap+')',teal]])}
    ${bars('Borrowing by dose',labels,d.omega,borrow,cap,hm.map(n=>n?'':'m₀ = 0 · unstudied'))}</article>
    <article><h2>Posterior toxicity</h2>
    ${legend([['Mean DLT',blue],['Pr(p > φ)',teal],['Target '+phi,gold],['Cutoff '+tauElim,red]])}
    ${curve(labels,[[means,blue],[post.map(v=>v.tail),teal]],[[phi,gold],[tauElim,red]])}</article></div>
    <article><div class="row"><h2>DSMB diagnostics</h2><div><button id="copy">Copy DSMB summary</button> <button id="printDsmb">Print / Save PDF</button></div></div>${table(head,rows)}
    <small>${start?'Before enrollment, weights equal the global prior times the dose-specific local prior. Doses without capped history receive zero weight. ':''}Both tails measure Pr(p > φ). At each review and final selection, iCFO checks every treated dose with m_k ≥ 3 and permanently excludes the lowest newly unsafe dose and all higher doses. CFO applies its own safety screen to current counts and respects manual exclusions. Automatic iCFO exclusions apply only to iCFO.</small></article>`;
  $('printDsmb').onclick=()=>window.print();
  $('copy').onclick=()=>copy(summary,$('copy'));
  if(!total) {
    $('selection').innerHTML='<div class="banner">No treated doses yet</div>';
  } else {
  const fit=design.selection(x,m,out);
  const obs=x.map((y,i)=>m[i]?y/m[i]:null);
  $('selection').innerHTML=`<div class="banner row"><span>iCFO Recommended MTD · ${esc(labels[fit.mtd]??'No dose selected')}</span>
    <span class="badge">CFO (no history) MTD: ${esc(labels[baseline.finish(x,m,refMask).mtd]??'No dose selected')}</span></div>
    <article><h2>Dose–toxicity curve</h2>${legend([['Observed',slate],['iCFO mean',blue],['Inverse-variance PAVA',teal],['Target '+phi,gold],['Eliminated','#f9d7ce']])}
    ${curve(labels,[[obs,slate],[means,blue],[fit.fitted,teal]],[[phi,gold]],out,fit.mtd)}</article>
    <article><h2>Inverse-variance weighted PAVA</h2>
    <p>PAVA fits the posterior means of treated, eligible doses with weights w_k = 1 / Var_*(p_k). As borrowing falls to zero, the means and weights converge continuously to CFO’s and match them exactly at zero under the Beta(φ, 1 − φ) prior.</p>
    ${table(['Dose','DLTs / N','Observed','iCFO mean','Borrowed ESS','Posterior variance','Inverse variance (wₖ)','PAVA','Status'],labels.map((l,i)=>[l,x[i]+' / '+m[i],fmt(obs[i]),fmt(means[i]),fmt(borrow[i]),fmt(post[i].variance,5),fmt(fit.fitted[i]==null?null:fit.weights[i]),fmt(fit.fitted[i]),out[i]?'Eliminated':i===fit.mtd?'MTD':m[i]?'Eligible':'Untreated']))}</article>`;
  }
  protocol=trialName()+'\n\n'+(o.mMax===0&&!o.coherenceGuard?'The historical cap is zero and the coherence guard is off. Decisions follow standard CFO.\n\n':'')+`The trial will use the informative calibration-free odds design (iCFO) with a target dose-limiting toxicity (DLT) probability of ${phi}. The ordered doses are ${labels.join(', ')}. Historical DLT counts and sample sizes in the same order are ${hx.map((v,i)=>v+'/'+hm[i]).join(', ')}. A denominator of zero indicates no historical data.

At each dose, the reference prior is Beta(${phi}, ${Number((1-phi).toPrecision(12))}). The historical component adds the historical DLT and non-DLT counts in proportion to their frequencies, with a maximum contribution of ${o.mMax} patients per dose. ${o.borrowingMode==='local_only'?'Local-only borrowing fixes the global probability at 1 and ignores the configured global prior of '+o.piG+'.':'The prior probability of global concordance is '+o.piG+'.'} Conditional on global concordance, the prior probability of local concordance is ${o.piL} at each historically studied dose. Cumulative data update the mixture weights through beta-binomial marginal likelihoods.

Before each cohort assignment and final MTD selection, the study team will review every eligible dose with at least three evaluable patients (m_k ≥ 3). A dose is unsafe if ${o.safetyGuard?'either the current-only or the iCFO posterior probability':'the iCFO posterior probability'} that toxicity exceeds ${phi} reaches ${tauElim}. The team will permanently exclude the lowest newly unsafe dose and all higher doses. If no dose remains, the trial stops without an MTD. If the current dose is excluded and enrollment continues, the next cohort receives the highest remaining dose.

For an eligible dose, the design compares ordered posterior odds for adjacent dose pairs with the CFO thresholds for their sample sizes. A vote requires odds strictly above the threshold. ${o.coherenceGuard?'The observed cumulative DLT rate precludes escalation at or above target and de-escalation at or below target.':'No coherence restriction applies.'} A single permitted vote moves the next cohort one level in that direction. With two votes or none, the dose remains unchanged.

At trial completion, the pool-adjacent-violators algorithm (PAVA) fits nondecreasing posterior means across treated, eligible doses. Each weight w_k = 1 / Var_*(p_k) uses the full posterior variance, including variation between the two component means. As borrowing approaches zero, the fit converges continuously to CFO’s inverse-variance PAVA with a Beta(φ, 1 − φ) prior. At zero borrowing the fits are identical for the same eligible doses. The dose with fitted toxicity closest to ${phi} is selected as the maximum tolerated dose (MTD), adding 10⁻¹⁰ times the one-based dose number to each estimate to resolve ties.`;
  $('protocol').textContent=protocol;
  renderGuide(o);
}

function download(name,content,type) {
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([content],{type}));
  link.download=name; link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
async function copy(value,button) {
  try {await navigator.clipboard.writeText(value);}
  catch {
    const area=document.createElement('textarea');
    area.value=value; document.body.append(area); area.select();
    const ok=document.execCommand('copy'); area.remove();
    if(!ok) {window.prompt('Copy this text',value);return;}
  }
  const old=button.innerText; button.innerText='Copied';
  setTimeout(()=>button.innerText=old,1400);
}

let guide='';
function renderGuide({phi,tauElim,safetyGuard,coherenceGuard}) {
  const stages=[
    ['1. Screen all m_k ≥ 3',safetyGuard?'Either tail ≥ τ_elim':'iCFO tail ≥ τ_elim','Exclude the lowest unsafe','dose and all higher doses'],
    ['2. Two-level borrowing','Bayes factors r_k',$('mode').value==='local_only'?'Local only · ω̃_G = 1':'Global concordance ω̃_G','ω̃_k = ω̃_G × ω̃_{L,k}'],
    ['3. Odds voting + coherence','O_L vs γ_L and O_R vs γ_R',coherenceGuard?'Apply observed-rate guard':'Observed-rate guard off','Move one dose or stay'],
    ['4. Final MTD (PAVA)','Weighted isotonic fit','w_k = 1 / Var_{*}(p_k)','Select closest to φ']
  ];
  const mathLabel=s=>s.replace(/_\{([^}]+)\}|_(elim|[a-zA-Z])/g,(_,group,symbol)=>
    '<tspan baseline-shift="sub" style="font-size:10px">'+(group||symbol)+'</tspan>')
    .replace('^cap','<tspan baseline-shift="super" style="font-size:10px">cap</tspan>');
  $('workflow').innerHTML=stages.map(([title,...lines],i)=>{
    const x=2+232*i;
    return '<rect x="'+x+'" y="9" width="218" height="135" rx="9" fill="'+(i%2?'#edf5fc':'#e8f7f4')+'"/>'+
      text(x+109,39,title).replace('<text ','<text class="stage" font-weight="bold" ')+
      lines.map((v,j)=>mathLabel(text(x+109,68+24*j,v))).join('')+
      (i===3?'':'<path fill="'+navy+'" d="M'+(x+218)+' 75h7v-4l7 6-7 6v-4h-7Z"/>');
  }).join('');
  const bounds=E.safetyEliminationTable(phi,tauElim);
  const a=['Patients treated m_k',...bounds.map(r=>r.m)];
  const b=['Eliminate if DLTs x_k ≥',...bounds.map(r=>r.xElim??'—')];
  $('boundaries').innerHTML=table(a,[b]);
  const note='φ = '+phi+' · τ_elim = '+tauElim+'. '+(safetyGuard?
    'At each dose with m_k ≥ 3, either the DLT boundary or the iCFO tail cutoff triggers exclusion of that dose and all higher doses.':
    'The current-data guard is off. Only the borrowing-adjusted posterior tail triggers elimination in iCFO.')+
    (b.includes('—')?' A dash means no DLT count reaches the cutoff.':'');
  $('safetyNote').textContent=note;
  $('copySafety').onclick=()=>copy([note,a.join('\t'),b.join('\t')].join('\n'),$('copySafety'));
  guide='\n\n## iCFO decision workflow\n\n'+$('workflow').outerHTML+
    '\n\n'+stages.map(([title,...lines])=>title+' — '+lines.join(' · ')).join('\n')+
    '\n\n## Current-data safety elimination boundaries\n\n'+note+'\n\n'+
    [a,a.map(()=>'---'),b].map(row=>'| '+row.join(' | ')+' |').join('\n')+'\n';
}

function probabilityCell(row,value) {
  const cell=row.insertCell(row.cells.length-2);
  cell.innerHTML='<input type="number" min="0" max="1" step="any" required>';
  cell.firstChild.value=value;
}
function addScenario(name,p,target='auto') {
  const row=$('truth').insertRow();
  row.innerHTML='<td><input aria-label="Scenario name" maxlength="60"></td>'+
    '<td><select aria-label="True MTD"></select></td><td><button aria-label="Remove scenario">×</button></td>';
  row.querySelector('input').value=name;
  row.dataset.target=target;
  p.forEach(v=>probabilityCell(row,v));
  row.querySelector('button').onclick=()=>{
    const selected=$('trialScenario').selectedIndex;
    const index=row.sectionRowIndex;
    row.remove();
    if(index<selected) $('trialScenario').selectedIndex=selected-1;
    updateScenarios();
  };
}
function syncColumns(labels) {
  $('truthHead').innerHTML='<tr>'+['Scenario name',...labels,'True MTD',''].map(l=>'<th>'+esc(l)+'</th>').join('')+'</tr>';
  for(const row of $('truth').rows) {
    while(row.cells.length>labels.length+3) row.deleteCell(row.cells.length-3);
    while(row.cells.length<labels.length+3) probabilityCell(row,row.cells[row.cells.length-3].firstChild.value);
    labels.forEach((l,i)=>row.cells[i+1].firstChild.setAttribute('aria-label','DLT probability at '+l));
    const select=row.querySelector('select'),previous=select.value||row.dataset.target;
    select.innerHTML='<option value="auto">Closest to φ</option><option value="-1">No MTD</option>'+
      labels.map((l,i)=>'<option value="'+i+'">'+esc(l)+'</option>').join('');
    select.value=Number(previous)>=labels.length?'auto':previous;
  }
}
function scenarioName(row) {
  return row.cells[0].firstChild.value.trim()||'Scenario '+(row.sectionRowIndex+1);
}
function scenario(row,phi) {
  const p=Array.from(row.querySelectorAll('input[type=number]'),number);
  const value=row.querySelector('select').value;
  const dist=p.map(v=>Math.abs(v-phi));
  const target=value==='auto'?dist.findIndex(t=>t<=Math.min(...dist)+Number.EPSILON):Number(value);
  return {name:scenarioName(row),p,target};
}
function resetRun() {
  version++;
  $('run').disabled=false;
  $('status').textContent=''; $('results').replaceChildren();
  document.querySelector('progress').value=0;
}
function updateScenarios() {
  resetRun();
  const rows=Array.from($('truth').rows),select=$('trialScenario'),index=select.selectedIndex;
  select.replaceChildren(...rows.map((row,i)=>new Option(scenarioName(row),i)));
  select.selectedIndex=Math.max(0,Math.min(index,rows.length-1));
  $('addScenario').disabled=rows.length>=8;
  rows.forEach(row=>row.querySelector('button').disabled=rows.length===1);
  trace();
}
function refresh() {
  resetRun();
  $('piG').disabled=$('mode').value==='local_only';
  $('error').textContent='';
  $('remove').disabled=$('counts').rows.length<=2;
  $('add').disabled=$('counts').rows.length>=12;
  try {
    const s=read();
    syncColumns(s.labels);
    const decision=review(s);
    syncEntry(s,decision);
    render(s,decision);
    updateScenarios();
  } catch(e) {
    $('error').textContent=e.message;
    $('recordCohort').disabled=$('undoCohort').disabled=true;
    for(const id of ['scenario','memo','diagnostics','selection','protocol','workflow','boundaries','safetyNote','trajectory']) $(id).replaceChildren();
  }
  for(const id of ['copyProtocol','copySafety','download','run','trace','addScenario']) {
    $(id).disabled=!!$('error').textContent||(id==='addScenario'&&$('truth').rows.length>=8);
  }
}
function change() {
  invalidateUndo();
  refresh();
}
$('load').onclick=load;
$('compute').onclick=()=>{refresh();if(!$('error').textContent) $('diagnostics').scrollIntoView({block:'nearest'});};
$('add').onclick=()=>{
  const rows=$('counts').rows,i=rows.length;
  if(i>=12) return;
  append('Dose '+(i+1),0,0,0,0,false);
  rows[i].cells[5].firstChild.checked=rows[i-1].cells[5].firstChild.checked;
  change();
};
$('remove').onclick=()=>{
  if($('counts').rows.length<=2) return;
  $('counts').deleteRow(-1);
  if(manualCut>=$('counts').rows.length) manualCut=Infinity;
  if(!document.querySelector('input[name=current]:checked')) $('counts').lastElementChild.cells[6].firstChild.checked=true;
  change();
};
$('counts').oninput=e=>{
  if(e.target.type==='checkbox') {
    const i=e.target.closest('tr').sectionRowIndex;
    if(e.target.checked) manualCut=Math.min(manualCut,i);
    else if(i>=manualCut) manualCut=i+1<$('counts').rows.length?i+1:Infinity;
    Array.from($('counts').rows).forEach((r,j)=>{
      if(e.target.checked?j>=i:j<=i) r.cells[5].firstChild.checked=e.target.checked;
    });
  }
  change();
};
document.querySelector('aside').oninput=e=>{if(!['preset','trialFile'].includes(e.target.id)) refresh();};
$('simulation').oninput=e=>{
  resetRun();
  if(['size','cohorts'].includes(e.target.id)) trace();
};
$('truth').oninput=updateScenarios;
$('addScenario').onclick=()=>{
  const n=$('truth').rows.length;
  addScenario('Scenario '+(n+1),Array.from($('truth').rows[n-1].querySelectorAll('input[type=number]'),el=>el.value));
  refresh();
};
$('trace').onclick=$('trialScenario').onchange=trace;
$('trialSeed').oninput=()=> $('trajectory').replaceChildren();
$('copyProtocol').onclick=()=>copy(protocol,$('copyProtocol'));
$('download').onclick=()=>download('icfo-protocol.md','# Statistical methods\n\n'+protocol+guide,'text/markdown');
function openTab(i) {
  document.querySelectorAll('section').forEach((s,j)=>s.hidden=j!==i);
  document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  $('title').textContent=['Cohort decision & DSMB diagnostics','Operating characteristics','Final MTD selection','Protocol template & user guide'][i];
}
document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>openTab(i));


function dimensions() {
  const cohortSize=number($('size')),ncohort=number($('cohorts'));
  if(cohortSize*ncohort>60) throw Error('For interactive simulation, use at most 60 patients per trial.');
  return {cohortSize,ncohort};
}
const bank=(p,{cohortSize,ncohort},random)=>p.map(()=>Array.from({length:ncohort*cohortSize},random));
function pathChart(labels,trials,weights=false) {
  const title=weights?'Dynamic borrowing weights':'Cohort-by-cohort dose trajectory';
  const ticks=weights?['0.00','0.25','0.50','0.75','1.00']:labels;
  const n=Math.max(...trials.map(t=>t.steps.length));
  const left=18+Math.max(...ticks.map(l=>l.length))*7;
  const w=Math.max(390,left+30+24*(n-1)),h=Math.max(236,48+ticks.length*26);
  const X=i=>n===1?(left+w-20)/2:left+i*(w-left-20)/(n-1);
  const Y=v=>ticks.length===1?h/2:h-42-(h-62)*v/(ticks.length-1);
  let body=ticks.map((l,i)=>line(left-6,Y(i),w-10,Y(i),'#dae6ee')+text(left-12,Y(i)+4,l,'end')).join('');
  for(let i=0;i<n;i++) body+=text(X(i),h-22,i+1);
  body+=text((left+w-20)/2,h-4,'Cohort');
  const series=weights?[[trials[0],'omega_g',navy],[trials[0],'omega_c',teal]]:
    [[trials[0],'dose',teal],[trials[1],'dose',blue]];
  let marks='';
  series.forEach(([trial,key,color],j)=>{
    let prev;
    trial.steps.forEach((step,i)=>{
      const x=X(i),y=Y(step[key]*(weights?4:1));
      if(i) body+=line(X(i-1),prev,x,y,color,!weights&&j?'6 4':'');
      prev=y;
      const tip=weights?fmt(step[key]):labels[step.dose]+' · '+step.dlts+' DLTs · '+step.action;
      marks+='<g><title>Cohort '+(i+1)+' · '+esc(tip)+'</title>';
      if(!weights&&step.dlts) marks+='<circle cx="'+x+'" cy="'+y+'" r="'+(j?8:10)+'" fill="none" stroke="'+red+'" stroke-width="1.7"/>';
      marks+=(!weights&&j?'<rect x="'+(x-3)+'" y="'+(y-3)+'" width="6" height="6" fill="'+color+'"/>':
        '<circle cx="'+x+'" cy="'+y+'" r="'+(j?3:5.5)+'" fill="'+color+'"/>')+'</g>';
    });
  });
  const items=weights?[['Global ω̃G',navy],['Active dose ω̃c',teal]]:[['● iCFO',teal],['■ CFO · dashed',blue],['≥1 DLT · ring',red]];
  return '<div class="panel"><h4>'+title+'</h4>'+legend(items)+svg(title,w,h,body+marks).replace('<svg ','<svg style="min-width:'+w+'px" ')+
    (weights?'':'<small>Final MTD · '+trials.map((t,i)=>(i?'CFO ':'iCFO ')+esc(labels[t.mtd]??'None')).join(' / ')+'</small>')+'</div>';
}
function trace() {
  try {
    const {labels,design,opts}=read(),dims=dimensions();
    const {p}=scenario($('truth').rows[$('trialScenario').selectedIndex],opts.phi);
    const U=bank(p,dims,E.mulberry32(number($('trialSeed'))));
    const trials=[design,new E.CFO(opts.phi,{tauElim:opts.tauElim})].map(d=>E.traceTrial(d,p,{...dims,U}));
    const outcome=t=>t.early_stop?'None (early stop)':esc(labels[t.mtd]??'None');
    $('trajectory').innerHTML='<div class="badge">iCFO MTD: '+outcome(trials[0])+' | CFO MTD: '+outcome(trials[1])+
      ' | Final ω̃G: '+fmt(trials[0].steps.at(-1).omega_g)+'</div><div class="charts">'+
      pathChart(labels,trials)+pathChart(labels,trials,true)+'</div>';
  } catch(e) { $('trajectory').textContent=e.message; }
}
const headers=['Scenario','True MTD','Design','PCS %','OverSel %','MTD alloc. %','Overdose alloc. %','Risk≥50 %','Early stop %','Avg N','Mean ω̃','Mean ω̃G'];
function metrics(r,k) {
  const n=r.m.reduce((a,b)=>a+b),over=r.m.slice(k+1).reduce((a,b)=>a+b,0);
  return [100*(k===r.mtd),100*(r.mtd>k),100*(r.m[k]||0)/n,100*over/n,100*(2*over>=n),
    100*r.early_stop,n,r.mean_omega_treated,r.final_omega_g];
}

function summaryChart(rows,config,index,title) {
  const colors=[teal,blue,gold],names=config.names;
  const stride=30+config.names.length*21;
  let body='';
  config.scenarios.forEach(({name},i)=>{
    const y=i*stride;
    const caption=name.length>39?name.slice(0,38)+'…':name;
    body+='<g><title>'+esc(name)+'</title>'+text(5,y+16,(i+1)+'. '+caption,'start')+'</g>';
    names.forEach((_,j)=>{
      const v=rows[i*config.names.length+j][index],top=y+24+21*j;
      body+=bar(6,top,350,14,'#edf3f7')+bar(6,top,3.5*v,14,colors[j])+text(405,top+12,fmt(v,1)+'%','end');
    });
  });
  return '<div class="panel"><h4>'+title+'</h4>'+legend(names.map((n,j)=>[n,colors[j]]))+
    svg(title,414,stride*config.scenarios.length,body)+'</div>';
}
function results(rows,config) {
  const display=rows.map(r=>[...r.slice(0,3),...r.slice(3).map((v,i)=>fmt(v,i>=7?3:1))]);
  $('results').innerHTML='<article><div class="row"><h2>Scenario results</h2><div><button id="csv">Download CSV</button> <button id="json">Download JSON</button></div></div>'+
    table(headers,display)+
    '<small>PCS counts correct selections. OverSel counts selections above the true MTD. Risk≥50 counts trials with at least half of patients above the MTD. With no MTD, all doses count as overdoses. Mean ω̃ averages treated doses with capped history within each trial, then trials with such doses. Mean ω̃G uses final weights.</small></article>'+
    '<article><h2>Selection and exposure</h2><div class="charts">'+summaryChart(rows,config,3,'PCS (%) ↑')+
    summaryChart(rows,config,6,'Overdose allocation (%) ↓')+'</div></article>';
  $('results').querySelectorAll('tbody tr').forEach((tr,i)=>tr.classList.toggle('group',i%config.names.length===0));
  const csvField=v=>{
    const str=String(v??'');
    return '"'+(/^\s*[=+@-]/.test(str)?"'":'')+str.replaceAll('"','""')+'"';
  };
  $('csv').onclick=()=>download('icfo-oc-'+slug()+'.csv','\ufeff'+[headers,...rows].map(r=>r.map(csvField).join(',')).join('\r\n'),'text/csv');
  $('json').onclick=()=>download('icfo-oc-'+slug()+'.json',JSON.stringify({config,headers,rows},null,2),'application/json');
}
async function run() {
  resetRun();
  const id=version;
  try {
    const {labels,hx,hm,design,opts}=read(),dims=dimensions();
    const scenarios=Array.from($('truth').rows,row=>scenario(row,opts.phi));
    const seed=number($('seed')),reps=+$('reps').value;
    const designs=[design,new E.CFO(opts.phi,{tauElim:opts.tauElim})],names=['iCFO','CFO'];
    if($('local').checked) {
      designs.push(new E.ICFO(hx,hm,opts.phi,{...opts,borrowingMode:'local_only'}));
      names.push('iCFO (Local-Only)');
    }
    $('run').disabled=true;
    const rows=[],total=scenarios.length*reps;
    let done=0;
    for(const {name,p,target} of scenarios) {
      const random=E.mulberry32(seed);
      const sums=designs.map(()=>Array(9).fill(0)),counts=designs.map(()=>Array(9).fill(0));
      let trial=0;
      while(trial<reps) {
        $('status').textContent=done+' / '+total+' matched trials';
        await new Promise(resolve=>setTimeout(resolve,0));
        if(id!==version) return;
        const end=performance.now()+18;
        do {
          const U=bank(p,dims,random);
          designs.forEach((d,i)=>{
            metrics(d.simulateTrial(p,{...dims,U}),target).forEach((v,j)=>{
              if(v!=null) {sums[i][j]+=v; counts[i][j]++;}
            });
          });
          trial++; done++;
        } while(trial<reps && performance.now()<end);
        document.querySelector('progress').value=done/total;
      }
      sums.forEach((r,i)=>rows.push([name,labels[target]??'No MTD',names[i],...r.map((v,j)=>counts[i][j]?v/counts[i][j]:null)]));
    }
    $('status').textContent=done+' matched trials';
    results(rows,{trialName:trialName(),labels,hx,hm,scenarios,names,opts,...dims,seed,reps,indexing:'zero-based, -1 for no MTD'});
  } catch(e) { $('status').textContent=e.message; }
  finally {if(id===version) $('run').disabled=false;}
}
$('run').onclick=run;
openTab(0); load();
