"""Cross-runtime checks against the reference Python backend."""
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.special import betaln, betainc, betaincc

from icfo import _c_backend as native
from icfo.boin import BOIN, iboin_robust_pess
from icfo.cfo import CFO, optim_log_gamma
from icfo.icfo import ICFO
from icfo.integrals import _log_masses, log_odds_ratio_joint4
from icfo.pava import select_mtd_icfo
from icfo._trial import simulate, simulate_batch

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="Node.js unavailable")


def js(expression, data):
    program = """
        const E = require('./web/icfo_engine.js');
        const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(data.map(""" + expression + ")));"
    return json.loads(subprocess.run(
        [NODE, "-e", program], input=json.dumps(data), capture_output=True,
        cwd=ROOT, check=True, text=True, timeout=90).stdout)


class PageParser(HTMLParser):
    """The dashboard uses explicit end tags for all non-void elements."""
    def __init__(self):
        super().__init__()
        self.stack = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        if tag not in {"meta", "input", "link", "br"}:
            self.stack.append(tag)
        identifier = dict(attrs).get("id")
        if identifier:
            assert identifier not in self.ids
            self.ids.add(identifier)

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag


def test_web_files():
    web = ROOT / "web"
    for name in ["index.html", "styles.css", "icfo_engine.js", "icfo_engine.mjs", "app.js"]:
        assert (web / name).stat().st_size
        if NODE and name.endswith((".js", ".mjs")):
            subprocess.run([NODE, "--check", str(web / name)], check=True)
    html = (web / "index.html").read_text(encoding="utf8")
    for source in (html, (web / "app.js").read_text(encoding="utf8")):
        assert "boin" not in source.lower()
    parser = PageParser()
    parser.feed(html)
    parser.close()
    assert not parser.stack
    assert {"trialName", "saveTrial", "loadTrial", "trialFile", "logDose", "logN",
            "logDlt", "recordCohort", "undoCohort", "clearLog"} <= parser.ids
    assert html.split('id="preset"', 1)[1].split("</select>", 1)[0].count("<option>") == 5
    assert html.count("<section") == html.count("</section>") == 4
    assert all(name in html for name in ["styles.css", "icfo_engine.js", "app.js"])
    css = (web / "styles.css").read_text(encoding="utf8")
    stack = []
    pairs = {"}": "{", ")": "(", "]": "["}
    for char in css:
        if char in pairs:
            assert stack.pop() == pairs[char]
        elif char in pairs.values():
            stack.append(char)
    assert not stack and ":root{" in css
    assert "@media print" in css and "print-color-adjust:exact" in css
    assert "section[hidden]" in css and "margin-left:0" in css
    for block in css.split("}"):
        for declaration in block.split("{")[-1].split(";"):
            if declaration.strip():
                key, value = declaration.split(":", 1)
                assert key.strip() and value.strip()
    workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf8")
    for action in ["configure-pages@v5", "upload-pages-artifact@v3", "deploy-pages@v4"]:
        assert "actions/" + action in workflow
    try:
        import yaml
    except ImportError:
        return
    config = yaml.load(workflow, Loader=yaml.BaseLoader)
    assert config["on"]["push"]["branches"] == ["main"]
    assert config["jobs"]["deploy"]["steps"][2]["with"]["path"] == "web"



# A small DOM for the controls used by app.js. Run the actual load, read, render,
# trace, simulation and button handlers without a browser or npm dependencies.
DASHBOARD = r"""
const assert=require('node:assert/strict');
const E=require('./web/icfo_engine.js');
const elements={};
class Control {
    constructor(value='') {
        this.value=value;
        this.rows=[];
        this.checked=false;
        this.selectedIndex=0;
        this.dataset={};
        this.textContent='';
    }
    get validity(){return {valid:true};}
    get valueAsNumber(){return Number(this.value);}
    setAttribute(){}
    scrollIntoView(){}
    replaceChildren(...children){this.rows=children;this.selectedIndex=children.length?0:-1;}
    querySelectorAll(){return [];}
    insertRow(){
        const row={
            dataset:{},sectionRowIndex:this.rows.length,
            set innerHTML(html){
                this.cells=Array.from(html.matchAll(/<td><(\w+)([^>]*)>/g),([,tag,attrs])=>{
                    const c=new Control(attrs.match(/value="([^"]*)"/)?.[1]??'');
                    c.checked=attrs.includes('checked');
                    c.tag=tag;
                    return {firstChild:c};
                });
            },
            insertCell(i){
                const cell={firstChild:new Control()};
                this.cells.splice(i,0,cell);
                return cell;
            },
            deleteCell(i){this.cells.splice(i,1);},
            querySelector(tag){return this.cells.find(c=>c.firstChild.tag===tag).firstChild;},
            querySelectorAll(sel){
                return (sel==='input'?this.cells:this.cells.slice(1,-2)).map(c=>c.firstChild);
            }
        };
        this.rows.push(row);
        return row;
    }
    deleteRow(i){this.rows.splice(i,1);}
}
const el=id=>elements[id]??=new Control();
const document={getElementById:el,querySelector:el,querySelectorAll:()=>[]};
var window={ICFOEngine:E,confirm:()=>true};
const ctx={window,document,Option:class {constructor(text,value){Object.assign(this,{text,value});}},
    setTimeout,performance};
require('vm').runInNewContext(require('fs').readFileSync('web/app.js','utf8'),ctx);
const {serializeTrial:save,deserializeTrial:restore}=window.ICFODashboard;
const state=()=>JSON.parse(save());
function preset(i){el('preset').selectedIndex=i;el('load').onclick();}
function record(dlts,n=3){
    el('logN').value=n;
    el('logDlt').value=dlts;
    el('recordCohort').onclick();
}
function clean(){
    assert.equal(el('error').textContent,'');
    for(const id of ['diagnostics','selection','trajectory','workflow','boundaries','protocol']){
        const html=el(id).innerHTML||el(id).textContent;
        assert.ok(html,id);
        assert.doesNotMatch(html,/NaN|undefined|Infinity/);
    }
    assert.match(el('trajectory').innerHTML,/Cohort-by-cohort/);
}
"""


def dashboard(script):
    subprocess.run([NODE, "-"], cwd=ROOT, check=True, timeout=90,
                   input=DASHBOARD + "\n(async()=>{\n" + script +
                   "\n})().catch(e=>{console.error(e);process.exitCode=1;});", encoding="utf8")


@needs_node
def test_dashboard_presets():
    dashboard(r"""
    for(let i=0;i<5;i++){
        preset(i);
        clean();
        const snapshot=save(),s=state();
        assert.equal(s.schema,'icfo-trial-v1');
        assert.equal(s.simulation.scenarios.length,4);
        assert.match(el('scenario').textContent,/N = \d+/);
        assert.ok(el('protocol').textContent.includes(s.trialName));
        if(i<3){
            assert.ok(s.trialName.startsWith(['Eribulin','Edotecarin','S1'][i]));
            assert.match(el('selection').innerHTML,/Recommended MTD/);
        }else{
            assert.equal(s.doses.length,5);
            assert.equal(s.simulation.ncohort,8);
            assert.equal(s.params.mMax,i===4?0:6);
            assert.equal(s.params.coherenceGuard,i!==4);
            s.doses.forEach((d,j)=>assert.deepEqual(d,{
                label:'Dose '+(j+1),hx:0,hm:0,x:0,m:0,current:j===0,eliminated:false}));
            assert.match(el('diagnostics').innerHTML,/Start at lowest dose/);
            assert.match(el('diagnostics').innerHTML,/Start → Dose 1/);
            assert.match(el('selection').innerHTML,/No treated doses yet/);
            assert.equal(el('logDose').selectedIndex,0);
        }
        preset((i+1)%5);
        restore(snapshot);
        assert.equal(save(),snapshot);
        el('reps').value=200;
        await ctx.run();
        assert.equal(el('status').textContent,'800 matched trials');
        assert.match(el('results').innerHTML,/Scenario results/);
        assert.doesNotMatch(el('results').innerHTML,/NaN|undefined|Infinity/);
    }
    """)


@needs_node
def test_dashboard_cohort_resume_and_undo():
    dashboard(r"""
    preset(4);
    el('trialName').value='Protocol ABC-101';
    el('trialScenario').selectedIndex=2;
    el('trialSeed').value=17;
    el('local').checked=true;
    ctx.refresh();
    const blank=save();
    for(const [dlts,n] of [[-1,3],[0,0],[0,21],[1.5,3]]){
        record(dlts,n);
        assert.ok(el('error').textContent);
        assert.equal(save(),blank);
    }
    record(4);
    assert.match(el('error').textContent,/exceed/);
    assert.equal(save(),blank);
    record(0);
    const first=save();
    assert.equal(el('logDose').selectedIndex,1);
    record(3);
    const second=save();
    assert.equal(el('logDose').selectedIndex,0);
    assert.equal(state().doses[1].eliminated,false);
    el('logDose').selectedIndex=1;
    record(0);
    assert.equal(save(),second);
    el('logDose').selectedIndex=0;
    record(1,2);
    clean();
    const third=save();
    let copied,printed=false,download;
    ctx.copy=value=>{copied=value;};
    ctx.download=(name,data)=>{download={name,data};};
    window.print=()=>{printed=true;};
    el('copy').onclick();
    el('printDsmb').onclick();
    el('saveTrial').onclick();
    assert.equal(printed,true);
    assert.match(copied,/Protocol ABC-101 · N = 8/);
    assert.match(el('memo').innerHTML,/1 \/ 5/);
    assert.deepEqual(download,{name:'icfo-trial-protocol-abc-101.json',data:third});
    assert.equal(state().cohortLog[2].cumM,5);
    assert.equal(state().cohortLog[2].cumX,1);
    assert.ok(state().doses.slice(1).every(d=>d.eliminated));
    assert.equal(el('scenario').textContent,'Protocol ABC-101 · N = 8');
    preset(0);
    await el('trialFile').onchange({target:{files:[{text:async()=>third}]}});
    assert.equal(save(),third);
    for(const expected of [second,first,blank]){
        assert.equal(el('undoCohort').disabled,false);
        el('undoCohort').onclick();
        assert.equal(save(),expected);
    }
    record(3);
    assert.equal(el('recordCohort').disabled,true);
    el('clearLog').onclick();
    assert.equal(state().cohortLog.length,0);
    assert.equal(state().doses[0].m,3);
    """)


@needs_node
def test_dashboard_import_validation_and_custom_design():
    dashboard(r"""
    preset(3);
    for(let i=0;i<3;i++) el('remove').onclick();
    assert.equal(el('remove').disabled,true);
    assert.equal(state().doses.length,2);
    for(let i=0;i<10;i++) el('add').onclick();
    assert.equal(el('add').disabled,true);
    const custom=state();
    custom.params.phi=.23;
    custom.params.piL=.6;
    custom.doses[0].hm=8;
    custom.doses[0].label='1.25 mg';
    custom.simulation.scenarios[0].target=11;
    restore(JSON.stringify(custom));
    clean();
    assert.deepEqual(state(),custom);
    assert.match(el('diagnostics').innerHTML,/0\.300/);
    const saved=save();
    for(const change of [s=>s.schema='bad',s=>s.params.phi=1,s=>s.doses[1].x=1,
        s=>s.doses[0].hx=9,s=>s.doses[1].current=true,s=>s.doses[2].eliminated=true,
        s=>s.doses[0].label='Dose 2',s=>s.simulation.scenarios[0].p.pop(),
        s=>s.simulation.scenarios[0].target=12,s=>s.cohortLog.push({}),s=>s.params.safetyGuard=1]){
        const bad=state();
        change(bad);
        assert.throws(()=>restore(JSON.stringify(bad)));
        assert.equal(save(),saved);
    }
    await el('trialFile').onchange({target:{files:[{text:async()=>'{'}]}});
    assert.match(el('error').textContent,/Invalid JSON/);
    assert.equal(save(),saved);
    """)


@needs_node
def test_beta_functions():
    cases = [[.3, .7, 0], [.01, 12, 1], [20, .3, 1e-16], [.2, 35, .999999],
             [2, 6, .3], [1.3, 6.7, .3]]
    cases += np.random.default_rng(161).uniform([.02, .02, 0], [36, 36, 1], (100, 3)).tolist()
    actual = js("([a,b,x])=>[E.betaln(a,b),E.betainc(a,b,x),E.betaincc(a,b,x)]", cases)
    a, b, x = np.array(cases).T
    expected = np.column_stack([betaln(a, b), betainc(a, b, x), betaincc(a, b, x)])
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    assert np.max(abs(np.array(actual)[:, 0] - expected[:, 0])) < 1e-13


@needs_node
def test_ordered_probabilities():
    states = [[.3, .7, 1.3, 5.7], [7.3, .7, 2.3, 9.7],
              [5.2, 10.8, .2, 1.8], [21.1, 3.8, 9.7, 12.4]]
    logs = np.log([.36, .04, .17, .43]).tolist()
    cases = [[phi, states, logs] for phi in [.001, .2, .3, .5, .96]]
    cases.append([.001, [[130, .7, 121, 1.7]], [0]])
    actual = js("""([p,s,w])=>[...s.flatMap(t=>E.logMasses(p,...t)),
        ...['L','R'].map(side=>E.logOddsRatioJoint4(p,s,w,side))]""", cases)
    for (phi, shapes, weights), row in zip(cases, actual):
        expected = [v for t in shapes for v in _log_masses(phi, *t)]
        expected.extend(log_odds_ratio_joint4(phi, shapes, weights, side) for side in "LR")
        np.testing.assert_allclose(row, expected, atol=1e-10, rtol=0)


@needs_node
def test_calibration():
    cases = [[n, m, p, side] for p in [.2, .3, .5] for side in "LR"
             for n in range(0, 19, 3) for m in range(0, 19, 3)]
    actual = js("args=>String(E.optimLogGamma(...args))", cases)
    np.testing.assert_allclose(list(map(float, actual)), [optim_log_gamma(*a) for a in cases],
                               atol=1e-12, rtol=0)
    assert float(actual[cases.index([3, 3, .5, "L"])]) == optim_log_gamma(3, 3, .5, "L") == 0


@needs_node
def test_symmetric_target_decision():
    hx, hm, x, m = [0, 0], [3, 0], [1, 2], [3, 3]
    actual = js("""([hx,hm,x,m])=>{
        const d=new E.ICFO(hx,hm,.5), r=d.decision(1,x,m);
        return [r.next_dose,r.eliminated,d.finish(x,m,r.eliminated).mtd];
    }""", [[hx, hm, x, m]])[0]
    assert actual[:2] == [1, [False, False]]
    for backend in (["python", "c"] if native.is_available() else ["python"]):
        d = ICFO(hx, hm, .5, backend=backend)
        mask = np.zeros(2, bool)
        assert actual == [d.step(1, x, m, mask), mask.tolist(), d.finish(x, m, mask)["mtd"]]


@needs_node
def test_dashboard_recorded_exclusions_are_design_specific():
    dashboard(r"""
    preset(3);
    for(let i=0;i<3;i++) el('remove').onclick();
    const trial=state();
    trial.doses[0].hm=trial.doses[1].hm=6;
    trial.doses[1].hx=4;
    restore(JSON.stringify(trial));
    record(0);
    assert.equal(el('logDose').selectedIndex,1);
    record(2);
    const post=ctx.read().post[1];
    assert.equal(post.tail.toFixed(4),'0.9516');
    assert.equal(post.current.toFixed(4),'0.8691');
    for(let i=0;i<3;i++){
        assert.equal(el('logDose').selectedIndex,0);
        record(0);
    }
    function check(){
        clean();
        assert.deepEqual(state().doses.map(d=>[d.x,d.m,d.eliminated]),[[0,12,false],[2,3,true]]);
        assert.match(el('diagnostics').innerHTML,/CFO \(no history\)<\/small><b>Escalate → Dose 2/);
        assert.match(el('selection').innerHTML,/iCFO Recommended MTD · Dose 1/);
        assert.match(el('selection').innerHTML,/CFO \(no history\) MTD: Dose 2/);
    }
    check();
    const legacy=state();
    delete legacy.manualCut;
    restore(JSON.stringify(legacy));
    check();
    el('undoCohort').onclick();
    record(0);
    check();
    el('clearLog').onclick();
    const snapshot=save();
    preset(0);
    restore(snapshot);
    check();
    const row=el('counts').rows[1];
    for(const checked of [false,true]){
        el('counts').oninput({target:{type:'checkbox',checked,closest:()=>row}});
    }
    assert.match(el('selection').innerHTML,/CFO \(no history\) MTD: Dose 1/);
    assert.match(el('diagnostics').innerHTML,/CFO \(no history\)<\/small><b>Stay → Dose 1/);
    """)


@needs_node
def test_dashboard_edotecarin_and_local_charts():
    dashboard(r"""
    preset(1);
    const s=state();
    assert.deepEqual(s.doses.map(d=>d.x),[0,1,0,0]);
    assert.deepEqual(s.doses.map(d=>d.m),[3,6,3,3]);
    assert.equal(s.doses.findIndex(d=>d.current),3);
    assert.equal(s.doses[3].label,'15 mg/m²');
    for(const content of [el('selection').innerHTML,el('protocol').textContent])
        assert.ok(content.includes('w_k = 1 / Var_*(p_k)'));
    assert.ok(el('workflow').innerHTML.replace(/<[^>]+>/g,'').includes('wk = 1 / Var*(pk)'));
    el('reps').value=200;
    for(const local of [true,false]){
        el('local').checked=local;
        await ctx.run();
        const panels=el('results').innerHTML.split('<div class="panel">').slice(1);
        assert.equal(panels.length,2);
        panels.forEach((panel,i)=>{
            assert.ok(panel.includes(i?'Overdose allocation':'PCS'));
            assert.equal(panel.includes('iCFO (Local-Only)'),local);
            assert.equal(panel.match(/<rect /g).length,2*s.simulation.scenarios.length*(local?3:2));
        });
    }
    """)


@needs_node
def test_web_r1_f2_continuity():
    rows = js("""piG=>{
        const hx=[0,0,0,2],hm=[0,0,0,6],x=[1,0,3,3],m=[6,3,6,3];
        const mask=[false,false,false,true],d=new E.ICFO(hx,hm,.3,{piG});
        const cfo=new E.CFO().selection(x,m,mask),fit=d.selection(x,m,mask);
        return [d.finish(x,m,mask).mtd,cfo.mtd,fit.fitted,cfo.fitted,
                fit.weights.slice(0,3),cfo.weights.slice(0,3)];
    }""", [.5, 1e-8, 0])
    for dose, cfo, fitted, reference, weights, current in rows:
        assert dose == cfo == 2
        assert fitted == reference and fitted[-1] is None
        assert weights == current


@needs_node
def test_tab3_independent_cfo_mask():
    # Exercise the displayed MTDs, including the mask passed by render().
    html = js("""()=>{
        const elements={}, document={
            getElementById:id=>elements[id]??={},
            querySelector:()=>({}), querySelectorAll:()=>[]
        };
        const app=require('fs').readFileSync('web/app.js','utf8');
        const ctx={window:{ICFOEngine:E},document};
        require('vm').runInNewContext(app.replace('openTab(0); load();',''),ctx);
        const hx=[0,2],hm=[3,3],x=[0,5],m=[6,9],design=new E.ICFO(hx,hm);
        ctx.render({design,hx,hm,x,m,c:1,labels:['d1','d2'],mask:[false,false],
                    post:design.posterior(x,m),opts:{phi:.3,tauElim:.95,safetyGuard:true}});
        return elements.selection.innerHTML;
    }""", [None])[0]
    assert "iCFO Recommended MTD · d1" in html
    assert "CFO (no history) MTD: d2" in html
    assert "Eliminated</td>" in html


PRESETS = [
    [[0, 0, 0, 1], [0, 3, 0, 7], [0, 0, 0, 3], [3]*4, 3],
    [[0, 0, 1, 4], [3, 6, 9, 9], [0, 1, 0, 0], [3, 6, 3, 3], 3],
    [[0, 1, 4, 3, 2], [6, 9, 12, 6, 3], [0, 0, 1, 0, 0], [3, 3, 3, 0, 0], 2],
]


@needs_node
def test_interim_and_final():
    cases = [a + [[False]*len(a[0])] for a in PRESETS]
    rng = np.random.default_rng(20261225)
    for _ in range(30):
        j = int(rng.integers(3, 7))
        c = int(rng.integers(j))
        hm = 3*rng.integers(0, 6, j)
        m = 3*rng.integers(0, 5, j)
        m[c] = max(m[c], 3)
        mask = np.arange(j) >= rng.integers(c+1, j+1)
        cases.append([rng.binomial(hm, .25).tolist(), hm.tolist(),
                      rng.binomial(m, .31).tolist(), m.tolist(), c, mask.tolist()])
    actual = js("""([hx,hm,x,m,c,mask])=>{
        const d=new E.ICFO(hx,hm), w=d.weights(x,m), post=d.posterior(x,m);
        const next=d.step(c,x,m,mask);
        return [w.omega_g,w.omega,w.local,post.map(t=>[t.mean,t.tail,t.borrowed]),
          next,mask,d.selectMtd(x,m,mask),E.selectMtdIcfo(.3,post.map(t=>t.mean),
            post.map(t=>1/t.variance),m,mask),d.selection(x,m,mask).weights,
            new E.ICFO(hx,hm,.3,{mtdMode:'current_pava'}).finish(x,m,mask).mtd];
    }""", cases)
    for case, row in zip(cases, actual):
        hx, hm, x, m, c, mask = case
        x, m, mask = map(np.asarray, (x, m, mask))
        design = ICFO(hx, hm, backend="python")
        omega, g, local = design.weights(x, m)
        post = design.posterior(x, m)
        for found, ref in zip(row[:4], (g, omega, local, post)):
            np.testing.assert_allclose(found, ref, atol=1e-10, rtol=0)
        assert design.step(c, x, m, mask) == row[4], case
        assert mask.tolist() == row[5]
        assert design.finish(x, m, mask)["mtd"] == row[6]
        a0, b0 = x+.3, (m-x)+.7
        a1, b1 = np.asarray(design.priors).T + np.array([x, m-x])
        def variance(a, b):
            return a*b/((a+b)**2*(a+b+1))
        delta = a1/(a1+b1)-a0/(a0+b0)
        weights = 1/(omega*variance(a1, b1)+(1-omega)*variance(a0, b0)
                     + omega*(1-omega)*delta**2)
        np.testing.assert_allclose(row[8], weights, rtol=1e-12)
        assert select_mtd_icfo(.3, [t.mean for t in post], weights, m, mask) == row[7]
        current = ICFO(hx, hm, mtd_mode="current_pava", backend="python")
        assert current.finish(x, m, mask)["mtd"] == row[9]


@needs_node
def test_matched_trials():
    hx, hm = map(np.array, PRESETS[2][:2])
    q = (hx+.3)/(hm+1)
    p = [.05, .15, .3, .45, .6]
    designs = [ICFO(hx, hm), CFO(), BOIN(.3, q, [0]*5), BOIN(.3, q, [3]*5),
               BOIN(.3, q, [6]*5), BOIN(.3, q, iboin_robust_pess(q, [3]*5)),
               ICFO(hx, hm, m_max=0), ICFO(hx, hm, borrowing_mode="local_only",
                                          coherence_guard=False, safety_guard=False),
               ICFO(hx, hm, mtd_mode="current_pava")]
    bank = np.random.default_rng(42).random((30, 5, 24))
    actual = js("""([hx,hm,q,p,U])=>{
        const designs=[new E.ICFO(hx,hm),new E.CFO(),new E.BOIN(),new E.iBOIN(.3,q,3),
          new E.iBOIN(.3,q,6),new E.iBOINR(.3,q),new E.ICFO(hx,hm,.3,{mMax:0}),
          new E.ICFO(hx,hm,.3,{borrowingMode:'local_only',coherenceGuard:false,safetyGuard:false}),
          new E.ICFO(hx,hm,.3,{mtdMode:'current_pava'})];
        return designs.map(d=>{
          if(JSON.stringify(d.simulateTrial(p))!==JSON.stringify(d.simulateTrial(p))) throw Error();
          const r=d.simulateTrial(p,{U});
          return [r.trajectory,r.mtd,r.eliminated];
        });
    }""", [[hx.tolist(), hm.tolist(), q.tolist(), p, u.tolist()] for u in bank])
    for d, rows in zip(designs, zip(*actual, strict=True), strict=True):
        for backend in (["python", "c"] if native.is_available() else ["python"]):
            trials = simulate_batch(d, p, bank, backend=backend)
            for row, r in zip(rows, trials, strict=True):
                assert row == [list(r["trajectory"]), r["mtd"], r["eliminated"].tolist()]


@needs_node
def test_web_helper_exports():
    subprocess.run([NODE, "--input-type=module", "-e", """
        import assert from 'node:assert/strict';
        import {readFileSync} from 'node:fs';
        import {runInNewContext} from 'node:vm';
        import api, {traceTrial,safetyEliminationTable} from './web/icfo_engine.mjs';
        const window={};
        runInNewContext(readFileSync('./web/icfo_engine.js','utf8'), {window});
        for(const [key,fn] of Object.entries({traceTrial,safetyEliminationTable})) {
            assert.equal(typeof fn,'function');
            assert.equal(fn,api[key]);
            assert.equal(typeof window.ICFOEngine[key],'function');
        }
        assert.deepEqual(safetyEliminationTable(.3,.95,6,9).map(r=>r.m),[6,7,8,9]);
    """], cwd=ROOT, check=True)


@needs_node
def test_safety_elimination_table():
    cases = [[p, t] for p in (.2, .3) for t in (.90, .95)] + [[.9, .999]]
    actual = js("""([p,t])=>{
        const c=new E.CFO(p,{tauElim:t}), i=new E.ICFO([0],[0],p,{tauElim:t});
        return E.safetyEliminationTable(p,t).map(row=>{
            for(let x=0;x<=row.m;x++) {
                for(const d of [c,i]) {
                    const decision=d.decision(0,[x],[row.m]);
                    if(decision.eliminated[0] !== (row.xElim!==null && x>=row.xElim))
                        throw Error('Safety decision differs from boundary');
                }
            }
            return row;
        });
    }""", cases)
    for (phi, tau), rows in zip(cases, actual):
        assert [row["m"] for row in rows] == list(range(3, 19))
        for row in rows:
            m = row["m"]
            x = np.arange(m+1)
            tails = betaincc(phi+x, 1-phi+m-x, phi)
            hits = np.flatnonzero(tails >= tau)
            if hits.size:
                assert row["xElim"] == hits[0]
                assert row["tailProb"] == pytest.approx(tails[hits[0]], rel=0, abs=1e-12)
            else:
                assert row["xElim"] is row["tailProb"] is None


@needs_node
def test_trial_traces():
    cases = []
    curves = [[.05, .12, .30, .75], [.03, .11, .14, .33], [.05, .15, .30, .45, .60]]
    for (hx, hm, *_), p in zip(PRESETS, curves):
        for seed, size, cohorts in [(20261225, 3, 8), (42, 2, 7), (161, 4, 6)]:
            cases.append([hx, hm, p, seed, size, cohorts])
        cases.append([hx, hm, [1]*len(p), 13, 3, 8])
    actual = js("""([hx,hm,p,seed,cohortSize,ncohort])=>{
        const random=E.mulberry32(seed),opts={seed,cohortSize,ncohort};
        const U=p.map(()=>Array.from({length:cohortSize*ncohort},random));
        return [U,...[new E.ICFO(hx,hm),new E.CFO()].map(d=>{
            const trace=E.traceTrial(d,p,{cohortSize,ncohort,U});
            const seeded=seed===20261225?E.traceTrial(d,p):E.traceTrial(d,p,opts);
            if(JSON.stringify(trace)!==JSON.stringify(seeded)) throw Error('Seed mismatch');
            return [trace,d.simulateTrial(p,{cohortSize,ncohort,U})];
        })];
    }""", cases)
    for (hx, hm, p, _, size, cohorts), (bank, *trials) in zip(cases, actual):
        for d, (trace, trial) in zip([ICFO(hx, hm, backend="python"), CFO()], trials):
            ref = simulate(d, p, bank, cohorts, size, backend="python")
            for key in ("mtd", "early_stop", "eliminated", "x", "m"):
                assert trace[key] == trial[key] == np.asarray(ref[key]).tolist()
            steps = trace["steps"]
            assert [s["dose"] for s in steps] == trial["trajectory"] == list(ref["trajectory"])
            x, m = np.zeros((2, len(p)), dtype=int)
            mask = np.zeros(len(p), bool)
            for t, step in enumerate(steps, 1):
                c = step["dose"]
                dlts = sum(u < p[c] for u in bank[c][m[c]:m[c]+size])
                x[c] += dlts
                m[c] += size
                assert (step["cohort"], step["dlts"]) == (t, dlts)
                assert step["cumX"] == x.tolist() and step["cumM"] == m.tolist()
                assert step["nextDose"] == d.step(c, x, m, mask, backend="python")
                assert step["eliminated"] == mask.tolist()
                if isinstance(d, ICFO):
                    weights, g, _ = d.weights(x, m)
                    np.testing.assert_allclose([step["omega_g"], step["omega_c"]],
                                               [g, weights[c]], atol=1e-10, rtol=0)
                else:
                    assert step["omega_g"] == step["omega_c"] == 0


@needs_node
def test_ma1_inactive_dose_crosses_cutoff():
    result, = js("""() => {
        const d=new E.ICFO([0,5],[6,6],.30,{mMax:6,piG:.5,piL:.8,tauElim:.95});
        const x=[0,0],m=[0,0],steps=[];
        let mask=[false,false],c=0;
        for(const y of [1,0,2,0,0]){
            x[c]+=y;
            m[c]+=3;
            const r=d.decision(c,x,m,mask);
            steps.push([c,r.next_dose,r.eliminated,d.posterior(x,m)[1].tail]);
            c=r.next_dose;
            mask=r.eliminated;
        }
        const fresh=[false,false];
        const final=d.selection([3,0],[3,3],fresh);
        return {steps,mtd:final.mtd,fresh};
    }""", [None])
    steps = result["steps"]
    assert [v[0] for v in steps] == [0, 0, 1, 0, 0]
    assert [v[1] for v in steps] == [0, 1, 0, 0, 0]
    assert [v[2] for v in steps] == [[False, False]]*3 + [[False, True]]*2
    assert steps[2][3] < .95
    assert steps[3][3] == pytest.approx(.9520, abs=5e-5)
    assert result["mtd"] == -1
    assert result["fresh"] == [False, False]


CFO_CASES = json.loads((ROOT / "tests/cfo_cases.json").read_text())


@needs_node
@pytest.mark.parametrize("action,c,x,m,nxt,expected", CFO_CASES["next"])
def test_web_cfo_next_cohort(action, c, x, m, nxt, expected):
    result, = js("([c,x,m])=>new E.CFO(.3).decision(c,x,m)", [[c, x, m]])
    assert result["next_dose"] == nxt, action
    assert result["eliminated"] == expected


@needs_node
@pytest.mark.parametrize("phi,x,m,expected", CFO_CASES["mtd"])
def test_web_shiny_cfo_mtd(phi, x, m, expected):
    result, = js("""([p,x,m])=>{
        const c=new E.CFO(p), d=new E.ICFO(x,m,p,{mMax:0});
        const boin=[E.BOIN,E.iBOIN,E.iBOINR].map(D=>new D(p,x.map(()=>p),3).finish(x,m).mtd);
        return [c.selection(x,m),d.selection(x,m),E.selectMtdCfo(p,x,m),boin];
    }""", [[phi, x, m]])
    fit, no_borrowing, dose, boin = result
    assert no_borrowing == fit
    assert fit["mtd"] == dose == expected
    a, b = np.array(x)+phi, np.subtract(m, x)+1-phi
    np.testing.assert_allclose(fit["means"], a/(np.array(m)+1))
    np.testing.assert_allclose(fit["weights"], (np.array(m)+1)**2*(np.array(m)+2)/(a*b))
    if phi == .2:
        assert boin == [0]*3
