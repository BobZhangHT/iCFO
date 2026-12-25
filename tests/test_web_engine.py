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
from icfo._trial import simulate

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
        const hx=[0,2],hm=[3,3],x=[0,5],m=[3,9],design=new E.ICFO(hx,hm);
        ctx.render({design,hx,hm,x,m,c:1,labels:['d1','d2'],mask:[false,false],
                    post:design.posterior(x,m),opts:{phi:.3,tauElim:.95,safetyGuard:true}});
        return elements.selection.innerHTML;
    }""", [None])[0]
    assert "iCFO Recommended MTD · d1" in html
    assert "CFO (no history) MTD: d2" in html
    assert "Eliminated</td>" in html


PRESETS = [
    [[0, 0, 0, 1], [0, 3, 0, 7], [0, 0, 0, 3], [3]*4, 3],
    [[0, 0, 1, 4], [3, 6, 9, 9], [0, 1, 0, 1], [3, 6, 3, 3], 3],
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
            post.map((t,i)=>m[i]+t.borrowed),m,mask)];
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
        assert select_mtd_icfo(.3, [t.mean for t in post], m+omega*design.cap, m, mask) == row[7]


@needs_node
def test_matched_trials():
    hx, hm = map(np.array, PRESETS[2][:2])
    q = (hx+.3)/(hm+1)
    p = [.05, .15, .3, .45, .6]
    designs = [ICFO(hx, hm), CFO(), BOIN(.3, q, [0]*5), BOIN(.3, q, [3]*5),
               BOIN(.3, q, [6]*5), BOIN(.3, q, iboin_robust_pess(q, [3]*5)),
               ICFO(hx, hm, m_max=0), ICFO(hx, hm, borrowing_mode="local_only",
                                          coherence_guard=False, safety_guard=False)]
    bank = np.random.default_rng(42).random((30, 5, 24))
    actual = js("""([hx,hm,q,p,U])=>{
        const designs=[new E.ICFO(hx,hm),new E.CFO(),new E.BOIN(),new E.iBOIN(.3,q,3),
          new E.iBOIN(.3,q,6),new E.iBOINR(.3,q),new E.ICFO(hx,hm,.3,{mMax:0}),
          new E.ICFO(hx,hm,.3,{borrowingMode:'local_only',coherenceGuard:false,safetyGuard:false})];
        return designs.map(d=>{
          if(JSON.stringify(d.simulateTrial(p))!==JSON.stringify(d.simulateTrial(p))) throw Error();
          const r=d.simulateTrial(p,{U});
          return [r.trajectory,r.mtd,r.eliminated];
        });
    }""", [[hx.tolist(), hm.tolist(), q.tolist(), p, u.tolist()] for u in bank])
    for u, trials in zip(bank, actual):
        for d, row in zip(designs, trials):
            r = simulate(d, p, U=u, backend="python")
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
