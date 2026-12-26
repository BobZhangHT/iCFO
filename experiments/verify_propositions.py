"""Reproduce Table S5 with matched dose-indexed patient streams."""
from collections import Counter
from functools import cache
import json

import numpy as np

from _ademp import ROOT, SEED, I6, designs
from icfo.cfo import CFO
from icfo.icfo import ICFO
from icfo.scenarios import FIXED_SCENARIOS_12 as FIXED

REPS, FALLBACK = 200, 2000
CAP, TOL = 6, 1e-12


def conflict():
    d = ICFO([0], [6], backend="python")
    rows = []
    for n in (3, 6, 12, 24):
        shift = abs(d.posterior([n], [n])[0].mean - (n+d.phi)/(1+n))
        bound = CAP/(1+n+CAP)
        rows.append(dict(m=n, bound=bound, shift=shift, percent=100*shift/bound))
    return rows


def outcomes(s, seed, reps):
    u = np.random.default_rng(seed).random((reps, len(s.hist_m), 3*s.ncohort))
    return (u < np.array(s.p_true)[:, None]).reshape(reps, len(s.hist_m), -1, 3).sum(-1)


def run(design, samples, counts=None, inspect=None):
    """Memoize deterministic transitions per design, counting every visit."""
    @cache
    def step(c, x, m, mask):
        eliminated = np.array(mask)
        nxt = design.step(c, np.array(x), np.array(m), eliminated)
        stats = Counter()
        if counts is not None and not eliminated[c]:
            rate = x[c]/m[c]
            stats.update(eligible=1, upward=int(rate >= design.phi and nxt > c),
                         downward=int(rate <= design.phi and nxt < c))
        if inspect:
            stats.update(inspect(x, m))
        return int(nxt), tuple(eliminated.tolist()), stats

    @cache
    def finish(x, m, mask):
        return int(design.finish(np.array(x), np.array(m), np.array(mask))["mtd"])

    _, doses, cohorts = samples.shape
    trials = []
    for sample in samples.tolist():
        x, m, mask = [0]*doses, [0]*doses, (False,)*doses
        c, decisions = 0, []
        for _ in range(cohorts):
            x[c] += sample[c][m[c]//3]
            m[c] += 3
            c, mask, stats = step(c, tuple(x), tuple(m), mask)
            decisions.append((c, mask))  # Includes terminal screening and recommendation.
            if counts is not None:
                counts.update(stats)
            if c == -1:
                break
        trials.append((decisions, finish(tuple(x), tuple(m), mask)))
    return trials


def fallback(s, samples):
    rows = []
    zero = (0,)*len(s.hist_m)
    for guard in (False, True):
        options = dict(coherence_guard=guard, backend="python")
        ref = run(CFO(s.phi, **options), samples)
        for key in ("m_max", "pi_g", "pi_l", "zero_history"):
            history = (s.hist_x, s.hist_m) if key != "zero_history" else (zero, zero)
            disable = {key: 0} if key != "zero_history" else {}
            candidate = run(ICFO(*history, s.phi, **options, **disable), samples)
            diffs = [(a != b, u != v) for (a, u), (b, v) in zip(ref, candidate, strict=True)]
            rows.append(dict(guard=guard, disabled=key, trials=len(diffs),
                             decision_mismatches=sum(a for a, b in diffs),
                             mtd_mismatches=sum(b for a, b in diffs),
                             mismatches=sum(a or b for a, b in diffs)))
    return rows


def diagnostics(s, d, cfo):
    def inspect(x, m):
        stats = Counter(states=len(m), identity_errors=0, bound_errors=0,
                        both=0, cfo_only=0, icfo_only=0, neither=0)
        weights, _g, _local = d.weights(x, m)
        g, local = d._posterior_weights(x, m)
        for k, post in enumerate(d.posterior(x, m)):
            n = m[k]
            base = (x[k]+s.phi)/(1+n)
            cap = min(CAP, s.hist_m[k])
            hist = s.hist_x[k]/s.hist_m[k] if cap else 0
            delta = post.mean-base
            expected = weights[k]*cap*(hist-base)/(1+n+cap)
            stats["identity_errors"] += int(abs(delta-expected) > TOL)
            stats["bound_errors"] += int(abs(delta) > CAP/(1+n+CAP)+TOL)
            if n >= 3:
                # Isolate k from the suffix elimination induced by lower doses.
                mask = np.ones(len(m), bool)
                mask[k] = False
                d._screen(x, m, mask, g, local)
                a = int(cfo.unsafe(k, x[k], n))
                stats[(("neither", "icfo_only"), ("cfo_only", "both"))[a][int(mask[k])]] += 1
        return stats
    return inspect


def evaluate():
    streams = np.random.SeedSequence(SEED).spawn(len(FIXED))
    results = {}
    for (name, s), seed in zip(FIXED.items(), streams, strict=True):
        samples = outcomes(s, seed, FALLBACK if name == "S1" else REPS)
        if name == "S1":
            checks = fallback(s, samples)
        ds = designs(s, ("iCFO", I6, "CFO"), backend="python")
        d = ds["iCFO"]
        ic, ib = Counter(), Counter()
        run(d, samples[:REPS], ic, diagnostics(s, d, ds["CFO"]))
        run(ds[I6], samples[:REPS], ib)
        for c in range(d.size):
            x, m, mask = np.zeros(d.size, int), np.zeros(d.size, int), np.zeros(d.size, bool)
            x[c], m[c] = 3, 10
            nxt = d.step(c, x, m, mask)
            ic.update(grid=1, retained=int(not mask[c] and nxt == c))
        results[name] = {"iCFO": ic, I6: ib}
    totals = {}
    for method in ("iCFO", I6):
        t = Counter()
        for pair in results.values():
            t.update(pair[method])
        for direction in ("upward", "downward"):
            t[direction+"_pct"] = 100*t[direction]/t["eligible"]
        totals[method] = t
    ic = totals["iCFO"]
    ic["treated"] = sum(ic[k] for k in ("both", "cfo_only", "icfo_only", "neither"))
    ic["retention_pct"] = 100*ic["retained"]/ic["grid"]
    summary = {k: sum(row[k] for row in checks) for k in
               ("trials", "decision_mismatches", "mtd_mismatches", "mismatches")}
    return dict(seed=SEED, backend="python", tolerance=TOL, trials_per_scenario=REPS,
                trials=len(results)*REPS, conflict=conflict(), fallback=summary,
                fallback_details=checks, totals=totals, scenarios=results)


def table(data):
    i, b = data["totals"]["iCFO"], data["totals"][I6]
    f = data["fallback"]
    rows = []
    for r in data["conflict"]:
        mantissa, exponent = f"{r['shift']:.3e}".split("e")
        rows.append(rf"{r['m']} & {r['bound']:.3f} & ${mantissa}\times 10^{{{int(exponent)}}}$"
                    rf" & {r['percent']:.4g} \\")
    conflict_rows = "\n".join(rows)
    return rf"""% Generated by experiments/verify_propositions.py
\begin{{table}}[htbp]\centering
\renewcommand{{\thetable}}{{S5}}
\caption{{Numerical checks of Propositions 1--3 at $\phi=0.30$.}}\label{{tab:S5}}\smallskip
\singlespacing\small\setlength{{\tabcolsep}}{{3pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrr@{{}}}}
\toprule
\multicolumn{{4}}{{@{{}}l}}{{\itshape A. Historical influence and exact CFO fallback (Proposition 1)}} \\
\multicolumn{{4}}{{@{{}}l}}{{Maximal conflict: historical $0/6$, current $m_k/m_k$, $(M_{{\max}},\pi_G,\pi_L)=(6,0.5,0.8)$}} \\
\midrule
$m_k$ & Bound $6/(7+m_k)$ & $|\hat p_k-\hat p_k^{{(0)}}|$ & Shift / bound (\%) \\
{conflict_rows}
\midrule
\multicolumn{{2}}{{@{{}}l}}{{All dose states (S1--S12)}} & Identity errors & Bound violations \\
\multicolumn{{2}}{{@{{}}l}}{{{i['states']:,} observations}} & {i['identity_errors']:,} & {i['bound_errors']:,} \\
\midrule
\multicolumn{{4}}{{@{{}}l}}{{S1: 2,000 trials per condition with coherence on and off, matched to CFO}} \\
\multicolumn{{4}}{{@{{}}l}}{{Conditions: $M_{{\max}}=0$, $\pi_G=0$, $\pi_L=0$, or $m_{{0k}}=0$ at every dose}} \\
Trials & Decision mismatches & MTD mismatches & Any mismatch \\
{f['trials']:,} & {f['decision_mismatches']:,} & {f['mtd_mismatches']:,} & {f['mismatches']:,} / {f['trials']:,} \\
\bottomrule
\end{{tabular*}}\par\medskip
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrr@{{}}}}
\toprule
\multicolumn{{4}}{{@{{}}l}}{{\itshape B. Clinical coherence and pointwise overdose screening (Propositions 2 and 3)}} \\
\midrule
Design & Eligible decisions & Upward violations & Downward violations \\
\textbf{{iCFO}} & {i['eligible']:,} & {i['upward']:,} ({i['upward_pct']:.2f}\%) & {i['downward']:,} ({i['downward_pct']:.2f}\%) \\
iBOIN (PESS=6) & {b['eligible']:,} & {b['upward']:,} ({b['upward_pct']:.2f}\%) & {b['downward']:,} ({b['downward_pct']:.2f}\%) \\
\multicolumn{{4}}{{@{{}}l}}{{iCFO retention at $x_C/m_C=3/10$ (12 histories, five doses): {i['retained']}/{i['grid']} ({i['retention_pct']:.1f}\%).}} \\
\midrule
Screen ($m_k\ge 3$) & iCFO triggers & No iCFO trigger & Total \\
CFO triggers & {i['both']:,} & {i['cfo_only']:,} & {i['both']+i['cfo_only']:,} \\
CFO does not trigger & {i['icfo_only']:,} & {i['neither']:,} & {i['icfo_only']+i['neither']:,} \\
Total & {i['both']+i['icfo_only']:,} & {i['cfo_only']+i['neither']:,} & {i['treated']:,} \\
\bottomrule
\end{{tabular*}}\par\smallskip
\parbox{{\linewidth}}{{\raggedright Note: S1--S12 use {data['trials_per_scenario']} matched trials each ({data['trials']:,} total). Eligibility requires survival of screening.\\
Both screens use the same iCFO states after each cohort, counting repeated visits.}}
\end{{table}}
"""


if __name__ == "__main__":
    data = evaluate()
    i = data["totals"]["iCFO"]
    if (data["fallback"]["mismatches"] or i["retained"] != i["grid"] or
            any(i[k] for k in ("identity_errors", "bound_errors", "upward", "downward", "cfo_only"))
            or any(r["shift"] > r["bound"] for r in data["conflict"])):
        raise RuntimeError(f"Proposition check failed: {data['fallback']}, {i}")
    for path, content in (
        (ROOT / "results/tables/proposition_corroboration.json", json.dumps(data, indent=2)+"\n"),
        (ROOT / "manuscript/tables/tableS5_prop_corroboration.tex", table(data)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf8", newline="\n")
    print(data["fallback"], data["totals"])
