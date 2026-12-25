"""Matched trials and sampling errors shared by the two experiment runners."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icfo import BLRM, ICFO, iboin_robust_pess
from icfo._trial import simulate_batch
from icfo.boin import BOIN
from icfo.cfo import CFO

SEED = 20261225
I3, I6, ROBUST = "iBOIN(PESS=3)", "iBOIN(PESS=6)", "iBOIN-R(PESS=3)"
SIX = ("CFO", "BOIN", I3, I6, "rMAP-BLRM", "iCFO")
MAIN = SIX[:4]+(ROBUST,)+SIX[4:]
ABLATIONS = {"iCFO": {}, "iCFO-Local": dict(borrowing_mode="local_only"),
             "iCFO-Global": dict(pi_l=1.),
             "iCFO-BorrowOnlySafety": dict(safety_guard=False),
             "iCFO-NoCoh": dict(coherence_guard=False),
             "iCFO-CurrPAVA": dict(mtd_mode="current_pava")}
SENSITIVITY = {"iCFO": {}, "M_max=3": dict(m_max=3), "M_max=9": dict(m_max=9),
               "pi_g=0.3": dict(pi_g=.3), "pi_g=0.7": dict(pi_g=.7),
               "pi_l=0.5": dict(pi_l=.5)}
OPTIONS = ABLATIONS | SENSITIVITY
METRICS = ("PCS (%)", "OverSel (%)", "MTD_Allo (%)", "Over_Allo (%)",
           "Risk_Over50 (%)", "EarlyStop (%)", "Avg_N", "Mean_Omega",
           "Mean_Omega_G", "Mean_W_Hist")


def designs(s, methods, backend="auto"):
    x, m, phi = np.array(s.hist_x), np.array(s.hist_m), s.phi
    q = (x+phi)/(m+1)
    result = {}
    for name in methods:
        if name == "CFO":
            d = CFO(phi, backend=backend)
        elif name == "rMAP-BLRM":
            d = BLRM(x, m, phi, doses=s.doses, backend=backend)
        elif name in OPTIONS:
            d = ICFO(x, m, phi, backend=backend, **OPTIONS[name])
        else:
            n = np.minimum(m, {"BOIN": 0, I3: 3, I6: 6, ROBUST: 3}[name])
            d = BOIN(phi, q, iboin_robust_pess(q, n, phi) if name == ROBUST else n, backend=backend)
        result[name] = d
    return result


def metrics(r, target):
    m, k = r["m"], r["mtd"]
    n = int(m.sum())
    over = int(m[target+1:].sum())
    return (100*(k == target), 100*(k > target), 100*m[target]/n if target >= 0 else 0.,
            100*over/n, 100*(2*over >= n), 100*r["early_stop"], n,
            r.get("mean_omega_treated"), r.get("final_omega_g"), r.get("final_w_hist"))


def trials(s, methods, reps, seed, backend="auto"):
    rng = np.random.default_rng(seed)
    bank = designs(s, methods, backend)
    rows = np.empty((len(bank), reps, len(METRICS)))
    u = rng.random((reps, len(s.hist_m), 3*s.ncohort))
    for a, (name, design) in enumerate(bank.items()):
        for i, r in enumerate(simulate_batch(design, s.p_true, u, s.ncohort)):
            row = metrics(r, s.mtd)
            if not all(np.isfinite(v) for v in row if v is not None):
                raise FloatingPointError(f"Non-finite result for {name}, trial {i}")
            rows[a, i] = row
    return dict(zip(bank, rows))


def _estimate(values, clustered):
    # Rows are independent curves for random designs, individual trials otherwise.
    # For conditional borrowing summaries, use the ratio of totals and cluster scores.
    n = len(values)
    out = {}
    for key, col in zip(METRICS, values.reshape(n, -1, len(METRICS)).transpose(2, 0, 1)):
        counts = np.isfinite(col).sum(axis=1)
        total = int(counts.sum())
        if total == 0:
            continue
        sums = np.nansum(col, axis=1)
        mean = sums.sum()/total
        if clustered:
            score = (sums-mean*counts)/counts.mean()
        else:
            score = sums[counts > 0]
        se = score.std(ddof=1)/np.sqrt(len(score)) if len(score) > 1 else None
        out[key] = dict(mean=float(mean), mcse=se, n=total)
    return out


def summarize(rows, clustered=False):
    paired = {}
    for name in ("CFO", I3, I6, "rMAP-BLRM"):
        if name in rows:
            paired["iCFO - "+name] = rows["iCFO"]-rows[name]
    return {key: {name: _estimate(v, clustered) for name, v in data.items()}
            for key, data in (("methods", rows), ("contrasts", paired))}


def combine(tables):
    """Equal fixed-stratum weights with independent simulation streams."""
    result = {}
    for group, methods in tables[0].items():
        result[group] = {}
        for name, metrics in methods.items():
            row = result[group][name] = {}
            for key in metrics:
                vals = [t[group][name].get(key) for t in tables]
                if None in vals:
                    continue
                errors = [v["mcse"] for v in vals]
                row[key] = dict(mean=np.mean([v["mean"] for v in vals]),
                                mcse=None if None in errors else np.linalg.norm(errors)/len(vals),
                                n=sum(v["n"] for v in vals))
    return result


def diagnostics(cells):
    """Check completed trial counts and estimates before publishing either report.

    Simulation exceptions and non-finite raw metrics already abort at source.
    Only the common endpoints are defined for every design and every trial.
    """
    missing = invalid = 0
    for cell, expected in cells:
        for group in cell.values():
            for row in group.values():
                missing += max(abs(expected-row[k]["n"]) for k in METRICS[:7])
                for estimate in row.values():
                    invalid += sum(not np.isfinite(v) for v in estimate.values() if v is not None)
    counts = dict(failures=missing, non_finite=invalid)
    if missing or invalid:
        raise ArithmeticError(counts)
    return counts


def table(title, data):
    rows = data["methods"] | data["contrasts"]
    keys = [k for k in METRICS if any(k in r for r in rows.values())]
    lines = [f"### {title}", "", "| Method | "+" | ".join(keys)+" |", "|---|"+"---:|"*len(keys)]
    for name, row in rows.items():
        cells = []
        for k in keys:
            if k not in row:
                cells.append("-")
            else:
                v = row[k]
                se = "-" if v["mcse"] is None else f"{v['mcse']:.3f}"
                cells.append(f"{v['mean']:.3f} ({se})")
        lines.append(f"| {name} | "+" | ".join(cells)+" |")
    return lines+[""]


def header(title, report):
    d = report["diagnostics"]
    return [f"# {title}", "", f"Failures {d['failures']} | Non-finite results {d['non_finite']} "
            f"| Seed {SEED}", "",
            "Cells give means with Monte Carlo standard errors in parentheses. "
            "Contrasts use paired trials. Percentage contrasts use percentage points. "
            "Allocation fractions use each trial's enrolled sample. Risk_Over50 counts "
            "trials with at least half the sample above the target dose. "
            "When all doses are toxic, stopping without selection counts as correct.",
            "", "Mean_Omega averages final weights over treated doses with history, "
            "excluding trials with no such dose. Mean_Omega_G and Mean_W_Hist summarize "
            "the final global and historical mixture probabilities. "
            "iBOIN uses (x0 + phi)/(m0 + 1) and caps PESS at the available count.", ""]


def save(directory, stem, report, lines, summary=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/(stem+".json")).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                          encoding="utf-8")
    (directory/((summary or stem)+".md")).write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(report["diagnostics"])
