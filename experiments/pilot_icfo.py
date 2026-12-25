"""Run the paired iCFO pilot from a source checkout."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icfo._trial import simulate
from icfo.boin import BOIN
from icfo.cfo import CFO
from icfo.icfo import ICFO

PHI, SEED = .30, 20261225
A = ([.05, .15, .30, .45, .60], [6, 9, 12, 6, 3])
B = ([.03, .08, .16, .30, .50], [6, 6, 9, 12, 6])
C = ([.15, .30, .45, .60, .72], [9, 12, 6, 3, 3])
SCENARIOS = {
    "S1": (*A, A[0], 2),
    "S2": (*B, B[0], 3),
    "S3": (*C, C[0], 1),
    "S4": (*A, [.15, .30, .48, .62, .75], 1),
    "S5": (*B, [.14, .30, .50, .68, .80], 1),
    "S6": (*A, [.48, .60, .72, .82, .90], -1),
    "S7": (*C, [.03, .08, .16, .30, .48], 3),
    "S8": ([.05, .14, .28, .45, .30], [6, 9, 12, 6, 0], [.05, .14, .48, .62, .75], 1),
}
REGIMES = {"Concordant": ["S1", "S2", "S3"], "Upward Shift": ["S4", "S5", "S6"],
           "Downward/Local": ["S7", "S8"], "Overall": list(SCENARIOS)}
METRICS = ["PCS (%)", "OverSel (%)", "MTD_Allo (%)", "Over_Allo (%)",
           "Avg_N", "EarlyStop (%)", "Mean_Omega"]


def designs(x, m):
    def borrow(**options):
        return ICFO(x, m, PHI, **options)

    return {
        "CFO": CFO(PHI),
        "BOIN": BOIN(PHI, [PHI]*5, [0]*5),
        "iBOIN(PESS=3)": BOIN(PHI, (x+PHI)/(m+1), np.minimum(m, 3)),
        "iBOIN(PESS=6)": BOIN(PHI, (x+PHI)/(m+1), np.minimum(m, 6)),
        "iCFO(M=3)": borrow(m_max=3),
        "iCFO(M=6)": borrow(),
        "iCFO-Local(M=6)": borrow(borrowing_mode="local_only"),
        "iCFO-NoCoh(M=6)": borrow(coherence_guard=False),
        "iCFO-CurrPAVA(M=6)": borrow(mtd_mode="current_pava"),
    }


class Timed:
    def __init__(self, design, samples):
        self.design, self.samples = design, samples
        self.finish = design.finish

    def step(self, *args):
        start = perf_counter_ns()
        result = self.design.step(*args)
        self.samples.append(perf_counter_ns()-start)
        return result


def metrics(result, target):
    m, selected = result["m"], result["mtd"]
    n = int(m.sum())
    return [100*(selected == target), 100*(selected > target),
            100*m[target]/n if target >= 0 else 0., 100*m[target+1:].sum()/n,
            n, 100*result["early_stop"], result.get("mean_omega_treated")]


def average(rows):
    return {key: float(np.mean(col)) if col[0] is not None else None
            for key, col in zip(METRICS, zip(*rows), strict=True)}


def run(reps):
    streams = np.random.SeedSequence(SEED).spawn(reps)
    uniforms = [np.random.default_rng(s).random((5, 24)) for s in streams]
    scenarios, tables, samples = {}, {}, {}
    for name, (history, counts, truth, target) in SCENARIOS.items():
        m = np.array(counts)
        x = np.round(m*history).astype(int)
        scenarios[name] = dict(p_hist=history, m0=counts, x0=x.tolist(), p_bridge=truth,
                               mtd_index=target)
        tables[name] = {}
        for method, design in designs(x, m).items():
            timed = Timed(design, samples.setdefault(method, []))
            rows = [metrics(simulate(timed, truth, u), target) for u in uniforms]
            tables[name][method] = average(rows)
    regimes = {
        label: {method: average([tables[s][method].values() for s in names])
                for method in tables["S1"]}
        for label, names in REGIMES.items()
    }
    timing = {method: dict(decisions=len(ns), mean_ms=float(np.mean(ns))/1e6,
                           median_ms=float(np.median(ns))/1e6)
              for method, ns in samples.items()}
    return dict(timing=timing, seed=SEED, reps=reps, phi=PHI, cohort_size=3, ncohort=8, start=0,
                scenarios=scenarios, results=tables, regimes=regimes)


def markdown(report):
    lines = ["# iCFO pilot", "",
             f"Seed {SEED} | {report['reps']} replicates per scenario | Target {PHI:.2f}", "",
             "Allocation percentages average within-trial fractions of enrolled patients. "
             "Mean_Omega averages trial means over treated doses with history. "
             "Regime means weight scenarios equally. S6 counts any selected dose as excessive.", ""]
    lines.extend(["## Wall-clock time per cohort decision", "",
                  "Times cover step() across all scenarios, including cache misses. "
                  "Methods share the CFO threshold cache when applicable.", "",
                  "| Method | Decisions | Mean (ms) | Median (ms) |", "|---|---:|---:|---:|"])
    for method, t in report["timing"].items():
        lines.append(f"| {method} | {t['decisions']} | {t['mean_ms']:.6f} | {t['median_ms']:.6f} |")
    lines.append("")
    for name, table in (report["results"] | report["regimes"]).items():
        lines.extend([f"## {name}", "", "| Method | " + " | ".join(METRICS) + " |",
                      "|---|" + "---:|"*len(METRICS)])
        for method, row in table.items():
            cells = ["-" if v is None else f"{v:.3f}" if k == "Mean_Omega" else f"{v:.2f}"
                     for k, v in row.items()]
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    result = run(args.reps)
    summary = markdown(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pilot_icfo_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.output_dir / "pilot_icfo_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
