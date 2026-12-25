"""Adaptive replay and paired prospective simulations on Japanese dose grids."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from _ademp import ROOT, SEED, SIX, designs, diagnostics, header, save, summarize, table, trials
from icfo._c_backend import resolve
from icfo.scenarios import REAL_BRIDGING_TRIALS

QUEUES = {
    "eribulin": ((0, 0, 0), (0, 0, 0), (0, 0, 0, 1, 1, 0), (1, 1, 1)),
    "edotecarin": ((0, 0, 0), (0, 0, 1, 0, 0, 0),
                   (0, 0, 0, 0, 1, 0, 0, 0, 0), (0, 0, 0, 1, 1, 0)),
}


def replay(s, queues, backend="auto"):
    result = {}
    for name, design in designs(s, SIX, backend).items():
        x, m = np.zeros(len(queues), int), np.zeros(len(queues), int)
        mask = np.zeros(len(queues), bool)
        path, c = [], 0
        for i in range(s.ncohort):
            queue = queues[c]
            outcomes = [queue[t % len(queue)] for t in range(m[c], m[c]+3)]
            if s == REAL_BRIDGING_TRIALS["eribulin"] and c == 2 and m[c] >= 6:
                outcomes = [0, 1, 0]
            x[c] += sum(outcomes)
            m[c] += 3
            nxt = design.step(c, x, m, mask)
            row = dict(cohort=i+1, dose=c, dose_mg_m2=s.doses[c], outcomes=outcomes,
                       dlt=sum(outcomes), extended=bool(m[c] > len(queue)),
                       x=x.tolist(), m=m.tolist(), next_dose=int(nxt), eliminated=mask.tolist())
            if name == "iCFO":
                omega, g, _ = design.weights(x, m)
                post = design.posterior(x, m)
                row.update(omega_g=g, omega=omega.tolist(), mean=[p.mean for p in post],
                           borrowed_ess=[p.borrowed for p in post])
            path.append(row)
            c = int(nxt)
            if c < 0:
                break
        result[name] = dict(cohorts=path, mtd=int(design.finish(x, m, mask)["mtd"]))
    return result


def run(reps, backend="auto"):
    report = dict(backend=resolve(backend), diagnostics=None, seed=SEED, reps=reps, trials={})
    lines = []
    lines += [f"Each prospective comparison uses {reps} matched replicates. "
              "The replay assigns a hypothetical patient order consistent with "
              "[Ollier et al., Table 2](https://doi.org/10.3390/ijerph18041639). "
              "An asterisk marks cohorts that repeat a dose queue after its published "
              "sample runs out. The last transition is hypothetical. Dose indices start at zero "
              "and -1 denotes stopping or no selection.", "",
              "The eribulin target follows the [recommended dose](https://pubmed.ncbi.nlm.nih.gov/21887501/) "
              "of 1.4 mg/m². The trial reported an MTD of 2.0 mg/m². "
              "The harmonized edotecarin curve smooths the two intermediate Japanese rates and "
              "keeps the highest dose near 2/6. The primary evaluable DLT curve uses 2/9 "
              "and 3/5 at the two highest doses. Both variants use the same replay queues.", ""]
    eribulin_seed, edotecarin_seed = np.random.SeedSequence(SEED).spawn(2)
    edotecarin = REAL_BRIDGING_TRIALS["edotecarin"]
    primary = replace(edotecarin, p_true=(.03, .11, 2/9, 3/5), mtd=2)
    # trials() starts a fresh generator from the same child for both edotecarin curves.
    for drug, s, queues, seed in (
        ("eribulin", REAL_BRIDGING_TRIALS["eribulin"], QUEUES["eribulin"], eribulin_seed),
        ("edotecarin", edotecarin, QUEUES["edotecarin"], edotecarin_seed),
        ("edotecarin_primary", primary, QUEUES["edotecarin"], edotecarin_seed),
    ):
        paths = replay(s, queues, backend)
        data = summarize(trials(s, SIX, reps, seed, backend))
        report["trials"][drug] = dict(scenario=asdict(s), queues=queues,
                                      replay=paths, prospective=data)
        lines += [f"## {drug.replace('_', ' ').title()}", "", f"Doses in mg/m² {s.doses} | Assumed risks {s.p_true} "
                  f"| Target {s.doses[s.mtd]} mg/m² | Maximum N {3*s.ncohort}", ""]
        lines += table("Prospective operating characteristics", data)
        for name, path in paths.items():
            lines += [f"### {name} replay, selected index {path['mtd']}", "",
                      "| Cohort | mg/m² | DLTs | Cumulative x | Cumulative m | Next index | "
                      "Eliminated indices | Global weight | Weights | Means | Borrowed ESS |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in path["cohorts"]:
                elim = np.flatnonzero(r["eliminated"]).tolist()
                extra = "- | - | - | -"
                if "omega" in r:
                    extra = f"{r['omega_g']:.3f} | "+" | ".join(
                        str(np.round(r[k], 3).tolist()) for k in ("omega", "mean", "borrowed_ess"))
                lines.append(f"| {r['cohort']}{'*' if r['extended'] else ''} | {r['dose_mg_m2']} "
                             f"| {r['dlt']}/3 | {r['x']} | {r['m']} | {r['next_dose']} "
                             f"| {elim} | {extra} |")
            lines.append("")
    report["diagnostics"] = diagnostics((t["prospective"], reps) for t in report["trials"].values())
    return report, header("Japanese bridging trial redesigns", report)+lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/tables")
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    save(args.output_dir, "real_trial_redesign", *run(args.reps, args.backend))
