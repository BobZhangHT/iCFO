"""Matched PESS=2 and terminal EWOC sensitivity runs."""
import json
from types import SimpleNamespace

import numpy as np

from _ademp import ROOT, SEED, combine, diagnostics, metrics, summarize
from icfo import BLRM
from icfo._trial import simulate, simulate_batch
from icfo.boin import BOIN
from icfo.scenarios import REGIMES


class _TrackedBLRM(BLRM):
    """Observe the default decision path without changing its allocations."""

    def __init__(self, scenario, backend):
        super().__init__(scenario.hist_x, scenario.hist_m, scenario.phi,
                         doses=scenario.doses, backend=backend)
        self.cache = {}
        self.fallbacks = []

    def step(self, c, x, m, eliminated):
        key = (tuple(x), tuple(m))
        if key not in self.cache:
            self.cache[key] = self.posterior(x, m)
        self.post = self.cache[key]
        self.fallbacks.append(False)
        return self._decision(c, m, eliminated, self.post)

    def _select(self, post, eligible, fallback):
        k = super()._select(post, eligible, fallback)
        if not fallback:
            self.fallbacks[-1] = k < 0
        return k

    def finish(self, x, m, eliminated, backend=None):
        # The last step already evaluated the posterior after the final cohort.
        eligible = ~eliminated & (m > 0)
        default = self._select(self.post, eligible, True)
        strict = super()._select(self.post, eligible, False)
        violation = default >= 0 and self.post["overdose_prob"][default] > self.ewoc_prob
        if strict != (-1 if violation else default):
            raise AssertionError("Inconsistent terminal EWOC selection")
        # The final step cannot allocate another cohort.
        count = sum(self.fallbacks[:-1])
        self.fallbacks.clear()
        return dict(mtd=default, strict=strict, fallbacks=count,
                    violation=bool(violation), final_w_hist=self.post["w_hist"])


def _cell(name, results, target):
    rows = np.array([metrics(r, target) for r in results], dtype=float)
    cell = summarize({name: rows})
    diagnostics([(cell, len(rows))])
    return cell


def _rate(events, total):
    return dict(events=events, n=total, percent=100*events/total if total else None)


def _rates(results):
    interim = sum(len(r["trajectory"])-1 for r in results)
    fallback = sum(r["fallbacks"] for r in results)
    selected = sum(r["mtd"] >= 0 for r in results)
    violations = sum(r["violation"] for r in results)
    return dict(interim_fallback=_rate(fallback, interim),
                any_interim_fallback=_rate(sum(r["fallbacks"] > 0 for r in results), len(results)),
                terminal_violation=_rate(violations, len(results)),
                terminal_violation_given_selection=_rate(violations, selected))


def run(fixed_reps=5000, grid_reps=2000, backend="auto"):
    from run_full_simulations import tasks

    # Spawn before filtering so skipped jobs still occupy their original slots.
    args = SimpleNamespace(fixed_reps=fixed_reps, grid_reps=grid_reps,
                           ablation_reps=0, random_curves=0, random_trials_per_curve=0)
    jobs = list(tasks(args))
    streams = np.random.SeedSequence(SEED).spawn(len(jobs)+1)
    fixed, strict, rates, default = {}, {}, {}, {}
    for (section, label, s, reps), stream in zip(jobs, streams):
        if section != "fixed" and (section, label) != ("target_rate", "P3"):
            continue
        u = np.random.default_rng(stream).random((reps, len(s.hist_m), 3*s.ncohort))
        if section == "fixed":
            m = np.asarray(s.hist_m)
            q = (np.asarray(s.hist_x)+s.phi)/(m+1)
            design = BOIN(s.phi, q, np.minimum(m, 2), backend=backend)
            fixed[label] = _cell("iBOIN(PESS=2)",
                                 simulate_batch(design, s.p_true, u, s.ncohort), s.mtd)
        model = _TrackedBLRM(s, backend)
        results = [simulate(model, s.p_true, trial, s.ncohort) for trial in u]
        default[label] = _cell("rMAP-BLRM (default)", results, s.mtd)
        rates[label] = _rates(results)
        if label in ("S8", "P3"):
            strict[label] = _cell("rMAP-BLRM (strict EWOC)",
                                  [dict(r, mtd=r["strict"]) for r in results], s.mtd)

    regimes = {name: combine([fixed[k] for k in labels]) for name, labels in REGIMES.items()}
    return dict(iboin_pess2=dict(fixed=fixed, regimes=regimes),
                rmap_strict_ewoc=dict(ewoc_prob=model.ewoc_prob, strict=strict,
                                      default=default, default_rates=rates))


if __name__ == "__main__":
    path = ROOT/"results/tables/supplementary_tmp.json"
    path.write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(path)
