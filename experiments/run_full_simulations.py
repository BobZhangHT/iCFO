"""Run the Milestone 3 ADEMP experiments from a source checkout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from _ademp import (ABLATIONS, I3, MAIN, OPTIONS, ROOT, SEED, SENSITIVITY, SIX,
                    combine, designs, diagnostics, header, save, summarize, table, trials)
from icfo import BLRM, _c_backend as native
from icfo._trial import simulate_batch
from icfo.cfo import CFO, current_tail, optim_log_gamma, _hypotheses
from icfo.icfo import _weight
from icfo.integrals import _grid, _log_masses, _nodes
from icfo.scenarios import (FIXED_SCENARIOS_12 as FIXED, PHI20_SCENARIOS, RANDOM_REGIMES,
                            REGIMES, generate_random_bridging_scenarios)


def job(task):
    section, label, s, reps, seed, backend = task
    if section == "random":
        curves, per_curve = reps
        inputs = generate_random_bridging_scenarios(curves, label, rng=seed)
        rows = [trials(curve, MAIN, per_curve, stream, backend)
                for curve, stream in zip(inputs, seed.spawn(curves))]
        return {section: summarize({k: np.stack([r[k] for r in rows]) for k in MAIN}, True)}
    if section == "ablation":
        rows = trials(s, OPTIONS, reps, seed, backend)
        return {section: summarize({k: rows[k] for k in configs})
                for section, configs in (("ablation", ABLATIONS), ("sensitivity", SENSITIVITY))}
    return {section: summarize(trials(s, MAIN if section == "fixed" else SIX, reps, seed, backend))}


def tasks(args):
    for label, s in FIXED.items():
        yield "fixed", label, s, args.fixed_reps
        yield "ablation", label, s, args.ablation_reps
    for label in ("S1", "S5", "S6", "S9"):
        for n in (18, 24, 30):
            yield "sample_size", f"{label} N={n}", replace(FIXED[label], ncohort=n//3), args.grid_reps
    for label, s in PHI20_SCENARIOS.items():
        yield "target_rate", label, s, args.grid_reps
    for regime in RANDOM_REGIMES:
        yield "random", regime, None, (args.random_curves, args.random_trials_per_curve)


def benchmark(count, n_mcmc, seed, quick, backend="auto"):
    rng = np.random.default_rng(seed)
    s = FIXED["S1"]
    bank = designs(s, dict.fromkeys((*MAIN, *ABLATIONS)), backend)
    model = bank["rMAP-BLRM"]
    refined = BLRM(s.hist_x, s.hist_m, resolution=2, backend=backend)
    states = []
    while len(states) < count:
        c = 0
        x, m, mask = np.zeros(5, int), np.zeros(5, int), np.zeros(5, bool)
        for _ in range(8):
            x[c] += rng.binomial(3, s.p_true[c])
            m[c] += 3
            states.append((c, x.copy(), m.copy(), mask.copy()))
            c = bank["iCFO"].step(c, x, m, mask)
            if c < 0 or len(states) == count:
                break

    def stats(ms):
        return dict(decisions=len(ms), mean_ms=np.mean(ms), median_ms=np.median(ms),
                    p95_ms=np.percentile(ms, 95))

    timings, batches = {}, {}
    indices = rng.choice(count, n_mcmc, replace=False)
    seeds = rng.integers(2**32, size=count)
    uniforms = rng.random((20 if quick else 1000, len(s.p_true), 3*s.ncohort))

    def record(label, mode, values):
        row = timings.setdefault(label, {})
        row[mode] = values
        # Retain the original flat fields for consumers of the selected backend.
        if mode == native.resolve(backend):
            row.update(values)
        if mode == "c":
            row["speedup_x"] = row["python"]["mean_ms"]/values["mean_ms"]

    modes = ("python", "c") if native.resolve(backend) == "c" else ("python",)
    for mode in modes:
        for label, key in (("CFO", "CFO"), ("BOIN", "BOIN"), ("iBOIN", I3),
                           ("iCFO cold", "iCFO"), ("iCFO warm", "iCFO"),
                           ("rMAP-BLRM (2D quad)", "rMAP-BLRM")):
            design = bank[key]
            times = []
            if key != "iCFO":
                # Warm both implementations on the same states before timing.
                for c, x, m, mask in states:
                    design.step(c, x, m, mask.copy(), backend=mode)
            for c, x, m, mask in states:
                if label == "iCFO cold":
                    native.clear_c_cache()
                    for func in (design._evidence, _weight, current_tail, CFO.vote, _log_masses,
                                 _nodes, _grid, optim_log_gamma, _hypotheses):
                        func.cache_clear()
                elif label == "iCFO warm":
                    design.step(c, x, m, mask.copy(), backend=mode)
                eliminated = mask.copy()
                start = perf_counter_ns()
                design.step(c, x, m, eliminated, backend=mode)
                times.append((perf_counter_ns()-start)/1e6)
            record(label, mode, stats(times))

        times, rates = [], []
        errors = {k: 0. for k in ("mean", "safety_tail", "overdose_prob", "w_hist")}
        grid_errors = errors.copy()
        draws, burn = (20, 10) if quick else (4000, 1000)
        for i in indices:
            c, x, m, mask = states[i]
            post = model.posterior(x, m, backend=mode)
            check = refined.posterior(x, m, backend=mode)
            start = perf_counter_ns()
            sample = model.mcmc_posterior(x, m, draws, burn, rng=int(seeds[i]), backend=mode)
            model._decision(c, m, mask.copy(), sample)
            times.append((perf_counter_ns()-start)/1e6)
            rates.append(sample["accept_rate"])
            for k in errors:
                errors[k] = max(errors[k], np.max(abs(post[k]-sample[k])))
                grid_errors[k] = max(grid_errors[k], np.max(abs(post[k]-check[k])))
        record("rMAP-BLRM (MCMC)", mode, dict(**stats(times), chains=2, draws=draws, burn_in=burn,
                                          accept_rate=np.mean(rates), max_abs_error=errors,
                                          refined_grid_max_abs_error=grid_errors))

    for name, design in bank.items():
        row = batches[name] = dict(trials=len(uniforms))
        for mode in modes:
            simulate_batch(design, s.p_true, uniforms, backend=mode)
            start = perf_counter_ns()
            results = simulate_batch(design, s.p_true, uniforms, backend=mode)
            row[mode+"_ms"] = (perf_counter_ns()-start)/1e6
            if mode == "python":
                reference = results
            else:
                row["speedup_x"] = row["python_ms"]/row["c_ms"]
                for r, ref in zip(results, reference, strict=True):
                    for k in ("trajectory", "x", "m", "eliminated", "early_stop", "mtd"):
                        if not np.array_equal(r[k], ref[k]):
                            raise AssertionError(f"S1 batch mismatch for {name}, {k}")
    return timings, batches


def run(args):
    jobs = list(tasks(args))
    streams = np.random.SeedSequence(SEED).spawn(len(jobs)+1)
    report = dict(backend=native.resolve(args.backend), compiler=native.compiler_info(), diagnostics=None, seed=SEED,
                  settings={k: v for k, v in vars(args).items() if k != "output_dir"},
                  scenarios={k: asdict(v) for k, v in (FIXED | PHI20_SCENARIOS).items()})
    cells = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        work = [(*t, seed, report["backend"]) for t, seed in zip(jobs, streams)]
        for task, output in zip(jobs, pool.map(job, work)):
            for section, data in output.items():
                report.setdefault(section, {})[task[1]] = data
                cells.append((data, int(np.prod(task[3]))))
    report["diagnostics"] = diagnostics(cells)
    for section in ("fixed", "ablation", "sensitivity"):
        key = "regimes" if section == "fixed" else section+"_regimes"
        report[key] = {label: combine([report[section][s] for s in names])
                       for label, names in REGIMES.items()}
    report["timing"], report["batch_timing"] = benchmark(50 if args.quick else 2000, 20 if args.quick else 100,
                                 streams[-1], args.quick, args.backend)
    from supplementary import run as supplementary_runs
    report["supplementary"] = supplementary_runs(args.fixed_reps, args.grid_reps, args.backend)
    return report


def markdown(report):
    lines = header("iCFO simulation study", report)
    a = report["settings"]
    if a["quick"]:
        lines += ["**Smoke run.** Short chains check execution only.", ""]
    lines += [f"Each fixed scenario uses {a['fixed_reps']} trials. Ablations and prior settings "
              f"use {a['ablation_reps']} trials per scenario. Each grid cell uses {a['grid_reps']}. "
              f"Each random regime uses {a['random_curves']} independent curves with "
              f"{a['random_trials_per_curve']} trials per curve. Random curve errors account for "
              "clustering within curves. Fixed regimes weight independent scenarios equally.", "",
              "## Wall time per decision", "",
              "Both backends use matched S1 states and warmed caches except for cold iCFO. "
              "Cold iCFO clears the integral, threshold "
              "and evidence caches before each decision. Warm iCFO repeats each state. Speedup divides Python time by C11 time.", "",
              "| Method | Backend | Decisions | Mean ms | Median ms | p95 ms | Speedup |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, row in report["timing"].items():
        for mode in ("python", "c"):
            if mode in row:
                t = row[mode]
                speed = f"{row['speedup_x']:.3f}x" if mode == "c" else "-"
                lines.append(f"| {name} | {mode} | {t['decisions']} | {t['mean_ms']:.5f} | "
                             f"{t['median_ms']:.5f} | {t['p95_ms']:.5f} | {speed} |")
    lines += ["", "## S1 batch wall time", "",
              "Each backend runs the same batch once before timing. Times include trial output conversion.", "",
              "| Method | Trials | Python ms | C11 ms | Speedup |", "|---|---:|---:|---:|---:|"]
    for name, row in report["batch_timing"].items():
        native_time = f"{row['c_ms']:.3f} | {row['speedup_x']:.2f}x" if "c_ms" in row else "- | -"
        lines.append(f"| {name} | {row['trials']} | {row['python_ms']:.3f} | {native_time} |")
    t = report["timing"]["rMAP-BLRM (MCMC)"]
    lines += ["", "## MCMC checks ("+report["backend"]+")", "", f"Each of two chains retains {t['draws']} draws after {t['burn_in']} "
              f"burn-in iterations. Mean acceptance was {t['accept_rate']:.3f}.", "",
              "| Maximum absolute difference | MCMC vs grid | Finer grid vs grid |", "|---|---:|---:|"]
    for k, v in t["max_abs_error"].items():
        lines.append(f"| {k} | {v:.6g} | {t['refined_grid_max_abs_error'][k]:.6g} |")
    for key in ("regimes", "fixed", "random", "ablation_regimes", "ablation",
                "sensitivity_regimes", "sensitivity", "sample_size", "target_rate"):
        lines += ["", "## "+key.replace("_", " ").title(), ""]
        for label, data in report[key].items():
            lines += table(label, data)
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/tables")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    for arg, default in (("fixed-reps", 5000), ("ablation-reps", 2000), ("grid-reps", 2000),
                         ("random-curves", 1000), ("random-trials-per-curve", 5)):
        parser.add_argument("--"+arg, type=int, default=default)
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    args = parser.parse_args()
    if args.quick:
        args.fixed_reps = args.ablation_reps = args.grid_reps = 50
        args.random_curves, args.random_trials_per_curve = 30, 2
    if any(v < 1 for v in vars(args).values() if type(v) is int):
        parser.error("Counts must be positive")
    result = run(args)
    save(args.output_dir, "full_sim_results", result, markdown(result), "full_sim_summary")
