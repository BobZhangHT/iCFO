"""Milestone 3 comparators, simulation invariants and CLI acceptance checks."""
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.special import expit, logit, ndtr

from icfo import (BLRM, iboin_robust_pess, simulate_blrm, simulate_iboin,
                  simulate_iboin_r)
from icfo.scenarios import (FIXED_SCENARIOS_12, PHI20_SCENARIOS, REAL_BRIDGING_TRIALS,
                            REGIMES, generate_random_bridging_scenarios)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("q, expected", [
    ([.12, .30, .4, .5, .6], [3]*5),
    ([.12, .20, .3, .5, .6], [3, 3, 3, 0, 0]),
    ([.1, .3, .4, .5], [3, 3, 0, 0]),
    ([.1, .2, .25, .35, .5], [3, 3, 3, 0, 0]),
    ([.1, .2, .4, .5, .6], [3]*5),
])
def test_robust_rule(q, expected):
    pess = np.full(len(q), 3)
    np.testing.assert_array_equal(iboin_robust_pess(q, pess), expected)
    assert np.all(pess == 3)
    assert not iboin_robust_pess(q, pess*0).any()
    a = simulate_iboin_r(q, q, pess, rng=1)
    b = simulate_iboin(q, q, expected, rng=1)
    assert (a["trajectory"], a["mtd"]) == (b["trajectory"], b["mtd"])


@pytest.mark.parametrize("pess", [[-1], [.5], [0, 0]])
def test_invalid_pess(pess):
    with pytest.raises(ValueError):
        iboin_robust_pess([.3], pess)


def test_vague_and_reference_dose():
    zero = [0]*3
    model = BLRM(zero, zero, doses=[1, 2, 4])
    np.testing.assert_allclose(model.z, [-np.log(2), 0., np.log(2)])
    p = model.posterior(zero, zero)
    assert p["w_hist"] == 0
    assert p["safety_tail"][1] == pytest.approx(.5, abs=1e-6)
    assert p["overdose_prob"][1] == pytest.approx(ndtr((logit(.3)-logit(.40))/1.5), abs=1e-6)
    other = BLRM([1]*3, [6]*3, w0=0, doses=[1, 2, 4])
    for k, v in other.posterior(zero, zero).items():
        np.testing.assert_allclose(p[k], v)


@pytest.mark.parametrize("hist", [[0]*5, [6]*5, [0, 0, 0, 6, 6], [6, 6, 0, 0, 0]])
def test_laplace(hist):
    b = BLRM(np.multiply(hist, 2), [12]*5)
    a, t = b.mu_h
    v = np.exp(t)*b.z
    p = expit(a+v)
    score = 6*p-hist
    np.testing.assert_allclose([score.sum()+(a-logit(.3))/4, score@v+t], 0, atol=1e-6)
    assert np.linalg.eigvalsh(b.cov_h).min() > 0
    w = 6*p*(1-p)
    np.testing.assert_allclose(np.linalg.inv(b.cov_h),
                               [[.25+w.sum(), w@v], [w@v, 1+w@(v*v)+score@v]])
    for x in (0, 24):
        post = b.posterior([x]*5, [24]*5)
        for value in post.values():
            assert np.all((0 <= value) & (value <= 1))


def test_quadrature_against_long_chains_and_finer_grid():
    s = FIXED_SCENARIOS_12["S1"]
    b = BLRM(s.hist_x, s.hist_m)
    x, m = [0, 1, 2, 0, 0], [3, 6, 6, 0, 0]
    post = b.posterior(x, m)
    mc = b.mcmc_posterior(x, m, n_draws=30000, rng=20261225)
    fine = BLRM(s.hist_x, s.hist_m, resolution=2).posterior(x, m)
    assert 0 < mc["accept_rate"] < 1 and mc["elapsed_ms"] > 0
    for k in post:
        assert np.max(abs(post[k]-mc[k])) < .015
        assert np.max(abs(post[k]-fine[k])) < 1e-4


def test_blrm_decisions():
    zero = [0]*5
    result = simulate_blrm([1]*5, zero, zero, rng=2)
    assert result["early_stop"] and result["mtd"] == -1 and result["eliminated"].all()
    result = simulate_blrm(zero, zero, zero, rng=2, ewoc_prob=1.)
    assert max(np.diff(result["trajectory"])) <= 1
    b = BLRM(zero, zero)
    mask = np.zeros(5, bool)
    post = dict(mean=np.array([.15, .2, .3, .45, .6]), safety_tail=np.zeros(5),
                overdose_prob=np.ones(5))
    assert b._decision(0, [3]*5, mask, post) == 0
    assert b._decision(2, [3]*5, mask, post) == 1
    post["overdose_prob"][:] = .25
    assert b._decision(0, [3]*5, mask, post) == 1
    post["safety_tail"][2] = .95
    assert b._decision(2, [3]*5, mask, post) == 1
    assert mask.tolist() == [False, False, True, True, True]
    post["safety_tail"][0] = .95
    assert b._decision(1, [3]*5, mask, post) == -1 and mask.all()
    mask[:] = False
    assert BLRM(zero, zero, ewoc_prob=0).finish(zero, [3, 0, 0, 0, 0], mask)["mtd"] == 0


def test_inputs():
    assert tuple(FIXED_SCENARIOS_12) == REGIMES["Overall"]
    for cases, phi, targets in ((FIXED_SCENARIOS_12, .30, [2, 3, 1, 2, 1, 1, 0, -1, 3, 3, 1, 2]),
                                (PHI20_SCENARIOS, .20, [2, 1, -1, 3])):
        assert [s.mtd for s in cases.values()] == targets
        for s in cases.values():
            assert s.phi == phi and s.ncohort == 8
            assert np.all(np.diff(s.p_true) > 0)
            np.testing.assert_array_equal(s.hist_x, np.round(np.multiply(s.hist_m, s.p_hist)))
            with pytest.raises(FrozenInstanceError):
                s.mtd = 0
    assert REAL_BRIDGING_TRIALS["eribulin"].hist_m == (0, 3, 0, 7)
    assert REAL_BRIDGING_TRIALS["edotecarin"].p_true == (.03, .11, .14, .33)


@pytest.mark.parametrize("regime", ["concordant", "upward_shift", "downward_shift"])
def test_curve_generator(regime):
    curves = list(generate_random_bridging_scenarios(200, regime, rng=12))
    assert curves == list(generate_random_bridging_scenarios(200, regime, rng=12))
    for s in curves:
        p, q = np.array(s.p_true), np.array(s.p_hist)
        assert np.all(np.diff(p) > 0) and np.all(np.diff(q) > 0)
        assert np.argmin(abs(q-s.phi)) == np.argmax(s.hist_m) == s.mtd_hist
        assert np.argmin(abs(p-s.phi)) == s.mtd
        assert np.all(np.array(s.hist_x) <= s.hist_m)
        if regime == "upward_shift":
            assert s.mtd <= 2 and s.mtd_hist-s.mtd in (1, 2)
            assert np.all(q < p) and np.all(q[p >= .04] <= p[p >= .04]-.03+1e-12)
        elif regime == "downward_shift":
            assert s.mtd >= 2 and s.mtd-s.mtd_hist in (1, 2)
            assert np.all(q > p)
        else:
            np.testing.assert_array_equal(p, q)


def execute(tmp_path, script, args, stem, summary):
    subprocess.run([sys.executable, str(ROOT/"experiments"/script), *args,
                    "--output-dir", str(tmp_path)], check=True, cwd=tmp_path)
    report = json.loads((tmp_path/stem).read_text(encoding="utf-8"))
    assert report["diagnostics"] == {"failures": 0, "non_finite": 0}
    assert (tmp_path/summary).stat().st_size > 1000
    return report


def test_full_cli():
    with TemporaryDirectory() as folder:
        r = execute(Path(folder), "run_full_simulations.py", ["--quick", "--workers", "2"],
                    "full_sim_results.json", "full_sim_summary.md")
    assert len(r["fixed"]) == 12 and len(r["random"]) == 3
    assert len(r["sample_size"]) == 12 and len(r["target_rate"]) == 4
    assert len(r["sensitivity"]["S1"]["methods"]) == 6
    assert set(r["ablation"]["S1"]["methods"]) == {
        "iCFO", "iCFO-Local", "iCFO-Global", "iCFO-NoCoh",
        "iCFO-BorrowOnlySafety", "iCFO-CurrPAVA"}
    extra = r["supplementary"]
    assert set(extra["iboin_pess2"]["fixed"]) == set(r["fixed"])
    ewoc = extra["rmap_strict_ewoc"]
    assert set(ewoc["strict"]) == {"S8", "P3"}
    for label, cell in r["fixed"].items():
        assert ewoc["default"][label]["methods"]["rMAP-BLRM (default)"] == cell["methods"]["rMAP-BLRM"]
    assert len(r["fixed"]["S8"]["methods"]) == 7
    for row in r["fixed"]["S8"]["methods"].values():
        assert row["Risk_Over50 (%)"] == dict(mean=100., mcse=0., n=50)
    for case in r["fixed"].values():
        assert len(case["contrasts"]) == 4
        for k, v in case["contrasts"]["iCFO - CFO"].items():
            assert v["mcse"] >= 0
            assert v["mean"] == pytest.approx(case["methods"]["iCFO"][k]["mean"]
                                               -case["methods"]["CFO"][k]["mean"])
    for row in r["timing"].values():
        assert row["mean_ms"] > 0 and row["p95_ms"] >= row["median_ms"]


def test_redesign_cli():
    with TemporaryDirectory() as folder:
        r = execute(Path(folder), "real_trial_redesign.py", ["--reps", "30"],
                    "real_trial_redesign.json", "real_trial_redesign.md")
    primary = r["trials"]["edotecarin_primary"]
    assert primary["scenario"]["mtd"] == 2
    assert primary["scenario"]["p_true"] == [.03, .11, 2/9, 3/5]
    assert len(primary["prospective"]["methods"]) == 6
    for drug, s in REAL_BRIDGING_TRIALS.items():
        data = r["trials"][drug]
        assert tuple(map(sum, data["queues"])) == s.obs_x
        assert tuple(map(len, data["queues"])) == s.obs_m
        assert len(data["replay"]) == len(data["prospective"]["methods"]) == 6
        for name, path in data["replay"].items():
            c = 0
            for i, row in enumerate(path["cohorts"], 1):
                assert row["dose"] == c and sum(row["m"]) == 3*i
                assert row["extended"] == (row["m"][c] > s.obs_m[c])
                c = row["next_dose"]
                if name == "iCFO":
                    np.testing.assert_allclose(row["borrowed_ess"],
                                               row["omega"]*np.minimum(s.hist_m, 6))


def test_paired_and_cluster_errors(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"experiments"))
    from _ademp import METRICS, combine, diagnostics, summarize

    # Identical random fluctuations cancel in the paired differences.
    sample = np.zeros((4, len(METRICS)))
    sample[:, 0] = [0, 0, 100, 100]
    rows = {"iCFO": sample, "CFO": sample.copy()}
    cell = summarize(rows)
    assert cell["contrasts"]["iCFO - CFO"]["PCS (%)"]["mcse"] == 0
    error = cell["methods"]["iCFO"]["PCS (%)"]["mcse"]
    assert error == pytest.approx(50/np.sqrt(3))
    pooled = combine([cell, cell])
    assert pooled["methods"]["iCFO"]["PCS (%)"]["mcse"] == pytest.approx(error/np.sqrt(2))
    curves = summarize({"iCFO": sample.reshape(2, 2, -1)}, clustered=True)
    assert curves["methods"]["iCFO"]["PCS (%)"]["mcse"] == pytest.approx(50)
    with pytest.raises(ArithmeticError):
        diagnostics([(cell, 5)])
    cell["methods"]["CFO"]["Avg_N"]["mean"] = np.inf
    with pytest.raises(ArithmeticError):
        diagnostics([(cell, 4)])
