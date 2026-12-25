import json
from itertools import product
from time import perf_counter
from math import comb
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta, betainc, betaincc

from icfo import simulate_boin, simulate_cfo, simulate_iboin, simulate_icfo
from icfo.boin import boundaries, prior_probs
from icfo.cfo import CFO, margin_phi, optim_gamma, optim_log_gamma
from icfo.integrals import odds_ratio_pair, prob_int_beta, prob_int_mixture
from icfo.pava import select_mtd_cfo, pava_isotonic, select_mtd_boin, select_mtd_icfo
from icfo import ICFO, icfo_decision
from icfo.icfo import _joint_logs, pair_weights
from icfo.integrals import (prob_int_joint4, odds_ratio_joint4, log_prob_int_joint4,
                            log_odds_ratio_joint4)
from icfo._trial import simulate

ROOT = Path(__file__).resolve().parents[1]


def reference(phi, left, right):
    # Direct integration of the original three expressions. Reflect the
    # upper interval to keep small distances from 1 representable.
    def density(parts, u):
        return sum(w*u**(a-1)*(1-u)**(b-1)/beta(a, b) for w, a, b in parts)

    def cdf(parts, u):
        return sum(w*betainc(a, b, u) for w, a, b in parts)

    def survival(parts, u):
        return sum(w*betaincc(a, b, u) for w, a, b in parts)

    def flip(parts):
        return [(w, b, a) for w, a, b in parts]

    def integrate(f, end):
        return quad(lambda t: f(end*t**10)*10*end*t**9, 0, 1,
                    epsabs=1e-24, epsrel=2e-12, limit=300)[0]

    lo = integrate(lambda u: density(left, u)*survival(right, u), phi)
    hi = integrate(lambda u: density(flip(left), u)*cdf(flip(right), u), 1-phi)
    both = integrate(lambda u: density(right, u)*cdf(left, u), phi)
    return lo+hi, lo/(lo+hi), both/(lo+hi)


@pytest.mark.parametrize("a,b,c,d", [
    (2, 3, 4, 5), (.3, .7, .3, .7), (.3, 12.7, 3.3, .7),
    (3.3, .7, .3, 3.7), (12.3, .7, .3, 12.7), (24.3, .7, 24.3, .7),
    (.3, 24.7, .3, .7), (.05, .95, .05, .95)])
def test_beta_quad(a, b, c, d):
    expected = reference(.3, [(1, a, b)], [(1, c, d)])
    np.testing.assert_allclose(prob_int_beta(.3, a, b, c, d), expected, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("w,v", [(0, 1), (.5, .5), (.01, .99), (1, 0)])
def test_mixture_quad(w, v):
    left, right = (w, 1.3, 2.7, .3, .7), (v, 6.3, .7, 3.3, .7)
    expected = reference(.3, [(w, 1.3, 2.7), (1-w, .3, .7)],
                          [(v, 6.3, .7), (1-v, 3.3, .7)])
    np.testing.assert_allclose(prob_int_mixture(.3, left, right), expected, rtol=1e-10)
    _, q1, q2 = expected
    ratio = q1*q2/((1-q1)*(1-q2))
    for side, value in [("R", ratio), ("L", 1/ratio)]:
        assert odds_ratio_pair(.3, left, right, side) == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("phi", [.001, .01, .99])
def test_exchangeable_extreme_shapes(phi):
    f = betainc(phi, 1-phi, phi)
    values = prob_int_beta(phi, phi, 1-phi, phi, 1-phi)
    np.testing.assert_allclose(values, [.5, 1-(1-f)**2, f*f], atol=1e-10, rtol=0)


def test_isotonic():
    np.testing.assert_allclose(pava_isotonic([3, 1, 2, 5], [3, 1, 1, 2]), [2.4]*3+[5])
    for p, expected in [(.2, 2), (.4, 0)]:
        assert select_mtd_icfo(.3, [p]*4, [1]*4, [3, 0, 3, 3], [0, 0, 0, 1]) == expected
    assert select_mtd_boin(.3, [0], [0], [False]) == -1
    assert select_mtd_boin(.3, [0, 1], [3, 3], [True, False]) == -1


def trials():
    rng = np.random.default_rng(492)
    for _ in range(50):
        yield np.sort(rng.uniform(0, .8, 5)), rng.random((5, 24))


def identical(a, b):
    for k in ("mtd", "trajectory", "early_stop", "x", "m", "eliminated"):
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("guard", [True, False])
def test_zero_borrowing(guard):
    for p, u in trials():
        baseline = simulate(CFO(coherence_guard=guard), p, u)
        for n, options in [(0, {}), (12, dict(pi_g=0)), (12, dict(m_max=0)),
                           (12, dict(pi_l=0))]:
            result = simulate_icfo(p, [0]*5, [n]*5, U=u, coherence_guard=guard, **options)
            identical(baseline, result)
            assert not result["final_omega"].any()


def test_zero_pess():
    for p, u in trials():
        identical(simulate_boin(p, U=u), simulate_iboin(p, p, [0]*5, U=u))


def test_safety():
    design = ICFO([0]*3, [1000]*3, pi_g=1., pi_l=1., m_max=1000)
    for n in range(3, 25):
        for y in range(n+1):
            if betaincc(.3+y, .7+(n-y), .3) >= .95:
                for rule in (CFO(), design):
                    mask = np.zeros(3, bool)
                    assert rule.step(1, [0, y, 0], [0, n, 0], mask) == 0
                    assert mask.tolist() == [False, True, True]
    result = simulate_icfo([1.]*3, [0]*3, [1000]*3, rng=1)
    assert result["early_stop"] and result["mtd"] == -1 and result["m"].sum() == 3


def test_iboin_equations():
    ps = np.array([.3, .18, .42])
    expected = np.zeros(3)
    for y in range(4):
        likelihood = ps**y*(1-ps)**(3-y)
        expected += comb(3, y)*.1**y*.9**(3-y)*likelihood/likelihood.sum()
    np.testing.assert_allclose(prior_probs(.3, .1, 3), expected)
    a, b, c = expected
    e, d = boundaries(.3, 6, .1, 3)
    assert e == pytest.approx(np.log(.82/.7*(b/a)**(1/6))/np.log(.3*.82/(.18*.7)))
    assert d == pytest.approx(np.log(.7/.58*(a/c)**(1/6))/np.log(.42*.7/(.3*.58)))


@pytest.mark.parametrize("side", ["L", "R"])
def test_calibration(side):
    table = np.array([[3., 1., 6.], [2., 5., 4.]])
    def pmf(y, n, p):
        return comb(n, y)*p**y*(1-p)**(n-y)

    def margin(y, n, l, u):
        value = quad(lambda t: pmf(y, n, t), l, u)[0]/(u-l)
        assert margin_phi(y, n, l, u) == pytest.approx(value)
        return value

    h0 = np.array([[pmf(i, 1, .3)*margin(j, 2, .3, .6) for j in range(3)] for i in range(2)])
    h1 = np.array([[margin(i, 1, 0, .3)*pmf(j, 2, .3) for j in range(3)] for i in range(2)])
    a, b = (h0, h1) if side == "L" else (h1, h0)
    errors = [a[table <= t].sum()+b[table > t].sum() for t in range(1, 6)]
    expected = 0 if min(errors) > 1 else 1+np.argmin(errors)
    assert optim_gamma(1, 2, .3, side, or_table_override=table) == expected


@pytest.mark.parametrize("c,top,left,right,expected", [
    (0, 0, True, True, 0), (0, 2, True, True, 1),
    (1, 2, True, True, 1), (1, 2, False, False, 1),
    (1, 2, True, False, 0), (1, 2, False, True, 2),
    (1, 1, False, True, 1), (2, 2, True, True, 1)])
def test_votes(c, top, left, right, expected):
    rule = CFO()
    rule.vote = lambda side, *args: left if side == "L" else right
    assert rule.step(c, [0]*3, [3]*3, np.arange(3) > top) == expected


def test_matched_outcomes():
    for p, u in trials():
        for result in (simulate_boin(p, U=u), simulate_cfo(p, U=u),
                       simulate_icfo(p, [0]*5, [6]*5, U=u)):
            m = 3*np.bincount(result["trajectory"], minlength=5)
            np.testing.assert_array_equal(result["m"], m)
            np.testing.assert_array_equal(result["x"], [(u[k, :n] < p[k]).sum()
                                                        for k, n in enumerate(m)])


def test_pilot():
    with TemporaryDirectory(dir=ROOT) as folder:
        run = subprocess.run([sys.executable, "-I", "-B", "experiments/pilot_icfo.py",
                              "--reps", "20", "--output-dir", folder], cwd=ROOT,
                             check=True, capture_output=True, text=True, timeout=30)
        report = json.loads((Path(folder)/"pilot_icfo_results.json").read_text())
        assert (Path(folder)/"pilot_icfo_summary.md").read_text().strip() == run.stdout.strip()
        assert len(report["results"]) == 8 and len(report["regimes"]) == 4
        for table in report["results"].values():
            assert len(table) == 9
            assert table.keys() == report["timing"].keys()
        for row in report["results"]["S6"].values():
            assert row["PCS (%)"] == row["EarlyStop (%)"]
            assert row["PCS (%)"] + row["OverSel (%)"] == 100
            assert row["Over_Allo (%)"] == 100 and row["MTD_Allo (%)"] == 0


@pytest.mark.parametrize("weights", [[.32, .08, .08, .52], [0, 0, 0, 1], [.1, .2, .3, .4]])
def test_joint_quad(weights):
    states = [(.3, 6.7, 3.3, 3.7), (.3, 6.7, .3, .7),
              (.3, .7, 3.3, 3.7), (.3, .7, .3, .7)]

    def integrand(t, upper):
        end = .7 if upper else .3
        u = end*t**10
        total = 0.
        for w, (a, b, c, d) in zip(weights, states):
            if upper:
                a, b = b, a
            survival = betainc(d, c, u) if upper else betaincc(c, d, u)
            total += w*u**(a-1)*(1-u)**(b-1)*survival/beta(a, b)
        return total*10*end*t**9

    lo, hi = [quad(integrand, 0, 1, args=(flag,), epsabs=1e-13, epsrel=1e-13)[0]
              for flag in (False, True)]
    cross = sum(w*betainc(a, b, .3)*betaincc(c, d, .3)
                for w, (a, b, c, d) in zip(weights, states))
    z = lo+hi
    q1, q2 = lo/z, (lo-cross)/z
    np.testing.assert_allclose(prob_int_joint4(.3, states, weights), [z, q1, q2],
                               rtol=0, atol=1e-10)
    ratio = q1*q2/((1-q1)*(1-q2))
    for side, value in (("L", 1/ratio), ("R", ratio)):
        assert odds_ratio_joint4(.3, states, weights, side) == pytest.approx(value, rel=1e-10)


@pytest.mark.parametrize("mode", ["global_local", "local_only"])
@pytest.mark.parametrize("pg,pl", [(.5, .8), (1., 1.), (.3, 0.), (.1, .3)])
def test_latent_enumeration(mode, pg, pl):
    hx, hm = [0, 4, 0, 3], [12, 9, 0, 3]
    x, m = [1, 0, 2, 3], [6, 0, 3, 9]
    design = ICFO(hx, hm, pi_g=pg, pi_l=pl, borrowing_mode=mode)
    if mode == "local_only":
        pg = 1.
    omega, g, local = design.weights(x, m)

    def mass(bits):
        value = 1.
        for k, bit in enumerate(bits):
            scale = bit*min(1, 6/hm[k]) if hm[k] else 0
            a, b = .3+scale*hx[k], .7+scale*(hm[k]-hx[k])
            value *= beta(a+x[k], b+m[k]-x[k])/beta(a, b)
        return value

    on = {}
    for bits in product((0, 1), repeat=len(m)):
        prob = pg
        for bit, n in zip(bits, hm):
            p = pl if n else 0.
            prob *= p if bit else 1-p
        on[bits] = prob*mass(bits)
    off = (1-pg)*mass([0]*len(m))
    z = sum(on.values())+off
    conditional = np.array([sum(v for bits, v in on.items() if bits[k])/sum(on.values())
                            for k in range(len(m))])
    np.testing.assert_allclose(g, sum(on.values())/z, atol=1e-12, rtol=0)
    np.testing.assert_allclose(local, conditional, atol=1e-12, rtol=0)
    np.testing.assert_allclose(omega, conditional*sum(on.values())/z, atol=1e-12, rtol=0)
    for k in range(len(m)-1):
        actual = pair_weights(g, local[k], local[k+1])
        expected = [(sum(v for bits, v in on.items() if bits[k:k+2] == pair) +
                     (off if pair == (0, 0) else 0))/z for pair in product((1, 0), repeat=2)]
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        assert abs(sum(actual)-1) < 1e-12


def test_coherence():
    rng = np.random.default_rng(417)
    for hx in ([0]*3, [1000]*3, [1000, 0, 1000], [0, 1000, 0]):
        rule = ICFO(hx, [1000]*3)
        for n in range(1, 25):
            for y in range(n+1):
                m = rng.choice([0, 3, 6], 3)
                x = rng.integers(m+1)
                x[1], m[1] = y, n
                mask = np.zeros(3, bool)
                dose = rule.step(1, x, m, mask)
                if mask[1]:
                    assert dose == (-1 if mask[0] else 0)
                    continue
                if y/n >= .3:
                    assert dose <= 1
                if y/n <= .3:
                    assert dose >= 1


def test_safety_precedes_votes():
    result = icfo_decision(1, [0, 0], [3, 3], [0, 100], [0, 100],
                           pi_g=1, pi_l=1, m_max=100)
    assert result["eliminated"] == [False, True]
    assert result["next_dose"] == 0
    assert result["omega_g"] == result["omega_k"] == 1
    json.dumps(result)


def test_marginal_posteriors():
    rng = np.random.default_rng(210)
    for _ in range(200):
        hm, m = rng.integers(0, 80, (2, 5))
        hx, x = rng.integers(hm+1), rng.integers(m+1)
        cap = rng.uniform(0, 40)
        rule = ICFO(hx, hm, m_max=cap)
        omega, _, _ = rule.weights(x, m)
        for k, post in enumerate(rule.posterior(x, m)):
            w, h = omega[k], min(cap, hm[k])
            a, b = .3+x[k], .7+(m[k]-x[k])
            rate = hx[k]/hm[k] if hm[k] else 0
            aa, bb = a+h*rate, b+h*(1-rate)
            assert abs(post.mean-a/(a+b)) <= w*h/(1+m[k]+h)+1e-12
            assert post.mean == pytest.approx(w*aa/(aa+bb)+(1-w)*a/(a+b), abs=1e-12)
            assert post.tail == pytest.approx(w*betaincc(aa, bb, .3)+(1-w)*betaincc(a, b, .3), abs=1e-12)


def test_decision_latency():
    rule = ICFO([0, 1, 4, 3, 2], [6, 9, 12, 6, 3])
    rng = np.random.default_rng(161)
    m = 3*rng.integers(1, 4, (2000, 5))
    x = rng.binomial(m, .3)
    masks = np.zeros_like(m, bool)
    start = perf_counter()
    for i in range(len(m)):
        rule.step(i % 5, x[i], m[i], masks[i])
    assert (perf_counter()-start)/len(m) < .001


def test_vote_uses_joint_law(monkeypatch):
    rule = ICFO([0, 3, 1], [6, 6, 6], coherence_guard=False)
    x, m = [0, 1, 1], [3, 3, 3]
    _, g, local = rule.weights(x, m)
    calls = []

    def check(phi, states, *, log_weights, side):
        weights = np.exp(log_weights)
        k = 0 if side == "L" else 1
        a, b = local[k:k+2]
        np.testing.assert_allclose(weights, [g*a*b, g*a*(1-b), g*(1-a)*b,
                                             1-g+g*(1-a)*(1-b)], atol=1e-14, rtol=0)
        for state, bits in zip(states, product((1, 0), repeat=2)):
            expected = []
            for i, bit in enumerate(bits, k):
                h = [0, 3, 1][i]
                expected.extend([phi+x[i]+bit*h, 1-phi+m[i]-x[i]+bit*(6-h)])
            np.testing.assert_allclose(state, expected)
        calls.append(side)
        return -np.inf

    monkeypatch.setattr("icfo.icfo.log_odds_ratio_joint4", check)
    assert rule.step(1, x, m, np.zeros(3, bool)) == 1
    assert calls == ["L", "R"]


def test_joint_boundary():
    states = [(1., 2000., 1., 2000.)]
    assert odds_ratio_joint4(.3, states, [1.], "R") == np.inf
    assert odds_ratio_joint4(.3, states, [1.], "L") == 0
    for weights in ([-1., 2.], [.5], [np.nan]):
        with pytest.raises(ValueError):
            prob_int_joint4(.3, states*len(weights), weights)


def _audit_pair(rule, x, m):
    g, local = rule._posterior_weights(x, m)
    a, u = rule._shapes(0, x[0], m[0])
    b, v = rule._shapes(1, x[1], m[1])
    return rule.phi, (a+b, a+v, u+b, u+v), _joint_logs(g, *local)


def test_tiny_target_deescalation():
    phi = 2.**-55
    assert 1-phi == 1
    rule = CFO(phi)
    dist = rule.distribution(0, 1, 1)
    odds = odds_ratio_pair(phi, dist, dist, "L")
    gamma = rule.gamma("L", 0, 1, 1)
    assert odds == pytest.approx(2.3384e49, rel=.01, abs=0)
    assert gamma == pytest.approx(2.1878e-45, rel=.01, abs=0)
    assert rule.step(1, [1, 1], [1, 1], np.zeros(2, bool)) == 0
    assert icfo_decision(1, [1, 1], [1, 1], [0, 0], [0, 0], phi)["next_dose"] == 0


def test_underflowing_ordered_mass():
    rule = ICFO([1, 1], [2, 2], .5, m_max=1, pi_g=1, pi_l=1)
    phi, states, logs = _audit_pair(rule, [549, 0], [549, 559])
    assert states[0] == (550, 1, 1, 560)
    with np.errstate(all="raise"):
        odds = odds_ratio_joint4(phi, states, side="R", log_weights=logs)
    assert odds == pytest.approx(2.616720959374, rel=1e-8)
    z, q1, q2 = prob_int_joint4(phi, states, [1, 0, 0, 0])
    assert z == 0.
    np.testing.assert_allclose([q1, q2], [.629354045589, .606464598970], rtol=1e-9)


def test_rounded_borrowing_probability():
    rule = ICFO([0, 0], [6, 6], 1-2.**-52)
    args = _audit_pair(rule, [0, 0], [1, 1])
    for side, expected in (("R", 6.46688e93), ("L", 1.54634e-94)):
        odds = odds_ratio_joint4(*args[:2], side=side, log_weights=args[2])
        assert odds == pytest.approx(expected, rel=.01, abs=0)
        assert np.log(odds) == pytest.approx(log_odds_ratio_joint4(*args, side))


def test_strict_log_cdf():
    args = _audit_pair(ICFO([0, 0], [6, 6]), [0, 0], [42, 42])
    logs = log_prob_int_joint4(*args)
    assert all(np.isfinite(v) and v < 0 for v in logs)
    assert abs(logs[1]-np.log(4.16732403e-17)) < 1e-6


@pytest.mark.parametrize("tau,stop", [(.80, True), (.99, False)])
def test_elimination_threshold(tau, stop):
    rules = CFO(tau_elim=tau), ICFO([0], [6], tau_elim=tau)
    for n in range(3, 25):
        for y in range(n+1):
            masks = np.zeros((2, 1), bool)
            for rule, mask in zip(rules, masks):
                rule.step(0, [y], [n], mask)
            assert masks[0, 0] == (betaincc(.3+y, .7+(n-y), .3) >= tau)
            assert masks[0, 0] <= masks[1, 0]
    kwargs = dict(U=np.array([[.1, .2, .9]]), ncohort=1, tau_elim=tau)
    assert simulate_cfo([.5], **kwargs)["early_stop"] == stop
    assert simulate_icfo([.5], [0], [6], **kwargs)["early_stop"] == stop
    assert icfo_decision(0, [2], [3], [0], [6], tau_elim=tau)["early_stop"] == stop
    # Informative tail alone can trigger elimination.
    informative = ICFO([5], [6], pi_g=1, pi_l=1, tau_elim=tau)
    mask = np.zeros(1, bool)
    informative.step(0, [0], [3], mask)
    assert mask[0] == stop


@pytest.mark.parametrize("bad", [0, 1, np.nan, np.inf])
def test_invalid_tau(bad):
    with pytest.raises(ValueError):
        CFO(tau_elim=bad)
    with pytest.raises(ValueError):
        ICFO([0], [6], tau_elim=bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_votes(monkeypatch, bad):
    for rule, func in [(CFO(), "icfo.cfo.log_odds_ratio_pair"),
                       (ICFO([0, 0], [6, 6]), "icfo.icfo.log_odds_ratio_joint4")]:
        def step():
            return rule.step(0, [0, 0], [1, 1], np.zeros(2, bool))

        monkeypatch.setattr(rule, "log_gamma", lambda *args: bad)
        if np.isnan(bad):
            with pytest.raises(FloatingPointError):
                step()
        else:
            assert step() == 0
        monkeypatch.setattr(rule, "log_gamma", lambda *args: 0.)
        monkeypatch.setattr(func, lambda *args, **kwargs: bad)
        if np.isnan(bad):
            with pytest.raises(FloatingPointError):
                step()
        else:
            # Use a fresh pair to avoid the cached CFO vote.
            assert rule.step(0, [0, 0], [2, 1], np.zeros(2, bool)) == 1


def test_zero_history_pair_exact_tie():
    rule = ICFO([1, 0, 0], [6, 0, 0])
    x, m = [3, 1, 1], [12, 6, 3]
    g, local = rule._posterior_weights(x, m)
    assert _joint_logs(g, *local[1:]) == (-np.inf, -np.inf, -np.inf, 0.)
    assert rule.step(2, x, m, np.zeros(3, bool)) == CFO().step(2, x, m, np.zeros(3, bool)) == 2


def test_tiny_target_right_threshold():
    args = (2, 1, 2.**-55, "R")
    expected = .027555981521518
    assert optim_gamma(*args) == pytest.approx(expected, rel=1e-12, abs=0)
    assert optim_log_gamma(*args) == pytest.approx(np.log(expected), abs=1e-12)


def test_full_borrowing_overflow_vote():
    rule = ICFO([0, 0], [1000, 1000], m_max=1000, pi_g=1, pi_l=1)
    x, m = [0, 0], [3, 0]
    phi, states, logs = _audit_pair(rule, x, m)
    assert log_odds_ratio_joint4(phi, states, logs, "R") == pytest.approx(1086.425, abs=.001)
    assert odds_ratio_pair(phi, states[0][:2], states[0][2:], "R") == np.inf
    assert odds_ratio_joint4(phi, states, side="R", log_weights=logs) == np.inf
    assert rule.step(0, x, m, np.zeros(2, bool)) == 1


def test_marginal_tail_rounded_weight():
    rule = ICFO([0, 0], [6, 6], 1-2.**-52)
    for post in rule.posterior([0, 0], [1, 1]):
        assert post.tail == pytest.approx(1.43802769e-32, rel=1e-8, abs=0)


def test_strict_underflow_identical_beta():
    phi = 2.**-55
    with np.errstate(all="raise"):
        z, q1, q2 = prob_int_beta(phi, phi, 1001, phi, 1001)
    assert z == pytest.approx(.5, abs=1e-11)
    assert 0 <= q2 <= q1 <= 1


def test_ma1_inactive_dose_crosses_cutoff():
    from icfo import _c_backend as native

    for backend in (["python", "c"] if native.is_available() else ["python"]):
        d = ICFO([0, 5], [6, 6], phi=.30, m_max=6, pi_g=.5, pi_l=.8,
                 tau_elim=.95, backend=backend)
        x, m, mask = np.zeros(2, int), np.zeros(2, int), np.zeros(2, bool)
        c = 0
        for i, (dose, y, nxt) in enumerate([(0, 1, 0), (0, 0, 1), (1, 2, 0),
                                             (0, 0, 0), (0, 0, 0)], 1):
            assert c == dose
            x[c] += y
            m[c] += 3
            if i == 3:
                assert d.posterior(x, m)[1].tail < .95
            if i == 4:
                assert d.posterior(x, m)[1].tail == pytest.approx(.9520, abs=5e-5)
            c = d.step(c, x, m, mask)
            assert c == nxt
            assert mask.tolist() == [False, i >= 4]


@pytest.mark.parametrize("guard", [False, True])
def test_ma1_lower_dose_and_independent_final_screen(guard):
    d = ICFO([0]*4, [0]*4, safety_guard=guard)
    mask = np.zeros(4, bool)
    assert d.step(3, [0, 3, 3, 0], [3]*4, mask) == 0
    assert mask.tolist() == [False, True, True, True]
    mask[:] = False
    assert d.finish([3, 0, 0, 0], [3]*4, mask)["mtd"] == -1
    assert not mask.any()
    assert d.step(2, [3, 0, 0, 0], [3]*4, mask) == -1
    assert mask.all()


CFO_CASES = json.loads((ROOT / "tests/cfo_cases.json").read_text())


@pytest.mark.parametrize("action,c,x,m,nxt,expected", CFO_CASES["next"])
def test_cfo_next_cohort(action, c, x, m, nxt, expected):
    from icfo import _c_backend as native
    for backend in (["python", "c"] if native.is_available() else ["python"]):
        mask = np.zeros(len(m), bool)
        assert CFO(.3, backend=backend).step(c, x, m, mask) == nxt, action
        assert mask.tolist() == expected


@pytest.mark.parametrize("phi,x,m,expected", CFO_CASES["mtd"])
def test_shiny_cfo_mtd(phi, x, m, expected):
    from icfo import _c_backend as native
    mask = np.zeros(len(m), bool)
    assert select_mtd_cfo(phi, x, m) == expected
    assert CFO(phi).finish(x, m, mask)["mtd"] == expected
    for options in (dict(m_max=0), dict(mtd_mode="current_pava")):
        assert ICFO(x, m, phi, **options).finish(x, m, mask)["mtd"] == expected
    if native.is_available():
        assert native.select_mtd_cfo(phi, x, m) == expected
        assert native.select_mtd_boin(phi, x, m, mask) == select_mtd_boin(phi, x, m, mask)
    if phi == .2:
        assert select_mtd_boin(phi, x, m, mask) == 0
    assert not mask.any()


def test_cfo_final_screen_and_cutoff():
    from icfo import _c_backend as native
    for select in [select_mtd_cfo] + ([native.select_mtd_cfo] if native.is_available() else []):
        assert select(.3, [3, 0], [3, 3]) == -1
        assert select(.3, [0, 3, 1], [3, 3, 3]) == 0
        assert select(.3, [0, 1], [3, 3], [False, True]) == 0
        assert select(.3, [2], [3], tau_elim=.8) == -1
        assert select(.3, [2], [3], tau_elim=.99) == 0


@pytest.mark.parametrize("pi_g", [.5, 1e-8, 0.])
def test_r1_f2_eliminated_history_continuity(pi_g):
    design = ICFO([0, 0, 0, 2], [0, 0, 0, 6], pi_g=pi_g)
    x, m = [1, 0, 3, 3], [6, 3, 6, 3]
    eliminated = [False, False, False, True]
    assert design.finish(x, m, eliminated)["mtd"] == select_mtd_cfo(.3, x, m, eliminated) == 2
