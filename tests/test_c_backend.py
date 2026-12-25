"""Native ABI, deterministic matched-trial parity and simulation speed."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from scipy import special

from icfo import BLRM, ICFO, _c_backend as c, integrals, pava
from icfo._trial import simulate_batch
from icfo.scenarios import FIXED_SCENARIOS_12 as FIXED


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


def test_available():
    assert c.is_available() is True
    assert c.compiler_info()
    c.clear_c_cache()


@pytest.mark.parametrize("phi", [.01, .20, .30, .95])
def test_integrals(phi):
    states = [(.3, .7, 3.3, 6.7), (.01, .99, .01, .99),
              (550, 1, 1, 560), (1, 2000, 1, 2000), (1e-6, 2, 1e-6, 3)]
    for a, b, d, e in states:
        close(c.betaln(a, b), special.betaln(a, b))
        for t in (0, phi, 1):
            close(c.betainc(a, b, t), special.betainc(a, b, t))
            close(c.betaincc(a, b, t), special.betaincc(a, b, t))
        args = phi, a, b, d, e
        close(c.log_masses(*args), integrals._log_masses(*args))
    for side in "LR":
        args = phi, states[:4], np.log([.1, .2, .3, .4]), side
        close(c.log_odds_ratio_joint4(*args), integrals.log_odds_ratio_joint4(*args))


def test_pava_selection():
    rng = np.random.default_rng(613)
    for _ in range(100):
        m = 3*rng.integers(0, 10, 8)
        x = rng.binomial(m, .3)
        mask = np.arange(8) >= rng.integers(9)
        v, w = rng.random(8), m+.1
        close(c.pava_isotonic(v, w), pava.pava_isotonic(v, w))
        for func, args in (("select_mtd_icfo", (.3, v, w, m, mask)),
                           ("select_mtd_boin", (.3, x, m, mask))):
            assert getattr(c, func)(*args) == getattr(pava, func)(*args)


def test_posteriors():
    s = FIXED["S1"]
    b = BLRM(s.hist_x, s.hist_m)
    d = ICFO(s.hist_x, s.hist_m)
    x, m = [0, 1, 2, 0, 0], [3, 6, 6, 0, 0]
    for y, n in [(x, m), ([0]*5, [0]*5), ([0, 0, 3, 5, 6], [6]*5)]:
        close(d.posterior(y, n, "c"), d.posterior(y, n, "python"))
        post = b.posterior(y, n, "python")
        for key, value in b.posterior(y, n, "c").items():
            close(value, post[key])
    mc = c.blrm_mcmc_posterior_c(b, x, m, n_draws=30000, n_chains=2, rng=20261225)
    assert .12 < mc["accept_rate"] < .50
    for key, val in b.posterior(x, m, "python").items():
        assert np.max(abs(val-mc[key])) < .015


@pytest.mark.parametrize("name", ["CFO", "BOIN", "iBOIN(PESS=3)", "iBOIN(PESS=6)",
                                  "iBOIN-R(PESS=3)", "iCFO", "iCFO-Local",
                                  "iCFO-NoCoh", "iCFO-CurrPAVA", "rMAP-BLRM"])
def test_matched_trials(monkeypatch, name):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments"))
    from _ademp import designs
    rng = np.random.default_rng(12345)
    for label in ("S1", "S4", "S8", "S10"):
        s = FIXED[label]
        u = rng.random((50, 5, 24))
        d = designs(s, [name])[name]
        py, native = [simulate_batch(d, s.p_true, u, backend=k) for k in ("python", "c")]
        for r, ref in zip(native, py, strict=True):
            for k in ("trajectory", "x", "m", "eliminated", "early_stop", "mtd"):
                assert np.array_equal(r[k], ref[k]), (label, k, r, ref)
            for k in ("final_omega_g", "final_omega", "mean_omega_treated", "final_w_hist"):
                if ref.get(k) is not None:
                    close(r[k], ref[k])
        for mode in ("c", "python"):
            mask = np.zeros(5, bool)
            nxt = d.step(0, [3, 0, 0, 0, 0], [3, 0, 0, 0, 0], mask, backend=mode)
            if mode == "c":
                expected = nxt, mask.tolist()
            else:
                assert expected == (nxt, mask.tolist())


def test_batch_speed():
    s = FIXED["S1"]
    d = ICFO(s.hist_x, s.hist_m)
    u = np.random.default_rng(111).random((200, 5, 24))
    times = {}
    for mode in ("python", "c"):
        simulate_batch(d, s.p_true, u, backend=mode)
        start = perf_counter()
        simulate_batch(d, s.p_true, u, backend=mode)
        times[mode] = perf_counter()-start
    assert times["c"] < times["python"]


def test_dispatch_and_bounds(monkeypatch):
    d = ICFO([1, 0], [3, 3])
    with pytest.raises(ValueError):
        d.step(2, [0, 0], [0, 0], np.zeros(2, bool))
    with pytest.raises(ValueError):
        c.pava_isotonic(np.ones(257), np.ones(257))
    with pytest.raises(ValueError):
        simulate_batch(d, [.1, .3], np.zeros((1, 2, 23)))
    with pytest.raises(ValueError):
        d.posterior([0]*2, [0]*2, "invalid")
    monkeypatch.setattr(c, "_lib", None)
    assert not c.is_available()
    u = np.zeros((1, 2, 24))
    assert simulate_batch(d, [.1, .3], u)[0]["early_stop"]
    with pytest.raises(RuntimeError):
        simulate_batch(d, [.1, .3], u, backend="c")

