"""Optional C11 kernels. All buffers passed to C are contiguous and call-owned."""
import ctypes as ct
from functools import lru_cache
from operator import index
from threading import RLock
from time import perf_counter

import numpy as np

from .build_c import LIB

I, D, P = ct.c_int, ct.c_double, ct.c_void_p
_lock = RLock()  # Native integral cache and quadrature nodes are process-global.


class _Design(ct.Structure):
    _fields_ = ([(k, I) for k in "j stride guard safety pava ng".split()] +
                [(k, D) for k in "phi tau pg pl ewoc".split()] +
                [(k, P) for k in "hist table base lp lq summary".split()])


def _load():
    lib = ct.CDLL(str(LIB))

    def bind(name, result, *args):
        f = getattr(lib, name)
        f.argtypes, f.restype = args, result

    bind("icfo_compiler", ct.c_char_p)
    bind("clear_cache", None)
    bind("icfo_betaln", D, D, D)
    for name in ("icfo_betainc", "icfo_betaincc"):
        bind(name, D, D, D, D)
    bind("icfo_log_masses", None, D, D, D, D, D, P, P, P)
    bind("icfo_log_odds_ratio_joint4", D, D, P, P, I, I)
    bind("icfo_pava_isotonic", None, P, P, I, P)
    bind("icfo_select_mtd_icfo", I, D, P, P, P, P, I)
    bind("icfo_select_mtd_cfo", I, D, P, P, P, I, D)
    bind("icfo_select_mtd_boin", I, D, P, P, P, I)
    spec = ct.POINTER(_Design)
    for family in ("icfo", "cfo", "boin", "blrm"):
        bind(family+"_simulate_batch", I, spec, I, I, I, I, P, P, P, P)
    bind("icfo_step_c", I, spec, I, P, P, P)
    bind("boin_step_c", I, spec, I, P, P, P)
    bind("blrm_step_c", I, spec, I, P, P, P, P)
    bind("icfo_posterior_c", None, spec, P, P, P)
    bind("blrm_posterior_c", None, spec, P, P, P, P)
    bind("blrm_mcmc_posterior_c", D, I, P, P, P, P, P, P, D, D, I, I, I, ct.c_uint64, P)
    return lib


try:
    _lib = _load()
except (OSError, AttributeError):
    _lib = None


def is_available():
    return _lib is not None


def compiler_info():
    return _lib.icfo_compiler().decode() if is_available() else None


def resolve(backend):
    if backend not in ("auto", "c", "python"):
        raise ValueError("Expected backend='auto', 'c' or 'python'")
    if backend == "c" and not is_available():
        raise RuntimeError(f"Native backend unavailable. Build {LIB} with build_c.py")
    return "c" if backend != "python" and is_available() else "python"


def use_c(design, backend=None):
    return resolve(design.backend if backend is None else backend) == "c"


def clear_c_cache():
    with _lock:
        _thresholds.cache_clear()
        if is_available():
            _lib.clear_cache()


def betaln(a, b):
    return _lib.icfo_betaln(a, b)


def betainc(a, b, x):
    return _lib.icfo_betainc(a, b, x)


def betaincc(a, b, x):
    return _lib.icfo_betaincc(a, b, x)


def log_masses(phi, a, b, c, d):
    if not 0 < phi < 1 or not all(0 < t < np.inf for t in (a, b, c, d)):
        raise ValueError("Invalid target or beta shapes")
    out = [D(), D(), D()]
    with _lock:
        _lib.icfo_log_masses(phi, a, b, c, d, *map(ct.byref, out))
    if not all(np.isfinite(t.value) for t in out):
        raise FloatingPointError("Nonfinite ordered log mass")
    return tuple(t.value for t in out)


def log_odds_ratio_joint4(phi, states, log_weights, side):
    s, w = map(_double, (states, log_weights))
    if (side not in ("L", "R") or not 0 < phi < 1 or w.ndim != 1 or
            s.shape != (w.size, 4) or not np.all(np.isfinite(s) & (s > 0)) or
            not np.isfinite(w).any() or not np.all(w < np.inf)):
        raise ValueError("Invalid joint mixture")
    with _lock:
        return _lib.icfo_log_odds_ratio_joint4(phi, s.ctypes.data, w.ctypes.data,
                                               w.size, side == "R")


def _double(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _size(j):
    if not 1 <= j <= 256:
        raise ValueError("Native designs require 1 to 256 doses")
    return j


def _vector(a, j, dtype=np.float64):
    v = np.ascontiguousarray(a, dtype=dtype)
    if v.shape != (j,):
        raise ValueError("Mismatched vector lengths")
    return v


def _counts(x, m, design=None):
    from .icfo import _counts as validate
    x, m = validate(x, m)
    j = _size(len(m))
    if getattr(design, "size", j) != j or m.max() > 2**31-1:
        raise ValueError("Invalid dose count or sample size")
    return x.astype(np.int32), m.astype(np.int32)


def pava_isotonic(values, weights):
    j = _size(len(values))
    v, w = _vector(values, j), _vector(weights, j)
    if not np.all(w > 0):
        raise ValueError("Expected positive weights")
    out = np.empty(j)
    _lib.icfo_pava_isotonic(v.ctypes.data, w.ctypes.data, j, out.ctypes.data)
    return out


def select_mtd_icfo(phi, post_means, eff_weights, m, eliminated):
    j = _size(len(m))
    v, w = _vector(post_means, j), _vector(eff_weights, j)
    n, e = (_vector(t, j, np.int32) for t in (m, eliminated))
    if np.any((n > 0) & (e == 0) & ~(w > 0)):
        raise ValueError("Expected positive weights")
    return _lib.icfo_select_mtd_icfo(phi, v.ctypes.data, w.ctypes.data,
                                     n.ctypes.data, e.ctypes.data, j)


def select_mtd_cfo(phi, x, m, eliminated=None, *, tau_elim=.95):
    x, m = _counts(x, m)
    e = np.zeros_like(m) if eliminated is None else _vector(eliminated, len(m), np.int32)
    return _lib.icfo_select_mtd_cfo(phi, x.ctypes.data, m.ctypes.data,
                                    e.ctypes.data, len(m), tau_elim)


def select_mtd_boin(phi, x, m, eliminated):
    x, m = _counts(x, m)
    e = _vector(eliminated, len(m), np.int32)
    return _lib.icfo_select_mtd_boin(phi, x.ctypes.data, m.ctypes.data, e.ctypes.data, len(m))


@lru_cache(32)
def _thresholds(phi, n, size):
    from .cfo import optim_log_gamma
    table = np.full((2, n+1, n+1), np.nan)
    for a in range(0, n+1, size):
        for b in range(0, n-a+1, size):
            if a+b:
                for i, side in enumerate(("L", "R")):
                    table[i, a, b] = optim_log_gamma(a, b, phi, side)
    return table


def _spec(d, j, table=None, stride=0):
    s = _Design(j=j, phi=d.phi, stride=stride, tau=getattr(d, "tau_elim", .95),
                guard=getattr(d, "coherence_guard", False))
    # Keep strong references for the lifetime of all raw addresses.
    s.buffers = []

    def attach(name, a):
        buf = _double(a)
        s.buffers.append(buf)
        setattr(s, name, buf.ctypes.data)

    if table is not None:
        attach("table", table)
    if hasattr(d, "pi_g"):
        s.pg, s.pl, s.safety = d.pi_g, d.pi_l, d.safety_guard
        s.pava = d.mtd_mode == "icfo_pava"
        attach("hist", np.column_stack((d.priors, d.cap)))
    elif hasattr(d, "_base"):
        s.ng, s.ewoc = len(d._base), d.ewoc_prob
        attach("base", d._base)
        attach("lp", d.log_p_grid)
        attach("lq", d.log_1mp_grid)
        attach("summary", d._summary)
    return s


def _step(family, d, c, x, m, eliminated):
    from .blrm import BLRM
    from .boin import BOIN
    from .cfo import CFO
    if not isinstance(d, {"blrm": BLRM, "boin": BOIN, "icfo": CFO}[family]):
        raise TypeError("Design and decision kernel disagree")
    x, m = _counts(x, m, d)
    j, c = len(m), index(c)
    if not 0 <= c < j:
        raise ValueError("Invalid current dose")
    e = _vector(eliminated, j, np.int32).copy()
    extra = ()
    if family == "blrm":
        s = _spec(d, j)
        work = np.empty(s.ng)
        extra = (work.ctypes.data,)
    elif family == "boin":
        from .boin import boundaries
        n = int(m[c])
        if not n:
            raise ValueError("Invalid BOIN sample size")
        s = _spec(d, j, boundaries(d.phi, n, *d.priors[c]))
    else:
        pair = [np.nan, np.nan]
        guard = d.coherence_guard and m[c] > 0
        rate = x[c]/m[c] if guard else None
        if c and (not guard or rate > d.phi):
            pair[0] = d.log_gamma("L", c-1, int(m[c-1]), int(m[c]))
        if c+1 < j and not e[c+1] and (not guard or rate < d.phi):
            pair[1] = d.log_gamma("R", c, int(m[c]), int(m[c+1]))
        s = _spec(d, j, pair)
    with _lock:
        nxt = getattr(_lib, family+"_step_c")(s, c, x.ctypes.data, m.ctypes.data,
                                               e.ctypes.data, *extra)
    if nxt == -2:
        raise FloatingPointError("Invalid calibration or odds")
    eliminated[:] = e.astype(bool)
    return nxt


def icfo_step_c(design, c, x, m, eliminated):
    return _step("icfo", design, c, x, m, eliminated)


def boin_step_c(design, c, x, m, eliminated):
    return _step("boin", design, c, x, m, eliminated)


def blrm_step_c(design, c, x, m, eliminated):
    return _step("blrm", design, c, x, m, eliminated)


def icfo_posterior_c(design, x, m):
    from .icfo import Posterior, ICFO
    if not isinstance(design, ICFO):
        raise TypeError("Expected ICFO")
    x, m = _counts(x, m, design)
    s = _spec(design, len(m))
    out = np.empty((len(m), 3))
    _lib.icfo_posterior_c(s, x.ctypes.data, m.ctypes.data, out.ctypes.data)
    return list(map(Posterior._make, out))


def _posterior(out):
    mean, od, tail = np.split(out[:-1], 3)
    return dict(mean=mean, overdose_prob=od, safety_tail=tail, w_hist=float(out[-1]))


def blrm_posterior_c(design, x, m):
    from .blrm import BLRM
    if not isinstance(design, BLRM):
        raise TypeError("Expected BLRM")
    x, m = _counts(x, m, design)
    s = _spec(design, len(m))
    out, work = np.empty(3*s.j+1), np.empty(s.ng)
    _lib.blrm_posterior_c(s, x.ctypes.data, m.ctypes.data, out.ctypes.data, work.ctypes.data)
    return _posterior(out)


def blrm_mcmc_posterior_c(design, x, m, n_draws=3000, burn_in=1000, n_chains=2, rng=None):
    start = perf_counter()
    x, m = _counts(x, m, design)
    draws, burn, chains = map(index, (n_draws, burn_in, n_chains))
    if min(draws, chains) < 1 or burn < 0 or max(draws+burn, chains) >= 2**31:
        raise ValueError("Invalid chain length or count")
    center, cov = design._fit(x, m, design.mu_v, design.cov_v)
    chol = np.linalg.cholesky(cov)
    prior = np.concatenate([np.r_[norm, mu, mat.ravel()] for norm, mu, mat in design.components])
    seed = int(np.random.default_rng(rng).bit_generator.random_raw())
    out = np.zeros(3*len(x)+1)
    rate = _lib.blrm_mcmc_posterior_c(
        len(x), x.ctypes.data, m.ctypes.data, design.z.ctypes.data, prior.ctypes.data,
        center.ctypes.data, chol.ctypes.data, design.phi, design.overdose_cutoff,
        draws, burn, chains, seed, out.ctypes.data)
    return dict(**_posterior(out), accept_rate=rate, elapsed_ms=1000*(perf_counter()-start))

def _batch(family, d, p_true, U, ncohort=8, cohort_size=3, start=0):
    from .boin import BOIN, boundaries
    from .blrm import BLRM
    from .icfo import ICFO
    from .cfo import CFO
    expected = {"icfo": ICFO, "cfo": CFO, "boin": BOIN, "blrm": BLRM}
    if type(d) is not expected[family]:
        raise TypeError("Design and batch kernel disagree")
    nc, size, start = map(index, (ncohort, cohort_size, start))
    j = _size(len(p_true))
    n = nc*size
    p, u = _vector(p_true, j), _double(U)
    if (min(nc, size) < 1 or n > 32766 or not 0 <= start < j or
            getattr(d, "size", j) != j or not np.all((0 <= p) & (p <= 1)) or
            u.ndim != 3 or u.shape[1:] != (j, n) or len(u) >= 2**31):
        raise ValueError("Invalid batch dimensions, probabilities or starting dose")
    table = None
    if family == "boin":
        table = np.empty((2, j, n+1))
        for k, prior in enumerate(d.priors):
            for t in range(size, n+1, size):
                table[:, k, t] = boundaries(d.phi, t, *prior)
    elif family != "blrm":
        table = _thresholds(d.phi, n, size)
    s = _spec(d, j, table, n+1)
    rows = np.zeros((len(u), 3*j+2+2*nc), np.int32)
    stats = np.empty((len(u), j+2))
    with _lock:
        status = getattr(_lib, family+"_simulate_batch")(
            s, len(u), nc, size, start, p.ctypes.data, u.ctypes.data,
            rows.ctypes.data, stats.ctypes.data)
    if status == -1:
        raise MemoryError("BLRM workspace allocation failed")
    if status:
        raise FloatingPointError("Invalid calibration or odds")
    legacy_finish = family == "icfo" and not hasattr(_lib, "icfo_finish_iv")
    results = []
    for row, values in zip(rows, stats):
        x, m, mask = row[:j], row[j:2*j], row[2*j:3*j]
        path = row[3*j+2::2][:int(m.sum())//size]
        r = dict(x=x, m=m, eliminated=mask.astype(bool), trajectory=tuple(path.tolist()),
                 mtd=int(row[3*j]), early_stop=bool(row[3*j+1]))
        if family == "icfo":
            # Older binaries return ESS-based selections. Keep their matched
            # cohort paths but recompute the terminal decision on the host.
            if legacy_finish and d.mtd_mode == "icfo_pava":
                r["mtd"] = d.finish(x, m, r["eliminated"])["mtd"]
            r.update(final_omega_g=float(values[0]), final_omega=values[2:],
                     mean_omega_treated=None if np.isnan(values[1]) else float(values[1]))
        elif family == "blrm":
            r.update(final_w_hist=float(values[0]))
        results.append(r)
    return results


def icfo_simulate_batch(design, p_true, U, **kwargs):
    return _batch("icfo", design, p_true, U, **kwargs)


def cfo_simulate_batch(design, p_true, U, **kwargs):
    return _batch("cfo", design, p_true, U, **kwargs)


def boin_simulate_batch(design, p_true, U, **kwargs):
    return _batch("boin", design, p_true, U, **kwargs)


def blrm_simulate_batch(design, p_true, U, **kwargs):
    return _batch("blrm", design, p_true, U, **kwargs)
