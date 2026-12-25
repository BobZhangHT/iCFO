"""Calibration-free odds design. Pair tables index rows by y1, columns by y2."""
from functools import lru_cache
from math import fsum, inf, isnan

import numpy as np
from scipy.special import betainc, betaincc
from scipy.stats import binom

from ._trial import simulate
from . import _c_backend as native
from .integrals import _ratio, log_odds_ratio_pair
from .pava import select_mtd_cfo


def margin_phi(y, n, lower, upper):
    a, b = np.asarray(y)+1, n-np.asarray(y)+1
    if not 0 <= lower < upper <= 1:
        raise ValueError("Invalid integration bounds")
    lo = betainc(a, b, lower)
    mass = np.where(lo > .5, betaincc(a, b, lower)-betaincc(a, b, upper),
                    betainc(a, b, upper)-lo)
    return mass / ((upper-lower)*(n+1))


@lru_cache(1024)
def _hypotheses(n1, n2, phi):
    i, j = np.arange(n1+1), np.arange(n2+1)
    h0 = np.outer(binom.pmf(i, n1, phi), margin_phi(j, n2, phi, min(2*phi, 1)))
    h1 = np.outer(margin_phi(i, n1, 0, phi), binom.pmf(j, n2, phi))
    return h0.ravel(), h1.ravel()


def _threshold(n1, n2, phi, side, table, zero):
    ratios = np.asarray(table).ravel()
    h0, h1 = _hypotheses(n1, n2, phi)
    if ratios.size != h0.size:
        raise ValueError("Incorrect odds table size")
    if np.isnan(ratios).any():
        raise FloatingPointError("NaN calibration odds")
    order = np.argsort(ratios, kind="stable")
    left, right = (h0, h1) if side == "L" else (h1, h0)
    right_tail = np.cumsum(right[order][::-1])[::-1][1:]
    errors = np.cumsum(left[order])[:-1] + right_tail
    i = np.argmin(errors)
    # At the symmetric target, prefer the largest tied cutoff (strict votes).
    # For other targets, retain precision even for vanishing tail masses.
    if phi == .5 and n1 == n2:
        last = np.flatnonzero(errors <= errors[i] + 1e-12)[-1]
        return zero if errors[i] > 1 else float(ratios[order[last]])
    # Near one, distinct errors can round to the same float. Compare only
    # the terms that switch sides so the common mass cancels exactly.
    for j in np.flatnonzero(errors == errors[i])[1:]:
        moved = order[i+1:j+1]
        if fsum(left[moved]) < fsum(right[moved]):
            i = j
    return zero if errors[i] > 1 else float(ratios[order[i]])


@lru_cache(4096)
def optim_log_gamma(n1, n2, phi, side, alp_prior=None, bet_prior=None):
    if side not in ("L", "R"):
        raise ValueError("side must be L or R")
    if n1 == n2 == 0:
        return -inf
    a = phi if alp_prior is None else alp_prior
    b = 1-phi if bet_prior is None else bet_prior

    def states(n):
        return [(a+y, b+(n-y)) for y in range(n+1)]

    first, second = states(n1), states(n2)
    table = [[log_odds_ratio_pair(phi, u, v, side) for v in second] for u in first]
    return _threshold(n1, n2, phi, side, table, -inf)


def optim_gamma(n1, n2, phi, side, alp_prior=None, bet_prior=None, or_table_override=None):
    if or_table_override is None:
        return _ratio(optim_log_gamma(n1, n2, phi, side, alp_prior, bet_prior))
    if side not in ("L", "R"):
        raise ValueError("side must be L or R")
    if n1 == n2 == 0:
        return 0.
    return _threshold(n1, n2, phi, side, or_table_override, 0.)


class GammaCache:
    @staticmethod
    @lru_cache(4096)
    def get(phi, side, n1, n2):
        return _ratio(optim_log_gamma(n1, n2, phi, side))


@lru_cache(4096)
def current_tail(phi, x, n):
    return betaincc(phi+x, (1-phi)+(n-x), phi)


def _vote(log_or, log_gamma):
    if isnan(log_or) or isnan(log_gamma):
        raise FloatingPointError("NaN log odds or threshold")
    return log_or > log_gamma


_default_odds = log_odds_ratio_pair


class CFO:
    def __init__(self, phi=.30, coherence_guard=False, tau_elim: float = 0.95, backend="auto"):
        native.resolve(backend)
        self.backend = backend
        if not 0 < tau_elim < 1:
            raise ValueError("tau_elim must be in (0, 1)")
        self.tau_elim = float(tau_elim)
        self.coherence_guard = coherence_guard
        self.phi = phi

    def distribution(self, k, y, n):
        return self.phi+y, (1-self.phi)+(n-y)

    def gamma(self, side, k, n1, n2):
        return GammaCache.get(self.phi, side, n1, n2)

    def log_gamma(self, side, k, n1, n2):
        return optim_log_gamma(n1, n2, self.phi, side)

    def unsafe(self, k, y, n):
        return current_tail(self.phi, y, n) >= self.tau_elim

    @lru_cache(65536)
    def vote(self, side, k, y1, n1, y2, n2):
        a = self.distribution(k, y1, n1)
        b = self.distribution(k+1, y2, n2)
        return _vote(log_odds_ratio_pair(self.phi, a, b, side), self.log_gamma(side, k, n1, n2))

    def step(self, c, x, m, eliminated, backend=None):
        if (native.use_c(self, backend) and log_odds_ratio_pair is _default_odds
                and "vote" not in vars(self) and "log_gamma" not in vars(self)):
            return native.icfo_step_c(self, c, x, m, eliminated)
        unsafe = m[c] >= 3 and self.unsafe(c, int(x[c]), int(m[c]))
        return self._transition(c, x, m, eliminated, unsafe, self.vote)

    def _transition(self, c, x, m, eliminated, unsafe, vote):
        if unsafe:
            eliminated[c:] = True
        if eliminated[0]:
            return -1
        if eliminated[c]:
            return c-1
        guard = self.coherence_guard and m[c] > 0
        rate = x[c]/m[c] if guard else None
        left = (c > 0 and (not guard or rate > self.phi) and
                vote("L", c-1, x[c-1], m[c-1], x[c], m[c]))
        right = ((not guard or rate < self.phi) and c+1 < len(m) and not eliminated[c+1] and
                 vote("R", c, x[c], m[c], x[c+1], m[c+1]))
        return c + int(right) - int(left)

    def finish(self, x, m, eliminated=None):
        return dict(mtd=select_mtd_cfo(self.phi, x, m, eliminated, tau_elim=self.tau_elim))


@lru_cache(64)
def _standard(phi, tau_elim=0.95):
    return CFO(phi, tau_elim=tau_elim)


def cfo_step(phi, c, x, m, eliminated, backend="auto"):
    return _standard(phi).step(c, x, m, eliminated, backend)


def simulate_cfo(p_true, phi=.30, U=None, tau_elim: float = 0.95, **kwargs):
    return simulate(_standard(phi, tau_elim), p_true, U, **kwargs)
