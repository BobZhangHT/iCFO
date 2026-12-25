"""Informative Calibration-Free Odds with a shared trial indicator."""
from functools import lru_cache
from math import exp, inf, log, log1p
from typing import NamedTuple

import numpy as np
from scipy.special import betaln, betaincc, expit, log_expit, logit

from ._trial import simulate
from . import _c_backend as native
from .cfo import CFO, _vote, current_tail
from .integrals import _logadd, log_odds_ratio_joint4
from .pava import select_mtd_icfo


class Posterior(NamedTuple):
    mean: float
    tail: float
    borrowed: float


def pair_weights(g, a, b):
    """Joint probabilities in order 11, 10, 01, 00 given conditional locals."""
    return g*a*b, g*a*(1-b), g*(1-a)*b, (1-g)+g*(1-a)*(1-b)


class _Weight(NamedTuple):
    probability: float
    log_on: float
    log_off: float


@lru_cache(4096)
def _weight(p, evidence):
    if p == 0:
        return _Weight(0., -inf, 0.)
    if p == 1:
        return _Weight(1., 0., -inf)
    z = logit(p) + evidence
    probability = float(expit(z)) if evidence else p
    return _Weight(probability, float(log_expit(z)), float(log_expit(-z)))


def _joint_logs(global_pair, first, second):
    _, g, ng = global_pair
    _, a, na = first
    _, b, nb = second
    if g == -inf or a == b == -inf:
        return -inf, -inf, -inf, 0.
    return g+a+b, g+a+nb, g+na+b, _logadd(ng, g+na+nb)


def _counts(x, m):
    x, m = np.asarray(x, float), np.asarray(m, float)
    if (x.ndim != 1 or not x.size or x.shape != m.shape or
            not np.all((0 <= x) & (x <= m) & np.isfinite(m) &
                       (x == np.floor(x)) & (m == np.floor(m)))):
        raise ValueError("Expected equal-length integer counts with 0 <= x <= m")
    return x.astype(int), m.astype(int)


_default_odds = log_odds_ratio_joint4


class ICFO(CFO):
    def __init__(self, hist_x, hist_m, phi=.30, m_max=6., pi_g=.5, pi_l=.8,
                 borrowing_mode="global_local", coherence_guard=True,
                 safety_guard=True, mtd_mode="icfo_pava", tau_elim: float = 0.95, backend="auto"):
        super().__init__(float(phi), coherence_guard, tau_elim, backend)
        if not (0 < phi < 1 and m_max >= 0 and 0 <= pi_g <= 1 and 0 <= pi_l <= 1):
            raise ValueError("Invalid target, cap or prior probability")
        if borrowing_mode not in ("global_local", "local_only"):
            raise ValueError("Unknown borrowing mode")
        if mtd_mode not in ("icfo_pava", "current_pava"):
            raise ValueError("Unknown MTD mode")
        x, m = _counts(hist_x, hist_m)
        self.size = len(m)
        self.borrowing_mode, self.mtd_mode = borrowing_mode, mtd_mode
        self.safety_guard = safety_guard
        self.pi_g = 1. if borrowing_mode == "local_only" else float(pi_g)
        self.pi_l = float(pi_l)
        self.cap = np.minimum(m, float(m_max))
        self.eta = np.divide(self.cap, m, out=np.zeros_like(self.cap), where=m > 0)
        self.priors = tuple(zip((phi+self.eta*x).tolist(),
                                (1-phi+self.eta*(m-x)).tolist()))
        self.active = bool(self.pi_g and self.pi_l and self.cap.any())
        self._evidence = lru_cache(4096)(self._dose_evidence)

    def _shapes(self, k, y, n):
        a, b = self.priors[k]
        return (a+y, b+(n-y)), self.distribution(k, y, n)

    def _dose_evidence(self, k, y, n):
        """Cache log BF, log marginal likelihood ratio and both local log probabilities."""
        if not self.cap[k]:
            return 0., 0., _weight(0., 0.)
        if not n:
            return 0., 0., _weight(self.pi_l, 0.)
        info, base = self._shapes(k, y, n)
        lr = float((betaln(*info)-betaln(*self.priors[k])) -
                   (betaln(*base)-betaln(self.phi, 1-self.phi)))
        p = self.pi_l
        if p in (0., 1.):
            return lr, lr if p else 0., _weight(p, lr)
        return lr, float(np.logaddexp(log(p)+lr, log1p(-p))), _weight(p, lr)

    def log_bf(self, k, x, m):
        return self._evidence(k, x, m)[0]

    def _posterior_weights(self, x, m):
        if len(x) != self.size or len(m) != self.size:
            raise ValueError("Mismatched number of doses")
        local = [None]*self.size
        total = 0.
        for k, (y, n) in enumerate(zip(x, m)):
            if not 0 <= y <= n < float("inf") or int(y) != y or int(n) != n:
                raise ValueError("Invalid current counts")
            _, term, local[k] = self._evidence(k, int(y), int(n))
            total += term
        return _weight(self.pi_g, total), local

    def weights(self, x, m):
        global_pair, pairs = self._posterior_weights(x, m)
        g = global_pair.probability
        local = np.array([p.probability for p in pairs])
        return g*local, g, local

    def _moments(self, k, y, n, w):
        (a, b), (c, d) = self._shapes(k, y, n)
        n1, n0 = a+b, n+1.
        mu1, mu0 = a/n1, c/n0
        v1 = a*b/(n1*n1*(n1+1))
        v0 = c*d/(n0*n0*(n0+1))
        delta = mu1-mu0
        return (w*mu1+(1-w)*mu0,
                w*v1+(1-w)*v0+w*(1-w)*delta*delta)

    def _tail(self, k, y, n, global_pair, local):
        w = exp(global_pair.log_on + local.log_on)
        off = exp(_logadd(global_pair.log_off, global_pair.log_on + local.log_off))
        (a, b), _ = self._shapes(k, y, n)
        return w*betaincc(a, b, self.phi)+off*current_tail(self.phi, y, n)

    def posterior(self, x, m, backend=None):
        if native.use_c(self, backend):
            return native.icfo_posterior_c(self, x, m)
        global_pair, local = self._posterior_weights(x, m)
        result = []
        for k, p in enumerate(local):
            y, n = int(x[k]), int(m[k])
            w = global_pair.probability * p.probability
            result.append(Posterior(self._moments(k, y, n, w)[0],
                                    self._tail(k, y, n, global_pair, p), w*self.cap[k]))
        return result

    def _screen(self, x, m, eliminated, global_pair, local):
        # A change in global concordance can move an inactive dose across the cutoff.
        for k, n in enumerate(m):
            if eliminated[k] or n < 3:
                continue
            y, n = int(x[k]), int(n)
            if ((self.safety_guard and self.unsafe(k, y, n)) or
                    self._tail(k, y, n, global_pair, local[k]) >= self.tau_elim):
                eliminated[k:] = True
                break

    def step(self, c, x, m, eliminated, backend=None):
        if (native.use_c(self, backend) and log_odds_ratio_joint4 is _default_odds
                and "vote" not in vars(self) and "log_gamma" not in vars(self)):
            return native.icfo_step_c(self, c, x, m, eliminated)
        global_pair, local = self._posterior_weights(x, m)
        self._screen(x, m, eliminated, global_pair, local)
        if eliminated[0]:
            return -1
        if eliminated[c]:
            return next(j for j in range(c-1, -1, -1) if not eliminated[j])

        def joint_vote(side, k, y1, n1, y2, n2):
            logs = _joint_logs(global_pair, local[k], local[k+1])
            if logs[0] == logs[1] == logs[2] == -inf:
                return self.vote(side, k, y1, n1, y2, n2)
            a, u = self._shapes(k, int(y1), int(n1))
            b, v = self._shapes(k+1, int(y2), int(n2))
            states = a+b, a+v, u+b, u+v
            log_or = log_odds_ratio_joint4(self.phi, states, side=side, log_weights=logs)
            return _vote(log_or, self.log_gamma(side, k, n1, n2))

        return self._transition(c, x, m, eliminated, False, joint_vote if self.active else self.vote)

    def finish(self, x, m, eliminated=None):
        global_pair, local = self._posterior_weights(x, m)
        eliminated = np.zeros(len(m), bool) if eliminated is None else np.array(eliminated, bool)
        self._screen(x, m, eliminated, global_pair, local)
        g = global_pair.probability
        omega = g*np.array([p.probability for p in local])
        eligible = (np.asarray(m) > 0) & (self.cap > 0)
        if self.mtd_mode == "icfo_pava":
            means, variances = zip(*(self._moments(k, int(x[k]), int(m[k]), w)
                                     for k, w in enumerate(omega)))
            mtd = select_mtd_icfo(self.phi, means, np.reciprocal(variances), m, eliminated)
        else:
            mtd = super().finish(x, m, eliminated)["mtd"]
        return dict(mtd=mtd, final_omega_g=g, final_omega=omega,
                    mean_omega_treated=float(omega[eligible].mean()) if eligible.any() else None)


def simulate_icfo(p_true, hist_x, hist_m, phi=.30, U=None, *, ncohort=8,
                  cohort_size=3, start=0, rng=None, tau_elim: float = 0.95, **options):
    design = ICFO(hist_x, hist_m, phi, tau_elim=tau_elim, **options)
    return simulate(design, p_true, U, ncohort, cohort_size, start, rng)


def icfo_decision(c, x, m, hist_x, hist_m, phi=.30, eliminated=None,
                  tau_elim: float = 0.95, **options):
    """Zero-based decision. Pass the returned elimination mask to the next call."""
    design = ICFO(hist_x, hist_m, phi, tau_elim=tau_elim, **options)
    x, m = _counts(x, m)
    mask = np.zeros(len(m), bool) if eliminated is None else np.array(eliminated, bool)
    if (not 0 <= c < len(m) or mask.shape != m.shape or mask[c] or
            np.any(mask[:-1] & ~mask[1:])):
        raise ValueError("Invalid current dose or elimination mask")
    omega, g, _ = design.weights(x, m)
    dose = design.step(c, x, m, mask)
    return dict(next_dose=int(dose), eliminated=mask.tolist(), early_stop=dose == -1,
                omega_g=g, omega_k=float(omega[c]), omega=omega.tolist())
