"""BOIN and informative BOIN with strict interval comparisons."""
from functools import lru_cache

import numpy as np
from scipy.special import betaincc, softmax
from scipy.stats import binom

from ._trial import simulate
from . import _c_backend as native
from .pava import select_mtd_boin


@lru_cache(2048)
def prior_probs(phi, q, pess):
    if not 0 <= q <= 1 or pess < 0 or int(pess) != pess or not 0 < phi < 1/1.4:
        raise ValueError("Invalid skeleton, PESS or target")
    if not pess:
        return (1/3,)*3
    p = np.array([phi, .6*phi, 1.4*phi])
    x = np.arange(pess+1)[:, None]
    likelihood = x*np.log(p) + (pess-x)*np.log1p(-p)
    return tuple(binom.pmf(x[:, 0], pess, q) @ softmax(likelihood, axis=1))


@lru_cache(4096)
def boundaries(phi, n, q=.3, pess=0):
    a, b, c = prior_probs(phi, q, pess)
    lo, hi = .6*phi, 1.4*phi
    e = (np.log((1-lo)/(1-phi)) + np.log(b/a)/n)/np.log(phi*(1-lo)/(lo*(1-phi)))
    d = (np.log((1-phi)/(1-hi)) + np.log(a/c)/n)/np.log(hi*(1-phi)/(phi*(1-hi)))
    if e > d:
        e = d = (e+d)/2
    return max(0., min(1., e)), max(0., min(1., d))


class BOIN:
    def __init__(self, phi, skeleton, pess, backend="auto"):
        native.resolve(backend)
        self.backend = backend
        self.phi = phi
        self.priors = tuple(zip(skeleton, pess, strict=True))
        self.size = len(self.priors)
        for pair in self.priors:
            prior_probs(phi, *pair)

    def step(self, c, x, m, eliminated, backend=None):
        if native.use_c(self, backend):
            return native.boin_step_c(self, c, x, m, eliminated)
        y, n = x[c], m[c]
        if n >= 3 and betaincc(1+y, 1+n-y, self.phi) > .95:
            eliminated[c:] = True
        if eliminated[0]:
            return -1
        if eliminated[c]:
            return c-1
        e, d = boundaries(self.phi, n, *self.priors[c])
        if y/n < e and c+1 < len(m) and not eliminated[c+1]:
            return c+1
        return max(0, c-1) if y/n > d else c

    def finish(self, x, m, eliminated):
        return dict(mtd=select_mtd_boin(self.phi, x, m, eliminated))


def simulate_iboin(p_true, skeleton, pess, phi=.30, U=None, **kwargs):
    return simulate(BOIN(phi, skeleton, pess), p_true, U, **kwargs)


def simulate_boin(p_true, phi=.30, U=None, **kwargs):
    return simulate_iboin(p_true, [phi]*len(p_true), [0]*len(p_true), phi, U, **kwargs)


def iboin_robust_pess(skeleton, pess, phi=.30):
    """Zhou et al. (2021), section 2.4. The midpoint rule uses dose numbers."""
    q, n = np.asarray(skeleton, float), np.asarray(pess, float)
    if (q.ndim != 1 or not q.size or q.shape != n.shape or not 0 < phi < 1
            or not np.all((0 <= q) & (q <= 1) & (n >= 0) & np.isfinite(n)
                          & (np.floor(n) == n))):
        raise ValueError("Invalid skeleton, PESS or target")
    dist = np.abs(q-phi)
    stop = int(np.argmax(dist <= dist.min()+np.finfo(float).eps))+1
    result = n.astype(int)
    if 2*stop >= len(q):
        result[stop:] = 0
    return result


def simulate_iboin_r(p_true, skeleton, pess, phi=.30, U=None, **kwargs):
    robust = iboin_robust_pess(skeleton, pess, phi)
    return simulate_iboin(p_true, skeleton, robust, phi, U, **kwargs)
