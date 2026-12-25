"""Ordered Beta probabilities. Public integrals return (Z, q1, q2)."""
from functools import lru_cache
from math import ceil, exp, fsum, inf, isfinite, log, log1p, sqrt

import numpy as np
from scipy.special import betainc, betaincc, betaln, log_expit, logsumexp, roots_legendre


def components(d):
    if len(d) == 2:
        return ((1., *d),)
    w, a, b, c, e = d
    if not 0 <= w <= 1:
        raise ValueError("Invalid mixture weight")
    return tuple(part for part in ((w, a, b), (1-w, c, e)) if part[0])


@lru_cache(128)
def _nodes(n):
    t, w = roots_legendre(n)
    return (t+1)/2, np.log(w/2)


@lru_cache(256)
def _grid(limit, complement, power, nodes):
    t, lw = _nodes(nodes)
    lt = np.log(t)
    lu = log(limit) + power*lt
    lv = np.log(complement + limit*(-np.expm1(power*lt)))
    # Jacobian divided by u. Its remaining factor u enters the density.
    return lu, lv, lw + log(power) - lt


def _log_cdf(a, b, lu, lv):
    """log I_u(a,b) from both log coordinates, using the nearer endpoint."""
    near = lu > lv
    p = np.empty_like(lu)
    if np.any(near):
        p[near] = betaincc(b, a, np.exp(lv[near]))
    ordinary = ~near & (lu >= -230)
    p[ordinary] = betainc(a, b, np.exp(lu[ordinary]))
    p[lu < -230] = 0.
    small = (p < 1e-300) | (lu < -230)
    if not np.any(small):
        return np.log(p)
    out = np.empty_like(p)
    np.log(p, out=out, where=~small)
    # Euler-transformed incomplete beta series. All terms are positive,
    # and the first alone suffices when u itself has underflowed.
    x = np.zeros_like(lu[small])
    np.exp(lu[small], out=x, where=lu[small] >= -230)
    term = total = np.ones_like(x)
    for k in range(10000):
        term = term * x * ((a+b+k)/(a+1+k))
        total = total + term
        x[term <= 1e-16*total] = 0.
        if not x.any():
            break
    else:
        raise FloatingPointError("Incomplete beta tail did not converge")
    out[small] = a*lu[small] + b*lv[small] - betaln(a, b) - log(a) + np.log(total)
    return out


def _at_target(a, b, x, y):
    p = betainc(a, b, x) if x <= .5 else betaincc(b, a, y)
    if p >= 1e-300:
        return log(p)
    return float(_log_cdf(a, b, np.array([log(x)]), np.array([log(y)]))[0])


def _log_sum(terms):
    # Terms outside the dynamic range contribute less than one ulp
    # after logsumexp has shifted the maximum to zero.
    with np.errstate(under="ignore"):
        return logsumexp(terms)


def _logaddexp(x, y):
    with np.errstate(under="ignore"):
        return float(np.logaddexp(x, y))


def _triangle(limit, complement, a, b, c, d):
    """Log integral of F_ab(u) f_cd(u) up to limit."""
    nodes = max(96, int(12*sqrt(max(a+b, c+d))))
    if limit > .9:
        # Resolve the opposite endpoint in log(1-u), retaining the original
        # target even if its complement rounded to one.
        base = _triangle(.5, .5, a, b, c, d)
        t, lw = _nodes(max(128, nodes))
        span = log(.5)-log(complement)
        lv = log(.5)-span*t
        lu = np.log(-np.expm1(lv))
        terms = lw + log(span) + (c-1)*lu + d*lv - betaln(c, d)
        return _logaddexp(base, _log_sum(terms + _log_cdf(a, b, lu, lv)))
    shape = a+c
    if shape < 1e-4:
        # Integrate the leading power analytically below a tiny cutoff.
        cut = min(log(limit), -45-log(max(1., b, d)))
        base = shape*cut - log(shape) - log(a) - betaln(a, b) - betaln(c, d)
        span = log(limit)-cut
        if not span:
            return float(base)
        t, lw = _nodes(max(nodes, 192))
        lu = cut + span*t
        lv = np.log(-np.expm1(lu))
        lw = lw + log(span)
    else:
        base = -inf
        power = max(4, ceil(6/shape))
        nodes = max(nodes, int(7*sqrt(power*limit/complement)))
        lu, lv, lw = _grid(limit, complement, power, nodes)
    terms = lw + c*lu + (d-1)*lv - betaln(c, d) + _log_cdf(a, b, lu, lv)
    return _logaddexp(base, _log_sum(terms))


@lru_cache(65536)
def _log_masses(phi, a, b, c, d):
    if not 0 < phi < 1 or not all(isfinite(x) and x > 0 for x in (a, b, c, d)):
        raise ValueError("Require interior target and positive finite Beta shapes")
    other = 1.-phi
    low = _triangle(phi, other, a, b, c, d)
    cross = _at_target(a, b, phi, other) + _at_target(d, c, other, phi)
    high = _triangle(other, phi, d, c, b, a)
    if not all(map(isfinite, (low, cross, high))):
        raise FloatingPointError("Nonfinite ordered log mass")
    return low, cross, high


def _mixture(phi, dist1, dist2):
    if len(dist1) == len(dist2) == 2:
        return _log_masses(phi, *dist1, *dist2)
    pairs = [(log(w)+log(v), (a, b, c, d)) for w, a, b in components(dist1)
             for v, c, d in components(dist2)]
    return _joint(phi, *zip(*pairs))


def _logadd(x, y):
    """Scalar logaddexp for the four-state decision loop."""
    if x < y:
        x, y = y, x
    return x if y == -inf else x + log1p(exp(y-x))


def _prob(low, cross, high):
    first = _logadd(low, cross)
    z = _logadd(first, high)
    return exp(z), exp(first-z), exp(low-z)


def prob_int_mixture(phi, dist1, dist2):
    return _prob(*_mixture(phi, dist1, dist2))


def prob_int_beta(phi, a1, b1, a2, b2):
    return _prob(*_log_masses(phi, a1, b1, a2, b2))


def _log_odds(low, cross, high, side):
    if side not in ("L", "R"):
        raise ValueError("side must be L or R")
    value = (_logadd(low, cross)-high) + (low-_logadd(cross, high))
    return float(value if side == "R" else -value)


def _ratio(value):
    try:
        return exp(value)
    except OverflowError:
        return inf


def log_odds_ratio_pair(phi, dist1, dist2, side):
    return _log_odds(*_mixture(phi, dist1, dist2), side)


def odds_ratio_pair(phi, dist1, dist2, side):
    return _ratio(log_odds_ratio_pair(phi, dist1, dist2, side))


def _joint(phi, log_weights, states):
    if not 1 <= len(states) <= 4 or len(states) != len(log_weights):
        raise ValueError("Expected one to four weighted states")
    if (any(not w <= 1e-12 for w in log_weights) or
            abs(fsum(exp(w) for w in log_weights)-1) > 1e-12):
        raise ValueError("Log weights must represent probabilities summing to one")
    low = cross = high = -inf
    for w, state in zip(log_weights, states):
        if w != -inf:
            l, r, h = _log_masses(phi, *state)
            low = _logadd(low, w+l)
            cross = _logadd(cross, w+r)
            high = _logadd(high, w+h)
    return low, cross, high


def _logs(weights):
    if any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Invalid probability")
    return tuple(log(w) if w else -inf for w in weights)


def prob_int_joint4(phi, states, weights):
    """Return P(X<=Y) and the two CDFs conditional on X<=Y."""
    return _prob(*_joint(phi, _logs(weights), states))


def log_prob_int_joint4(phi, states, log_weights):
    """Return log q1, log(1-q1), log q2, log(1-q2) without subtraction."""
    low, cross, high = _joint(phi, log_weights, states)
    x = _logadd(low, cross)-high
    y = low-_logadd(cross, high)
    return tuple(map(float, log_expit([x, -x, y, -y])))


def log_odds_ratio_joint4(phi, states, log_weights, side):
    return _log_odds(*_joint(phi, log_weights, states), side)


def odds_ratio_joint4(phi, states, weights=None, side=None, *, log_weights=None):
    """Accept either ordinary weights or explicit log weights."""
    if (weights is None) == (log_weights is None):
        raise ValueError("Supply exactly one set of weights")
    logs = _logs(weights) if log_weights is None else log_weights
    return _ratio(log_odds_ratio_joint4(phi, states, logs, side))
