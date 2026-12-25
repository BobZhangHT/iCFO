"""Weighted isotonic regression and zero-based dose selection."""
import numpy as np
from scipy.special import betaincc


def pava_isotonic(values, weights):
    blocks = []
    for value, weight in zip(values, weights, strict=True):
        if not weight > 0:
            raise ValueError("PAVA requires positive weights")
        count = 1
        while blocks and blocks[-1][0] > value:
            prev, w, size = blocks.pop()
            value = (prev*w + value*weight)/(w+weight)
            weight += w
            count += size
        blocks.append((value, weight, count))
    return np.array([v for v, _, size in blocks for _ in range(size)], float)


def select_mtd_icfo(phi, post_means, eff_weights, m, eliminated):
    idx = np.flatnonzero((np.asarray(m) > 0) & ~np.asarray(eliminated, bool))
    if eliminated[0] or not idx.size:
        return -1
    fitted = pava_isotonic(np.asarray(post_means)[idx], np.asarray(eff_weights)[idx])
    return int(idx[np.argmin(abs(fitted + 1e-10*(idx+1) - phi))])


def select_mtd_cfo(phi, x, m, eliminated=None, *, tau_elim=.95):
    """Screen all treated doses and fit the CFO Beta(phi, 1-phi) means."""
    x, m = np.asarray(x, float), np.asarray(m, float)
    a, b = x + phi, (m - x) + (1 - phi)
    unsafe = (m >= 3) & (betaincc(a, b, phi) >= tau_elim)
    mask = np.logical_or.accumulate(unsafe)
    if eliminated is not None:
        mask |= np.asarray(eliminated, bool)
    return select_mtd_icfo(phi, a/(m+1), 1/(a*b/((m+1)**2*(m+2))), m, mask)


def select_mtd_boin(phi, x, m, eliminated):
    x, m = np.asarray(x), np.asarray(m)
    mean = (x+.05)/(m+.10)
    weight = (m+.10)**2*(m+1.10)/((x+.05)*(m-x+.05))
    return select_mtd_icfo(phi, mean, weight, m, eliminated)
