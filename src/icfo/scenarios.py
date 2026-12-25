"""Immutable simulation inputs. Dose indices start at zero, with -1 for no MTD."""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class Scenario:
    p_hist: tuple
    hist_m: tuple
    hist_x: tuple
    p_true: tuple
    mtd: int
    phi: float = .30
    ncohort: int = 8
    doses: tuple | None = None
    obs_x: tuple = ()
    obs_m: tuple = ()
    mtd_hist: int | None = None


def _fixed(history, target, truth=None, phi=.30):
    p, m = history
    x = np.round(np.multiply(m, p)).astype(int)
    return Scenario(p, m, tuple(map(int, x)), truth or p, target, phi)


_A = ((.05, .15, .30, .45, .60), (6, 9, 12, 6, 3))
_B = ((.03, .08, .16, .30, .50), (6, 6, 9, 12, 6))
_C = ((.15, .30, .45, .60, .72), (9, 12, 6, 3, 3))
_D = (.03, .08, .16, .30, .48)
_P = ((.03, .09, .20, .36, .52), _A[1])

FIXED_SCENARIOS_12 = MappingProxyType({
    "S1": _fixed(_A, 2),
    "S2": _fixed(_B, 3),
    "S3": _fixed(_C, 1),
    "S4": _fixed((_A[0], (0, 9, 12, 0, 6)), 2),
    "S5": _fixed(_A, 1, (.15, .30, .48, .62, .75)),
    "S6": _fixed(_B, 1, (.14, .30, .50, .68, .80)),
    "S7": _fixed(_A, 0, (.30, .46, .60, .72, .82)),
    "S8": _fixed(_A, -1, (.48, .60, .72, .82, .90)),
    "S9": _fixed(_A, 3, _D),
    "S10": _fixed(_C, 3, _D),
    "S11": _fixed(((.05, .14, .28, .45, .30), (6, 9, 12, 6, 0)),
                  1, (.05, .14, .48, .62, .75)),
    "S12": _fixed(_A, 2, (.04, .12, .28, .48, .68)),
})
REGIMES = MappingProxyType({
    "Concordant": tuple(FIXED_SCENARIOS_12)[:4],
    "Upward Shift": tuple(FIXED_SCENARIOS_12)[4:8],
    "Downward/Local": tuple(FIXED_SCENARIOS_12)[8:],
    "Overall": tuple(FIXED_SCENARIOS_12),
})
PHI20_SCENARIOS = MappingProxyType({
    "P1": _fixed(_P, 2, phi=.20),
    "P2": _fixed(_P, 1, (.09, .20, .38, .54, .68), .20),
    "P3": _fixed(_P, -1, (.38, .50, .62, .74, .84), .20),
    "P4": _fixed(_P, 3, (.02, .05, .10, .20, .38), .20),
})

# Ollier et al. (2021), Table 2, restricted to the Japanese dose grids.
# The prospective curves are design assumptions. Unstudied rates are undefined.
REAL_BRIDGING_TRIALS = MappingProxyType({
    "eribulin": Scenario((None, 0., None, 1/7), (0, 3, 0, 7), (0, 0, 0, 1),
                         (.05, .12, .30, .75), 2, ncohort=6, doses=(.7, 1., 1.4, 2.),
                         obs_x=(0, 0, 2, 3), obs_m=(3, 3, 6, 3)),
    "edotecarin": Scenario((0., 0., 1/9, 4/9), (3, 6, 9, 9), (0, 0, 1, 4),
                           (.03, .11, .14, .33), 3, doses=(8., 11., 13., 15.),
                           obs_x=(0, 1, 1, 2), obs_m=(3, 6, 9, 6)),
})

RANDOM_REGIMES = ("concordant", "upward_shift", "downward_shift")


def generate_random_bridging_scenarios(n_curves, regime, phi=.30, j=5, rng=None):
    """Pseudo-uniform curves with ordered, directionally constrained histories."""
    if regime not in RANDOM_REGIMES or j < 3 or not .07 < phi < .78 or n_curves < 0:
        raise ValueError("Invalid random scenario settings")
    rng = np.random.default_rng(rng)

    def curve(k):
        return np.r_[np.sort(rng.uniform(.01, phi-.06, k)),
                     rng.uniform(phi-.02, phi+.02),
                     np.sort(rng.uniform(phi+.07, .85, j-k-1))]

    for _ in range(n_curves):
        if regime == "concordant":
            t = h = int(rng.integers(j))
            p = q = curve(t)
        else:
            up = regime == "upward_shift"
            t = int(rng.integers(min(3, j-1)) if up else rng.integers(2, j))
            shift = int(rng.integers(1, 3))
            h = min(j-1, t+shift) if up else max(0, t-shift)
            p, q = curve(t), curve(h)
            # Preserve strict order even near the lower and upper support limits.
            if up:
                q = np.minimum(q, np.maximum(p-.03, .01*p))
            else:
                q = np.maximum(q, np.minimum(p+.03, .5*(1+p)))
        m = np.maximum(3, 12-3*abs(np.arange(j)-h))
        x = rng.binomial(m, q)
        yield Scenario(tuple(q), tuple(map(int, m)), tuple(map(int, x)),
                       tuple(p), t, phi, mtd_hist=h)
