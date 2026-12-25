"""Shared cohort accounting. A decision updates the elimination mask in place."""
import numpy as np

from . import _c_backend as native


def simulate(design, p_true, U=None, ncohort=8, cohort_size=3, start=0, rng=None, backend=None):
    p = np.asarray(p_true, float)
    j, total = len(p), cohort_size*ncohort
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)) or not 0 <= start < j:
        raise ValueError("Invalid dose probabilities or starting index")
    if min(cohort_size, ncohort) < 1 or getattr(design, "size", j) != j:
        raise ValueError("Invalid trial size or mismatched dose count")
    if U is None:
        U = np.random.default_rng(rng).random((j, total))
    U = np.asarray(U)
    if U.shape != (j, total):
        raise ValueError("U must have shape (doses, ncohort * cohort_size)")
    x, m = np.zeros(j, int), np.zeros(j, int)
    eliminated = np.zeros(j, bool)
    path = []
    c = start
    options = {} if backend is None else {"backend": backend}
    for _ in range(ncohort):
        path.append(c)
        t = m[c]
        x[c] += np.count_nonzero(U[c, t:t+cohort_size] < p[c])
        m[c] += cohort_size
        c = design.step(c, x, m, eliminated, **options)
        if c == -1:
            break
    options = {"backend": backend} if hasattr(design, "_base") else {}
    return dict(x=x, m=m, eliminated=eliminated, trajectory=tuple(path),
                early_stop=bool(eliminated[0]), **design.finish(x, m, eliminated, **options))


def simulate_batch(design, p_true, U, ncohort=8, cohort_size=3, start=0, backend=None):
    """Run matched trials using uniforms indexed by trial, dose and patient."""
    if native.use_c(design, backend):
        kernel = getattr(native, type(design).__name__.lower()+"_simulate_batch")
        return kernel(design, p_true, U, ncohort=ncohort, cohort_size=cohort_size, start=start)
    return [simulate(design, p_true, u, ncohort, cohort_size, start, backend="python")
            for u in U]
