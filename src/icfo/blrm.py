"""Two-parameter logistic comparator with a robust historical normal mixture."""
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit

from ._trial import simulate
from . import _c_backend as native
from .icfo import _counts


@lru_cache(16)
def _grid(phi, cutoff, doses, resolution):
    # Integrate the interpolated density up to each exact intercept cutoff.
    # A hard grid indicator biases tail areas, especially at z = 0.
    a = np.linspace(logit(phi)-10, logit(phi)+10, 120*resolution+1)
    b = np.linspace(-5, 5, 100*resolution+1)
    intercept = np.tile(a, len(b))
    slope = np.repeat(np.exp(b), len(a))
    theta = np.column_stack((intercept, np.repeat(b, len(a))))
    logits = intercept[:, None]+slope[:, None]*doses
    primitive = make_interp_spline(a, np.eye(len(a)), k=5).antiderivative()
    full = primitive(a[-1])-primitive(a[0])

    def tail(p):
        cut = logit(p)-np.exp(b[:, None])*doses
        mass = primitive(a[-1])-primitive(cut.clip(a[0], a[-1]))
        return (mass/full).transpose(0, 2, 1).reshape(logits.shape)

    weights = np.tile(full, len(b))
    weights[:len(a)] *= .5
    weights[-len(a):] *= .5
    return (theta, np.log(weights), expit(logits), log_expit(logits),
            log_expit(-logits), tail(cutoff), tail(phi))


class BLRM:
    def __init__(self, hist_x, hist_m, phi=.30, doses=None, d_ref=None,
                 m_max=6., w0=.5, overdose_margin=None, ewoc_prob=.25,
                 tau_elim=.95, resolution=1, backend="auto"):
        native.resolve(backend)
        self.backend = backend
        x, m = _counts(hist_x, hist_m)
        self.size = len(m)
        if not (0 < phi < 1 and (overdose_margin is None or 0 <= overdose_margin < 1-phi) and
                0 <= ewoc_prob <= 1 and 0 < tau_elim < 1 and
                0 <= w0 <= 1 and m_max >= 0 and isinstance(resolution, int)
                and resolution >= 1):
            raise ValueError("Invalid target, prior, safety rule or resolution")
        if doses is None:
            self.z = .5*(np.arange(self.size, dtype=float)-.5*(self.size-1))
        else:
            d = np.asarray(doses, float)
            if d.shape != m.shape or not np.all(np.isfinite(d) & (d > 0)) or any(np.diff(d) <= 0):
                raise ValueError("Expected positive increasing doses")
            ref = np.median(d) if d_ref is None else d_ref
            if not 0 < ref < np.inf:
                raise ValueError("Invalid reference dose")
            self.z = np.log(d)-np.log(ref)
        self.phi, self.overdose_margin = phi, overdose_margin
        self.overdose_cutoff = min(.95, (4/3)*phi) if overdose_margin is None else phi+overdose_margin
        self.ewoc_prob, self.tau_elim = ewoc_prob, tau_elim
        self.mu_v = np.array([logit(phi), 0.])
        self.cov_v = np.diag([1.5**2, .5**2])
        self.cap = np.minimum(m, float(m_max))
        self.w0 = w0 if self.cap.any() else 0.
        self.mu_h, self.cov_h = self.mu_v, self.cov_v
        if self.w0:
            # Historical MAP regularization is independent of the vague component.
            self.mu_h, self.cov_h = self._fit(x*self.cap/np.maximum(m, 1), self.cap,
                                               self.mu_v, np.diag([4., 1.]))
        self.components = []
        for prob, mu, cov in ((self.w0, self.mu_h, self.cov_h),
                              (1-self.w0, self.mu_v, self.cov_v)):
            norm = np.log(prob)-.5*np.linalg.slogdet(cov)[1] if prob else -np.inf
            self.components.append((norm, mu, np.linalg.inv(cov)))
        (grid, log_area, self.p_grid, self.log_p_grid, self.log_1mp_grid,
         od, tail) = _grid(phi, self.overdose_cutoff, tuple(self.z), resolution)
        self.log_prior, self._hist = self._prior(grid)
        self._base = self.log_prior+log_area
        self._summary = np.column_stack((self.p_grid, od, tail, self._hist))

    def _fit(self, x, m, mu, cov):
        precision = np.linalg.inv(cov)

        def objective(t):
            v = np.exp(t[1])*self.z
            u = t[0]+v
            diff = t-mu
            score = m*expit(u)-x
            loss = .5*diff@precision@diff-x@log_expit(u)-(m-x)@log_expit(-u)
            grad = precision@diff+[score.sum(), score@v]
            return loss, grad

        fit = minimize(objective, mu, jac=True, method="BFGS", tol=1e-9)
        if not np.isfinite(fit.fun) or np.linalg.norm(fit.jac) > 1e-5:
            raise ArithmeticError("Logistic MAP did not converge")
        t = fit.x
        v = np.exp(t[1])*self.z
        p = expit(t[0]+v)
        mat = np.column_stack((np.ones_like(v), v))
        h = precision+mat.T@((m*p*(1-p))[:, None]*mat)
        h[1, 1] += (m*p-x)@v
        if np.linalg.eigvalsh(h)[0] <= 0:
            h += 1e-4*np.eye(2)
        np.linalg.cholesky(h)
        return t, np.linalg.inv(h)

    def _prior(self, t):
        def component(norm, mu, precision):
            r = t-mu
            return norm-.5*np.einsum("...i,ij,...j->...", r, precision, r)

        h, v = (component(*args) for args in self.components)
        total = np.logaddexp(h, v)
        return total, np.exp(h-total)

    def _data(self, x, m):
        x, m = _counts(x, m)
        if len(x) != self.size:
            raise ValueError("Mismatched number of doses")
        return x, m

    def posterior(self, x, m, backend=None):
        if native.use_c(self, backend):
            return native.blrm_posterior_c(self, x, m)
        x, m = self._data(x, m)
        lp = self._base + self.log_p_grid@x + self.log_1mp_grid@(m-x)
        weights = np.exp(lp-lp.max())
        stats = ((weights/weights.sum())@self._summary).clip(0, 1)
        mean, od, tail = np.split(stats[:-1], 3)
        return dict(mean=mean, overdose_prob=od, safety_tail=tail, w_hist=float(stats[-1]))

    def mcmc_posterior(self, x, m, n_draws=3000, burn_in=1000, n_chains=2, rng=None, backend=None):
        if native.use_c(self, backend):
            return native.blrm_mcmc_posterior_c(self, x, m, n_draws, burn_in, n_chains, rng)
        start = perf_counter()
        x, m = self._data(x, m)
        if min(n_draws, n_chains) < 1 or burn_in < 0:
            raise ValueError("Invalid chain length or count")
        rng = np.random.default_rng(rng)
        center, cov = self._fit(x, m, self.mu_v, self.cov_v)
        chol = np.linalg.cholesky(cov)
        steps = burn_in+n_draws
        proposals = rng.standard_normal((steps, n_chains, 2))@chol.T*(2.38/np.sqrt(2))
        log_u = -rng.exponential(size=(steps, n_chains))

        def density(t):
            u = t[:, :1]+np.exp(t[:, 1:])*self.z
            return self._prior(t)[0]+log_expit(u)@x+log_expit(-u)@(m-x)

        state = center+rng.standard_normal((n_chains, 2))@chol.T
        value = density(state)
        samples = np.empty((n_draws, n_chains, 2))
        accepted = 0
        for i, jump in enumerate(proposals):
            candidate = state+jump
            new = density(candidate)
            take = log_u[i] < new-value
            accepted += np.count_nonzero(take)
            state[take], value[take] = candidate[take], new[take]
            if i >= burn_in:
                samples[i-burn_in] = state
        t = samples.reshape(-1, 2)
        p = expit(t[:, :1]+np.exp(t[:, 1:])*self.z)
        return dict(mean=p.mean(0), overdose_prob=(p > self.overdose_cutoff).mean(0),
                    safety_tail=(p > self.phi).mean(0), w_hist=float(self._prior(t)[1].mean()),
                    accept_rate=accepted/(steps*n_chains), elapsed_ms=1000*(perf_counter()-start))

    def _select(self, post, eligible, fallback):
        safe = eligible & (post["overdose_prob"] <= self.ewoc_prob)
        ids = np.flatnonzero(eligible if fallback and not safe.any() else safe)
        if not ids.size:
            return -1
        return int(ids[np.argmin(abs(post["mean"][ids]-self.phi))])

    def step(self, c, x, m, eliminated, backend=None):
        if native.use_c(self, backend):
            return native.blrm_step_c(self, c, x, m, eliminated)
        post = self.posterior(x, m, backend="python")
        return self._decision(c, m, eliminated, post)

    def _decision(self, c, m, eliminated, post):
        for k in (0, c):
            if m[k] >= 3 and post["safety_tail"][k] >= self.tau_elim:
                eliminated[k:] = True
        if eliminated[0]:
            return -1
        if eliminated[c]:
            return c-1
        k = self._select(post, ~eliminated & (np.arange(self.size) <= c+1), False)
        return k if k >= 0 else max(c-1, 0)

    def finish(self, x, m, eliminated, backend=None):
        post = self.posterior(x, m, backend=backend)
        eligible = ~eliminated & (np.asarray(m) > 0)
        k = -1 if eliminated[0] else self._select(post, eligible, True)
        return dict(mtd=k, final_w_hist=post["w_hist"])


def simulate_blrm(p_true, hist_x, hist_m, phi=.30, U=None, *, ncohort=8,
                  cohort_size=3, start=0, rng=None, **options):
    return simulate(BLRM(hist_x, hist_m, phi, **options), p_true, U,
                    ncohort, cohort_size, start, rng)

