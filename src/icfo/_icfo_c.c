/* C11 dose-finding kernels. All indices are zero based. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

const char *icfo_compiler(void) {
  return __VERSION__;
}

static double add(double a, double b) {
  if (a < b) {
    double t = a;
    a = b;
    b = t;
  }
  return b == -INFINITY ? a : a + log1p(exp(b - a));
}
static double logsig(double x) { return -add(0, -x); }
double icfo_betaln(double a, double b) {
  return lgammal(a) + lgammal(b) - lgammal((long double)a + b);
}

static long double nonzero(long double x) {
  return fabsl(x) < 1e-300L ? copysignl(1e-300L, x) : x;
}
/* Modified Lentz, evaluated on the smaller side of the reflection point. */
static long double fraction(long double a, long double b, long double x) {
  long double c = 1, d = 1 / nonzero(1 - (a + b) * x / (a + 1)), h = d;
  for (int k = 1; k <= 100000; k++) {
    long double t = a + 2 * k;
    for (int odd = 0; odd <= 1; odd++) {
      long double u = odd ? -(a + k) * (a + b + k) * x / (t * (t + 1))
                          : k * (b - k) * x / ((t - 1) * t);
      d = 1 / nonzero(1 + u * d);
      c = nonzero(1 + u / c);
      long double v = c * d;
      h *= v;
      if (odd && fabsl(v - 1) <= 4 * LDBL_EPSILON)
        return h;
    }
  }
  return NAN;
}
static double beta_tail(double a, double b, double x, int upper, double lb) {
  if (!(a > 0 && b > 0 && x >= 0 && x <= 1))
    return NAN;
  if (x == 0 || x == 1)
    return upper ? 1 - x : x;
  int flip = x > (a + 1) / (a + b + 2);
  long double l = a * logl(x) + b * log1pl(-x) - lb;
  long double p =
      expl(l) * (flip ? fraction(b, a, 1.L - x) / b : fraction(a, b, x) / a);
  // A tiny shape can put nearly all mass on the nominally smaller side.
  // Evaluate the requested tail directly to avoid subtracting near equals.
  if (upper != flip && p > .999L && x > .001 && x < .999)
    return expl(l) * (flip ? fraction(a, b, x) / a : fraction(b, a, 1.L - x) / b);
  return upper == flip ? p : 1 - p;
}
double icfo_betainc(double a, double b, double x) {
  return beta_tail(a, b, x, 0, icfo_betaln(a, b));
}
double icfo_betaincc(double a, double b, double x) {
  return beta_tail(a, b, x, 1, icfo_betaln(a, b));
}
static double lcdf(double a, double b, double lu, double lv, double lb) {
  double x = lu < -230 ? 0 : exp(lu);
  double p =
      lu > lv ? beta_tail(b, a, exp(lv), 1, lb) : beta_tail(a, b, x, 0, lb);
  if (p >= 1e-300 && lu >= -230)
    return log(p);
  double term = 1, total = 1;
  for (int k = 0; k < 10000; k++) {
    term *= x * ((a + b + k) / (a + 1 + k));
    total += term;
    if (term <= 1e-16 * total)
      return a * lu + b * lv - lb - log(a) + log(total);
  }
  return NAN;
}
typedef struct {
  double t, lw;
} Node;
typedef struct {
  int n;
  Node *nodes;
} Grid;
static Grid grids[128];
static int cursor;
static Node *nodes(int n) {
  for (int i = 0; i < 128; i++)
    if (grids[i].n == n)
      return grids[i].nodes;
  Node *v = malloc(sizeof(Node) * n);
  if (!v)
    return NULL;
  for (int i = 0; i < (n + 1) / 2; i++) {
    long double x = cosl(acosl(-1.L) * (i + .75L) / (n + .5L)), s = 0;
    for (int r = 0; r < 32; r++) {
      long double p = 1, q = 0;
      for (int j = 1; j <= n; j++) {
        long double t = p;
        p = ((2 * j - 1) * x * p - (j - 1) * q) / j;
        q = t;
      }
      s = n * (q - x * p) / (1 - x * x);
      long double dx = p / s;
      x -= dx;
      if (fabsl(dx) < 4 * LDBL_EPSILON)
        break;
    }
    double lw = -logl((1 - x * x) * s * s);
    v[i] = (Node){(1 - x) / 2, lw};
    v[n - i - 1] = (Node){(1 + x) / 2, lw};
  }
  Grid *g = &grids[cursor++ % 128];
  free(g->nodes);
  *g = (Grid){n, v};
  return v;
}
static double triangle(double l, double r, double a, double b, double c,
                       double d) {
  double ab = icfo_betaln(a, b), cd = icfo_betaln(c, d), shape = a + c;
  double base = -INFINITY, cut = 0, span = 0, power = 0;
  double count = fmax(96, 12 * sqrt(fmax(a + b, c + d)));
  if (l > .9) {
    base = triangle(.5, .5, a, b, c, d);
    span = log(.5) - log(r);
    count = fmax(count, 128);
  } else if (shape < 1e-4) {
    cut = fmin(log(l), -45 - log(fmax(1, fmax(b, d))));
    base = shape * cut - log(shape) - log(a) - ab - cd;
    span = log(l) - cut;
    if (!span)
      return base;
    count = fmax(count, 192);
  } else {
    power = fmax(4, ceil(6 / shape));
    count = fmax(count, 7 * sqrt(power * l / r));
  }
  if (count > 100000)
    return NAN;
  int n = (int)count;
  Node *v = nodes(n);
  if (!v)
    return NAN;
  for (int i = 0; i < n; i++) {
    double t = v[i].t, w = v[i].lw, u, z;
    if (l > .9) {
      z = log(.5) - span * t;
      u = log(-expm1(z));
      w += log(span) - u + z;
    } else if (!power) {
      u = cut + span * t;
      z = log(-expm1(u));
      w += log(span);
    } else {
      double lt = log(t);
      u = log(l) + power * lt;
      z = log(r - l * expm1(power * lt));
      w += log(power) - lt;
    }
    base = add(base, w + c * u + (d - 1) * z - cd + lcdf(a, b, u, z, ab));
  }
  return base;
}
typedef struct {
  double key[5], v[3];
  uint64_t epoch;
} Entry;
#define CAP 131072
static Entry cache[CAP];
static uint64_t epoch = 1;
void clear_cache(void) {
  ++epoch;
  for (int i = 0; i < 128; i++) {
    free(grids[i].nodes);
    grids[i] = (Grid){0, NULL};
  }
  cursor = 0;
}
static uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
void icfo_log_masses(double p, double a, double b, double c, double d,
                     double *lo, double *cross, double *hi) {
  double key[] = {p, a, b, c, d};
  uint64_t h = 0;
  for (int i = 0; i < 5; i++) {
    uint64_t u;
    memcpy(&u, key + i, 8);
    h = mix(h ^ u);
  }
  Entry *e = NULL;
  for (int i = 0; i < 32; i++) {
    e = &cache[(h + i) % CAP];
    if (e->epoch != epoch)
      break;
    if (!memcmp(key, e->key, sizeof key))
      goto found;
  }
  memcpy(e->key, key, sizeof key);
  e->epoch = epoch;
  e->v[0] = triangle(p, 1 - p, a, b, c, d);
  e->v[1] = lcdf(a, b, log(p), log(1 - p), icfo_betaln(a, b)) +
            lcdf(d, c, log(1 - p), log(p), icfo_betaln(d, c));
  e->v[2] = triangle(1 - p, p, d, c, b, a);
found:
  *lo = e->v[0];
  *cross = e->v[1];
  *hi = e->v[2];
}
double icfo_log_odds_ratio_joint4(double phi, const double *states,
                                  const double *logs, int n, int right) {
  double l = -INFINITY, r = l, h = l;
  for (int i = 0; i < n; i++)
    if (logs[i] != -INFINITY) {
      const double *s = states + 4 * i;
      double a, b, c;
      icfo_log_masses(phi, s[0], s[1], s[2], s[3], &a, &b, &c);
      l = add(l, a + logs[i]);
      r = add(r, b + logs[i]);
      h = add(h, c + logs[i]);
    }
  double ans = (add(l, r) - h) + (l - add(r, h));
  return right ? ans : -ans;
}

#define MAXJ 256
typedef int32_t I;
void icfo_pava_isotonic(const double *v, const double *w, int n, double *out) {
  double val[MAXJ], wt[MAXJ];
  int end[MAXJ], k = 0;
  for (int i = 0; i < n; i++) {
    double a = v[i], b = w[i];
    while (k && val[k - 1] > a) {
      --k;
      a = (val[k] * wt[k] + a * b) / (wt[k] + b);
      b += wt[k];
    }
    val[k] = a;
    wt[k] = b;
    end[k++] = i;
  }
  for (int i = 0, t = 0; i < k; i++)
    while (t <= end[i])
      out[t++] = val[i];
}
int icfo_select_mtd_icfo(double phi, const double *v, const double *w,
                         const I *m, const I *elim, int j) {
  if (elim[0])
    return -1;
  double a[MAXJ], b[MAXJ], best = INFINITY;
  int idx[MAXJ], n = 0, k = -1;
  for (int i = 0; i < j; i++)
    if (m[i] && !elim[i]) {
      a[n] = v[i];
      b[n] = w[i];
      idx[n++] = i;
    }
  icfo_pava_isotonic(a, b, n, a);
  for (int i = 0; i < n; i++) {
    double dist = fabs(a[i] + 1e-10 * (idx[i] + 1) - phi);
    if (dist < best) {
      best = dist;
      k = idx[i];
    }
  }
  return k;
}
int icfo_select_mtd_cfo(double phi, const I *x, const I *m, const I *elim,
                        int j, double tau) {
  double v[MAXJ], w[MAXJ];
  I mask[MAXJ];
  int unsafe = 0;
  for (int i = 0; i < j; i++) {
    double a = x[i] + phi, b = (m[i] - x[i]) + (1 - phi), t = m[i] + 1.;
    if (m[i] >= 3 && icfo_betaincc(a, b, phi) >= tau)
      unsafe = 1;
    mask[i] = elim[i] || unsafe;
    v[i] = a / t;
    w[i] = 1 / (a * b / (t * t * (t + 1)));
  }
  return icfo_select_mtd_icfo(phi, v, w, m, mask, j);
}
int icfo_select_mtd_boin(double phi, const I *x, const I *m, const I *elim,
                         int j) {
  double v[MAXJ], w[MAXJ];
  for (int i = 0; i < j; i++) {
    double t = m[i] + .1;
    v[i] = (x[i] + .05) / t;
    w[i] = t * t * (m[i] + 1.1) / ((x[i] + .05) * (m[i] - x[i] + .05));
  }
  return icfo_select_mtd_icfo(phi, v, w, m, elim, j);
}
/* Pair tables have two planes (L/R or escalation/de-escalation).
   History rows contain informative beta shapes and capped sample size. */
typedef struct {
  int j, stride, guard, safety, pava, ng;
  double phi, tau, pg, pl, ewoc;
  const double *hist, *table, *base, *lp, *lq, *summary;
} Design;
typedef struct {
  double on, off;
} Weight;
static Weight weight(double p, double evidence) {
  if (!p)
    return (Weight){-INFINITY, 0};
  if (p == 1)
    return (Weight){0, -INFINITY};
  double z = log(p / (1 - p)) + evidence;
  return (Weight){logsig(z), logsig(-z)};
}
typedef struct {
  double a, b, u, v;
  Weight local;
} Dose;
static Weight evidence(const Design *s, const I *x, const I *m, Dose *q) {
  double total = 0, p = s->phi;
  for (int i = 0; i < s->j; i++) {
    Dose *t = q + i;
    t->u = p + x[i];
    t->v = (1 - p) + (m[i] - x[i]);
    t->a = t->u;
    t->b = t->v;
    t->local = weight(0, 0);
    if (!s->hist || !s->hist[3 * i + 2])
      continue;
    const double *h = s->hist + 3 * i;
    t->a = h[0] + x[i];
    t->b = h[1] + (m[i] - x[i]);
    double lr = 0;
    if (m[i]) {
      lr = (icfo_betaln(t->a, t->b) - icfo_betaln(h[0], h[1])) -
           (icfo_betaln(t->u, t->v) - icfo_betaln(p, 1 - p));
      if (s->pl == 1)
        total += lr;
      else if (s->pl)
        total += add(log(s->pl) + lr, log1p(-s->pl));
    }
    t->local = weight(s->pl, lr);
  }
  return weight(s->pg, total);
}
void icfo_posterior_c(const Design *s, const I *x, const I *m, double *out) {
  Dose q[MAXJ];
  Weight g = evidence(s, x, m, q);
  for (int i = 0; i < s->j; i++, out += 3) {
    Dose t = q[i];
    double w = exp(g.on + t.local.on), off = exp(add(g.off, g.on + t.local.off));
    double r = exp(g.on) * exp(t.local.on);
    out[0] = r * (t.a / (t.a + t.b)) + (1 - r) * (t.u / (m[i] + 1.));
    out[1] = w * icfo_betaincc(t.a, t.b, s->phi) +
             off * icfo_betaincc(t.u, t.v, s->phi);
    out[2] = w * s->hist[3 * i + 2];
  }
}
static int vote(const Design *s, const I *m, Dose *q, Weight g, int k,
                int right) {
  Dose a = q[k], b = q[k + 1];
  Weight x = a.local, y = b.local;
  double logs[] = {g.on + x.on + y.on, g.on + x.on + y.off, g.on + x.off + y.on,
                   add(g.off, g.on + x.off + y.off)};
  double states[] = {a.a, a.b, b.a, b.b, a.a, a.b, b.u, b.v,
                     a.u, a.v, b.a, b.b, a.u, a.v, b.u, b.v};
  double val = icfo_log_odds_ratio_joint4(s->phi, states, logs, 4, right);
  double threshold =
      s->table[s->stride ? (right * s->stride + m[k]) * s->stride + m[k + 1] : right];
  if (isnan(val) || isnan(threshold))
    return -1;
  // Unborrowed calibration states recur exactly at the threshold.
  if (logs[0] == -INFINITY && logs[1] == -INFINITY && logs[2] == -INFINITY &&
      fabs(val - threshold) < 1e-11)
    return 0;
  return val > threshold;
}
static int eliminate(int j, int c, I *e, int unsafe) {
  if (unsafe)
    for (int i = c; i < j; i++)
      e[i] = 1;
  return e[0] ? -1 : (e[c] ? c - 1 : c);
}
static void screen_icfo(const Design *s, const I *m, I *e, const Dose *q, Weight g) {
  for (int i = 0; i < s->j; i++) {
    if (e[i] || m[i] < 3)
      continue;
    Dose a = q[i];
    double tail = icfo_betaincc(a.u, a.v, s->phi);
    double w = exp(g.on + a.local.on),
           off = exp(add(g.off, g.on + a.local.off));
    if ((s->safety && tail >= s->tau) ||
        w * icfo_betaincc(a.a, a.b, s->phi) + off * tail >= s->tau) {
      eliminate(s->j, i, e, 1);
      break;
    }
  }
}
int icfo_step_c(const Design *s, int c, const I *x, const I *m, I *e) {
  Dose q[MAXJ];
  Weight g = evidence(s, x, m, q);
  double p = s->phi;
  if (s->hist)
    screen_icfo(s, m, e, q, g);
  else
    eliminate(s->j, c, e, m[c] >= 3 && icfo_betaincc(q[c].u, q[c].v, p) >= s->tau);
  if (e[0])
    return -1;
  if (e[c]) {
    while (e[c])
      c--;
    return c;
  }
  int guard = s->guard && m[c];
  double rate = guard ? (double)x[c] / m[c] : 0;
  int l = 0, r = 0;
  if (c && (!guard || rate > p))
    l = vote(s, m, q, g, c - 1, 0);
  if (c + 1 < s->j && !e[c + 1] && (!guard || rate < p))
    r = vote(s, m, q, g, c, 1);
  return l < 0 || r < 0 ? -2 : c + r - l;
}
int boin_step_c(const Design *s, int c, const I *x, const I *m, I *e) {
  int y = x[c], n = m[c];
  int k = eliminate(s->j, c, e,
                    n >= 3 && icfo_betaincc(1. + y, 1. + n - y, s->phi) > .95);
  if (k != c)
    return k;
  double rate = (double)y / n;
  const double *t = s->table + (s->stride ? c * s->stride + n : 0);
  if (rate < t[0] && c + 1 < s->j && !e[c + 1])
    return c + 1;
  return c && rate > t[s->stride ? s->j * s->stride : 1] ? c - 1 : c;
}
int icfo_finish_iv(const Design *s, const I *x, const I *m, const I *e,
                  double *out) {
  I screened[MAXJ];
  if (s->hist) {
    Dose q[MAXJ];
    Weight g = evidence(s, x, m, q);
    memcpy(screened, e, s->j * sizeof(I));
    screen_icfo(s, m, screened, q, g);
    e = screened;
    double v[MAXJ], w[MAXJ], sum = 0;
    int n = 0;
    out[0] = exp(g.on);
    for (int i = 0; i < s->j; i++) {
      Dose t = q[i];
      double cap = s->hist[3 * i + 2],
             r = out[i + 2] = out[0] * exp(t.local.on);
      if (cap && m[i]) {
        sum += r;
        n++;
      }
      double n1 = t.a + t.b, n0 = m[i] + 1.;
      double mu1 = t.a / n1, mu0 = t.u / n0, delta = mu1 - mu0;
      double v1 = t.a * t.b / (n1 * n1 * (n1 + 1));
      double v0 = t.u * t.v / (n0 * n0 * (n0 + 1));
      v[i] = r * mu1 + (1 - r) * mu0;
      w[i] = 1 / (r * v1 + (1 - r) * v0 + r * (1 - r) * delta * delta);
    }
    out[1] = n ? sum / n : NAN;
    if (s->pava)
      return icfo_select_mtd_icfo(s->phi, v, w, m, e, s->j);
  }
  return icfo_select_mtd_cfo(s->phi, x, m, e, s->j, s->tau);
}
void blrm_posterior_c(const Design *s, const I *x, const I *m, double *out,
                      double *work) {
  int j = s->j, n = 3 * j + 1;
  double peak = -INFINITY, total = 0;
  for (int i = 0; i < s->ng; i++) {
    double a = 0, b = 0;
    for (int k = 0; k < j; k++) {
      a += s->lp[i * j + k] * x[k];
      b += s->lq[i * j + k] * (m[k] - x[k]);
    }
    work[i] = s->base[i] + a + b;
    if (work[i] > peak)
      peak = work[i];
  }
  memset(out, 0, n * sizeof(double));
  for (int i = 0; i < s->ng; i++) {
    double w = exp(work[i] - peak);
    total += w;
    for (int k = 0; k < n; k++)
      out[k] += w * s->summary[i * n + k];
  }
  for (int k = 0; k < n; k++)
    out[k] = fmin(1, fmax(0, out[k] / total));
}
static int select_blrm(const Design *s, int c, const I *m, const I *e,
                       const double *post, int final) {
  int best = -1, any = -1;
  double d = INFINITY, f = INFINITY;
  for (int i = 0; i < s->j; i++)
    if (!e[i] && (final ? m[i] > 0 : i <= c + 1)) {
      double a = fabs(post[i] - s->phi);
      if (a < f) {
        any = i;
        f = a;
      }
      if (post[i + s->j] <= s->ewoc && a < d) {
        best = i;
        d = a;
      }
    }
  return best >= 0 ? best : final ? any : c ? c - 1 : 0;
}
static int blrm_step(const Design *s, int c, const I *m, I *e,
                     const double *post) {
  const double *tail = post + 2 * s->j;
  if (m[0] >= 3 && tail[0] >= s->tau)
    return eliminate(s->j, 0, e, 1);
  int k = eliminate(s->j, c, e, m[c] >= 3 && tail[c] >= s->tau);
  return k != c ? k : select_blrm(s, c, m, e, post, 0);
}
int blrm_step_c(const Design *s, int c, const I *x, const I *m, I *e,
                double *work) {
  double post[3 * MAXJ + 1];
  blrm_posterior_c(s, x, m, post, work);
  return blrm_step(s, c, m, e, post);
}

/* Per-call memoization keeps grid results isolated across different priors.
   Output rows contain x, m, mask, MTD, stop and (dose, next) pairs. */
#define BATCH                                                                  \
  const Design *s, int reps, int nc, int size, int start, const double *truth, \
      const double *u, I *rows, double *stats
static int batch(BATCH, int method) {
  int j = s->j, n = nc * size, slots = reps < 32 ? 0 : 8192;
  double *work = NULL, *memo = NULL;
  I *keys = NULL;
  if (method == 2) {
    work = malloc(sizeof(double) * s->ng);
    if (!work)
      return -1;
    if (slots) {
      memo = malloc(sizeof(double) * slots * (3 * j + 1));
      keys = calloc(slots * 2 * j, sizeof(I));
      if (!memo || !keys)
        slots = 0;
    }
  }
  int status = 0;
  for (int r = 0; r < reps;
       r++, rows += 3 * j + 2 + 2 * nc, stats += j + 2, u += j * n) {
    I *x = rows, *m = x + j, *e = m + j, *path = e + j + 2;
    int c = start;
    double buf[3 * MAXJ + 1], *post = buf;
    for (int i = 0; i < nc; i++) {
      path[2 * i] = c;
      for (int h = 0; h < size; h++)
        x[c] += u[c * n + m[c]++] < truth[c];
      if (method == 2) {
        if (slots) {
          uint64_t hash = 0;
          for (int k = 0; k < 2 * j; k++)
            hash = hash * 131 + x[k];
          int slot = mix(hash) % slots;
          I *key = keys + slot * 2 * j;
          post = memo + slot * (3 * j + 1);
          if (memcmp(key, x, 2 * j * sizeof(I))) {
            memcpy(key, x, 2 * j * sizeof(I));
            blrm_posterior_c(s, x, m, post, work);
          }
        } else
          blrm_posterior_c(s, x, m, post, work);
        c = blrm_step(s, c, m, e, post);
      } else
        c = method ? boin_step_c(s, c, x, m, e) : icfo_step_c(s, c, x, m, e);
      path[2 * i + 1] = c;
      if (c == -2) {
        status = -2;
        goto done;
      }
      if (c < 0)
        break;
    }
    if (method == 2) {
      e[j] = select_blrm(s, c, m, e, post, 1);
      stats[0] = post[3 * j];
    } else if (method == 1)
      e[j] = icfo_select_mtd_boin(s->phi, x, m, e, j);
    else
      e[j] = icfo_finish_iv(s, x, m, e, stats);
    e[j + 1] = e[0];
  }
done:
  free(keys);
  free(memo);
  free(work);
  return status;
}
#define RUN(k) return batch(s, reps, nc, size, start, truth, u, rows, stats, k)
int icfo_simulate_batch(BATCH) { RUN(0); }
int cfo_simulate_batch(BATCH) { RUN(0); }
int boin_simulate_batch(BATCH) { RUN(1); }
int blrm_simulate_batch(BATCH) { RUN(2); }

typedef struct {
  uint64_t s[4];
} RNG;
static uint64_t rot(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }
static double uniform(RNG *rng) {
  uint64_t *s = rng->s, v = rot(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rot(s[3], 45);
  return ((v >> 12) + .5) * 0x1p-52;
}
static void jump(RNG *rng, const double *chol, double scale, double *a,
                 double *b) {
  double r = scale * sqrt(-2 * log(uniform(rng))),
         t = 6.283185307179586 * uniform(rng);
  double x = r * cos(t), y = r * sin(t);
  *a += chol[0] * x;
  *b += chol[2] * x + chol[3] * y;
}
static double normal(const double *par, double a, double b) {
  double x = a - par[1], y = b - par[2];
  return par[0] -
         .5 * (x * (par[3] * x + par[4] * y) + y * (par[5] * x + par[6] * y));
}
static double density(int j, const I *x, const I *m, const double *z,
                      const double *prior, double a, double b, double *hist) {
  double h = normal(prior, a, b), v = normal(prior + 7, a, b), val = add(h, v),
         slope = exp(b);
  *hist = exp(h - val);
  for (int k = 0; k < j; k++)
    if (m[k]) {
      double u = a + slope * z[k];
      val += x[k] * logsig(u) + (m[k] - x[k]) * logsig(-u);
    }
  return val;
}
double blrm_mcmc_posterior_c(int j, const I *x, const I *m, const double *z,
                             const double *prior, const double *center,
                             const double *chol, double phi, double cutoff,
                             int draws, int burn, int chains, uint64_t seed,
                             double *out) {
  RNG rng;
  for (int i = 0; i < 4; i++)
    rng.s[i] = mix(seed += UINT64_C(0x9e3779b97f4a7c15));
  double accepted = 0;
  for (int ch = 0; ch < chains; ch++) {
    double a = center[0], b = center[1], hist;
    jump(&rng, chol, 1, &a, &b);
    double value = density(j, x, m, z, prior, a, b, &hist);
    for (int i = 0; i < burn + draws; i++) {
      double u = a, v = b, h;
      jump(&rng, chol, 2.38 / sqrt(2), &u, &v);
      double test = density(j, x, m, z, prior, u, v, &h);
      if (log(uniform(&rng)) < test - value) {
        a = u;
        b = v;
        hist = h;
        value = test;
        accepted++;
      }
      if (i >= burn) {
        double slope = exp(b);
        for (int k = 0; k < j; k++) {
          double p = 1 / (1 + exp(-a - slope * z[k]));
          out[k] += p;
          out[j + k] += p > cutoff;
          out[2 * j + k] += p > phi;
        }
        out[3 * j] += hist;
      }
    }
  }
  for (int k = 0; k <= 3 * j; k++)
    out[k] /= (double)draws * chains;
  return accepted / ((double)(burn + draws) * chains);
}
