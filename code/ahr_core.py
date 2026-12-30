"""ahr_core.py -- problems, boundary operators and optimisers used in the AHR study.

All first-order methods evaluate the objective only at points of the shell
    A = { x : R_in <= ||x|| <= R_out }.
The audit therefore counts four different things and never mixes them:
    infeasible  evaluated points outside A (tolerance 1e-9)
    contact     descent steps whose raw proposal x + s*d leaves A, counted in the
                same way for every operator (Proj projects, the others clip)
    cap         steps longer than s_max (relative tolerance 1e-9)
    dip         steps whose straight segment passes below R_in although both end
                points are feasible
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process, set before NumPy loads
import math
from collections import namedtuple
import numpy as np

EPS = 1e-10         # safety margin of the geometric operators (a length), far above rounding errors
STAG_TOL = 1e-6     # stagnation tolerance (objective units)
FEAS_TOL = 1e-9
PATIENCE, ESC_LEN = 15, 12
AHR = dict(ema=0.70, curv="alternate", shorten="reversal")        # frozen before the study
AIMD = dict(lam0=0.50, inc=0.25, dec=0.30, soft=0.80, ema=0.70)   # earlier rule, kept as ablation
ROOT_SEED = 20261230                # instances of the study; development used another root seed

Shell = namedtuple("Shell", "r_in r_out s_max alpha0 lr")
MAIN = Shell(3.80, 4.00, 0.20, 0.60, 0.08)
ENG = Shell(0.95, 1.00, 0.05, 0.15, 0.02)   # MAIN scaled by 1/4

STAGE = dict(tune=1, test=2, sens=3, escape=4, eng_tune=5, eng=6, pca=7, timing=8, verify=9)


def rng_for(stage, prob, D, run, purpose):
    """Independent stream for every (stage, problem, dimension, run, purpose)."""
    key = (STAGE[stage], prob, D, run, purpose)
    return np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=key))


def escape_rngs(stage, prob, D, run):
    """Fresh copies of the escape streams; every method of a run receives the same numbers."""
    return tuple(rng_for(stage, prob, D, run, p) for p in (11, 12, 13))


def _norm(v):
    return math.sqrt(float(np.dot(v, v)))


# ----------------------------------------------------------------------------
# Oracle and audit
# ----------------------------------------------------------------------------
class BudgetReached(Exception):
    pass


class Oracle:
    def __init__(self, f, g, max_fe, sh, history=False):
        self._f, self._g, self.max_fe, self.sh = f, g, max_fe, sh
        self.fe = self.ge = self.infeasible = 0
        self.best, self.x_best = math.inf, None
        self.hist = np.full(max_fe, np.nan) if history else None

    def f(self, x):
        if self.fe >= self.max_fe:
            raise BudgetReached
        v = float(self._f(x))
        r = _norm(x)
        if self.sh.r_in - FEAS_TOL <= r <= self.sh.r_out + FEAS_TOL:
            if v < self.best:
                self.best, self.x_best = v, x.copy()
        else:
            self.infeasible += 1
        if self.hist is not None:
            self.hist[self.fe] = self.best
        self.fe += 1
        return v

    def g(self, x):
        self.ge += 1
        return self._g(x)


class Audit:
    def __init__(self, sh):
        self.sh = sh
        self.descent = self.contact = self.cap = self.dip = self.steps = 0
        self.max_step = self.max_dip = 0.0

    def proposal(self, x, d, s):
        """Does the raw proposal x + s*d/|d| leave the shell?"""
        n = _norm(d)
        self.descent += 1
        if n > 1e-12:
            r = _norm(x + (s / n) * d)
            self.contact += int(r > self.sh.r_out or r < self.sh.r_in)

    def move(self, x, y):
        self.steps += 1
        d = y - x
        n2 = float(np.dot(d, d))
        n = math.sqrt(n2)
        self.max_step = max(self.max_step, n)
        self.cap += int(n > self.sh.s_max * (1.0 + 1e-9))
        if n2 > 0.0:
            t = min(1.0, max(0.0, -float(np.dot(x, d)) / n2))
            low = _norm(x + t * d)
            if low < self.sh.r_in - FEAS_TOL:
                self.dip += 1
                self.max_dip = max(self.max_dip, self.sh.r_in - low)


class NoAudit:
    descent = contact = cap = dip = steps = 0
    max_step = max_dip = 0.0

    def proposal(self, x, d, s): pass
    def move(self, x, y): pass


# ----------------------------------------------------------------------------
# Boundary operators
# ----------------------------------------------------------------------------
def project(y, sh):
    r = _norm(y)
    if r > sh.r_out:
        return y * (sh.r_out / r)
    if r < sh.r_in:
        return y * (sh.r_in / max(r, 1e-12))
    return y


def euclid_step(x, d, s, sh):
    n = _norm(d)
    if n < 1e-12:
        return x.copy()
    return project(x + (s / n) * d, sh)


def chord_angle(r, rt, s):
    den = 4.0 * r * rt
    q = (s * s - (r - rt) ** 2) / den if den > 1e-18 else 0.0
    return 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, q))))


def retract(x, d, s, lam, sh, r_goal=None, rule=None):
    """Homotopy retraction R_lambda, -1 <= lam <= 1. Returns x_new, unit tangent, rho, clipped.
    lam = -1: no tangential motion, 0: Riemannian arc, 1: chord step of length s. If a WallRule
    is given, it sets the weight of clipped steps, and lam is used for all others."""
    n = _norm(d)
    if n < 1e-12 or s < 1e-12:
        return x.copy(), None, 0.0, False
    r = _norm(x)
    xh = x / max(r, 1e-12)
    u = d / n
    dr = float(np.dot(u, xh))
    tv = u - dr * xh
    rho = _norm(tv)
    lo, hi = sh.r_in + EPS, sh.r_out - EPS
    if r_goal is None:
        raw = r + s * dr
        rt = min(hi, max(lo, raw))
        clipped = abs(rt - raw) > 1e-12
        frac = rho
    else:
        rt = min(hi, max(lo, r + max(-s, min(s, r_goal - r))))
        clipped = False
        frac = math.sqrt(max(0.0, 1.0 - ((rt - r) / s) ** 2))
    if rho < 1e-6:
        return xh * rt, None, 0.0, clipped
    tau = tv / rho
    t_ch = chord_angle(r, rt, s)
    t_ri = min(s * frac / max(r, 1e-12), t_ch)
    if rule is not None and clipped:
        lam = rule.weight(tau, r, t_ri, t_ch)
    th = (1.0 - lam) * t_ri + lam * t_ch if lam >= 0.0 else (1.0 + lam) * t_ri
    return rt * (math.cos(th) * xh + math.sin(th) * tau), tau, rho, clipped


class WallRule:
    """AHR: chooses the arc on an active wall from quantities that are already known.

    The curvature of f along the wall is estimated from the last step with the two
    Barzilai-Borwein quotients in turn, applied to tangential gradients. The arc of the new step is
    the minimiser of the resulting quadratic model, limited by the chord step. It may be shorter than
    the Riemannian arc only if the running alignment of successive tangents is negative."""

    def __init__(self, opt=AHR):
        self.opt = opt
        self.reset()

    def reset(self):
        self.x = self.gt = self.prev = self.curv = None
        self.k, self.a, self.lam = 0, 0.0, 0.0

    def observe(self, x, g):
        xh = x / max(_norm(x), 1e-12)
        gt = g - float(np.dot(g, xh)) * xh
        if self.x is not None:
            u = x - self.x
            u = u - float(np.dot(u, xh)) * xh
            y = gt - self.gt + float(np.dot(self.gt, xh)) * xh
            uu, uy = float(np.dot(u, u)), float(np.dot(u, y))
            if uu > 1e-300:
                self.k += 1
                second = self.opt["curv"] == "second" or (self.opt["curv"] == "alternate" and self.k % 2 == 0)
                self.curv = float(np.dot(y, y)) / uy if second and uy > 1e-300 else uy / uu
        self.x, self.gt = x, gt

    def weight(self, tau, r, t_ri, t_ch):
        slope = float(np.dot(self.gt, tau))
        self.lam = 0.0
        if self.curv is not None and slope < 0.0:
            mode = self.opt["shorten"]
            low = 0.0 if mode == "always" or (mode == "reversal" and self.a < 0.0) else t_ri
            t = t_ch if self.curv <= 0.0 else min(t_ch, max(low, -slope / (self.curv * r)))
            if t < t_ri:
                self.lam = t / t_ri - 1.0
            elif t_ch > t_ri:
                self.lam = (t - t_ri) / (t_ch - t_ri)
        return self.lam

    def align(self, tau):
        if self.prev is not None:
            self.a = self.opt["ema"] * self.a + (1.0 - self.opt["ema"]) * float(np.dot(self.prev, tau))
        self.prev = tau


def geometric_escape(x, xi, rem, r_goal, sh, rng):
    r = _norm(x)
    xh = x / max(r, 1e-12)
    t = xi - float(np.dot(xi, xh)) * xh
    if _norm(t) < 1e-8:
        z = rng.normal(size=x.size)
        t = z - float(np.dot(z, xh)) * xh
    h = 0.5 * sh.s_max
    dr = max(-h, min(h, (r_goal - r) / rem))
    return retract(x, t, sh.s_max, 1.0, sh, r_goal=r + dr)[0]


class Escape:
    """Stagnation-triggered escape shared by all first-order methods."""

    def __init__(self, sh, rngs, geometric, mode="full"):
        self.sh, self.geometric, self.mode = sh, geometric, mode
        self.rd, self.rr, self.rs = rngs
        self.rem, self.xi, self.goal = 0, None, 0.0

    def start(self, D):
        self.xi = self.rd.normal(size=D)
        if self.mode == "sub":                       # half of the coordinates
            keep = self.rs.choice(D, size=max(1, D // 2), replace=False)
            m = np.zeros(D)
            m[keep] = 1.0
            self.xi = self.xi * m
        self.goal = self.rr.uniform(self.sh.r_in + EPS, self.sh.r_out - EPS)
        self.rem = ESC_LEN

    def step(self, x):
        if self.geometric:
            y = geometric_escape(x, self.xi, self.rem, self.goal, self.sh, self.rd)
        else:
            y = euclid_step(x, self.xi, self.sh.s_max, self.sh)
        self.rem -= 1
        return y


# ----------------------------------------------------------------------------
# Optimisers
# ----------------------------------------------------------------------------
class Base:
    """Base optimiser: turns gradients into (direction, step length)."""

    def __init__(self, kind, sh, sm):
        self.kind, self.sh, self.sm = kind, sh, sm
        self.reset()

    def reset(self):
        self.j, self.k = 1, 0
        self.q = self.m = self.w = 0.0
        self.xp = self.gp = None

    def __call__(self, g, x):
        sh = self.sh
        if self.kind == "bb":                        # Barzilai-Borwein, no line search
            n, s = _norm(g), sh.s_max
            if self.xp is not None and n > 1e-300:
                sv, yv = x - self.xp, g - self.gp
                sy = float(np.dot(sv, yv))
                if sy > 1e-300:                      # BB1 and BB2 in turn
                    al = float(np.dot(sv, sv)) / sy if self.k % 2 else sy / float(np.dot(yv, yv))
                    s = min(sh.s_max, self.sm * al * n)
            self.k += 1
            self.xp, self.gp = x, g
            return -g, s
        if self.kind == "adam":
            self.k += 1
            self.m = 0.9 * self.m + 0.1 * g
            self.w = 0.999 * self.w + 0.001 * (g * g)
            mh = self.m / (1.0 - 0.9 ** self.k)
            wh = self.w / (1.0 - 0.999 ** self.k)
            d = -(self.sm * sh.lr) * mh / (np.sqrt(wh) + 1e-8)
            return d, min(sh.s_max, _norm(d))
        s = min(sh.s_max, self.sm * sh.alpha0 / self.j ** 0.7)
        self.j += 1
        if self.kind == "gd":
            return -g, s
        n = _norm(g)                                 # normalised momentum
        self.q = 0.9 * self.q - (g / n if n > 1e-12 else 0.0 * g)
        return self.q, s


def run_wrapped(orc, x0, base, wrapper, sh, sm=1.0, rngs=None, lam=None, ahr=AHR,
                escape="full", audit=True):
    """base in {gd, mom, adam, bb}; wrapper in {proj, riem, chord, fix, ahr, extend, aimd}.
    'fix' uses the constant lambda given in lam, 'extend' is AHR that never shortens the arc and
    'aimd' is the earlier rule that raises and lowers lambda by fixed amounts. sm multiplies alpha0 (gd, mom), the Adam
    rate or the Barzilai-Borwein step. Proj with bb is the projected Barzilai-Borwein method."""
    D = x0.size
    aud = Audit(sh) if audit else NoAudit()
    geom, aimd = wrapper != "proj", wrapper == "aimd"
    rule = WallRule({**ahr, "shorten": "never"} if wrapper == "extend" else ahr) if wrapper in ("ahr", "extend") else None
    lam_t = {"chord": 1.0, "aimd": AIMD["lam0"], "fix": lam}.get(wrapper, 0.0)
    opt = Base(base, sh, sm)
    esc = Escape(sh, rngs, geom, "full" if escape == "none" else escape)
    lam_sum = lam_n = 0
    stag, prev, a = 0, None, 0.0
    x = x0.copy()
    try:
        f_loc = f_prev = orc.f(x)
        while True:
            if esc.rem > 0:
                y = esc.step(x)
                aud.move(x, y)
                x = y
                fv = orc.f(x)
                if esc.rem == 0:
                    f_loc = f_prev = fv
                    opt.reset()
                    stag, prev, a = 0, None, 0.0
                    if aimd:
                        lam_t = AIMD["lam0"]
                    if rule is not None:
                        rule.reset()
                continue
            if stag > PATIENCE and escape != "none":
                esc.start(D)
                stag = 0
                continue
            g = orc.g(x)
            d, s = opt(g, x)
            aud.proposal(x, d, s)
            if rule is not None:
                rule.observe(x, g)
            if geom:
                y, tau, rho, clipped = retract(x, d, s, lam_t, sh, rule=rule)
            else:
                y, tau, rho, clipped = euclid_step(x, d, s, sh), None, 0.0, False
            aud.move(x, y)
            x = y
            fv = orc.f(x)
            if rule is not None and tau is not None:
                rule.align(tau)
                if clipped:
                    lam_sum += rule.lam
                    lam_n += 1
            if aimd:
                if tau is not None:
                    if prev is not None:
                        a = AIMD["ema"] * a + (1.0 - AIMD["ema"]) * float(np.dot(prev, tau))
                    prev = tau
                if clipped:
                    lam_sum += lam_t
                    lam_n += 1
                    if fv >= f_prev:
                        lam_t = max(0.0, lam_t * AIMD["dec"])
                    elif a > 0.0:
                        lam_t = min(1.0, lam_t + AIMD["inc"] * a)
                    else:
                        lam_t = max(0.0, lam_t * AIMD["soft"])
            f_prev = fv
            if fv < f_loc - STAG_TOL:
                f_loc, stag = fv, 0
            else:
                stag += 1
    except BudgetReached:
        pass
    return aud, (lam_sum / lam_n if lam_n else math.nan)


def run_rcg(orc, x0, sh, sm=1.0, rngs=None, audit=True):
    """Fixed-schedule Riemannian conjugate gradient (PR+), lambda = 0, same escapes."""
    aud = Audit(sh) if audit else NoAudit()
    esc = Escape(sh, rngs, True)
    stag, j, pg, pp = 0, 1, None, None
    x = x0.copy()
    try:
        f_loc = orc.f(x)
        while True:
            if esc.rem > 0:
                y = esc.step(x)
                aud.move(x, y)
                x = y
                fv = orc.f(x)
                if esc.rem == 0:
                    f_loc, pg, pp, stag, j = fv, None, None, 0, 1
                continue
            if stag > PATIENCE:
                esc.start(x.size)
                stag = 0
                continue
            s = min(sh.s_max, sm * sh.alpha0 / j ** 0.7)
            j += 1
            g = orc.g(x)
            xh = x / max(_norm(x), 1e-12)
            gr = float(np.dot(g, xh))
            gt = g - gr * xh
            p = -gt
            if pg is not None:
                tg = pg - float(np.dot(pg, xh)) * xh
                tp = pp - float(np.dot(pp, xh)) * xh
                beta = max(0.0, float(np.dot(gt, gt - tg)) / (float(np.dot(tg, tg)) + 1e-12))
                p = -gt + beta * tp
                if float(np.dot(p, gt)) >= 0.0:
                    p = -gt
            pg, pp = gt, p
            d = p - gr * xh
            aud.proposal(x, d, s)
            y = retract(x, d, s, 0.0, sh)[0]
            aud.move(x, y)
            x = y
            fv = orc.f(x)
            if fv < f_loc - STAG_TOL:
                f_loc, stag = fv, 0
            else:
                stag += 1
    except BudgetReached:
        pass
    return aud, math.nan


def run_slsqp(orc, x0, sh, rng):
    """Restarted SLSQP. It may evaluate points outside the shell and has no step cap, so it
    is a reference for the relaxed problem and not a competitor under the same rules."""
    from scipy.optimize import minimize
    cons = ({"type": "ineq", "fun": lambda z: sh.r_out ** 2 - z @ z, "jac": lambda z: -2.0 * z},
            {"type": "ineq", "fun": lambda z: z @ z - sh.r_in ** 2, "jac": lambda z: 2.0 * z})
    x = x0.copy()
    try:
        while True:
            res = minimize(orc.f, x, jac=orc.g, constraints=cons, method="SLSQP",
                           options=dict(maxiter=500, ftol=1e-12))
            z = np.asarray(res.x, dtype=float)
            if np.all(np.isfinite(z)) and _norm(z) > 1e-9:
                orc.f(project(z, sh))
            x = shell_point(rng, x0.size, sh.r_in, sh.r_out)
    except BudgetReached:
        pass
    return NoAudit(), math.nan


# ----------------------------------------------------------------------------
# Problems
# ----------------------------------------------------------------------------
def shell_point(rng, D, a, b):
    v = rng.normal(size=D)
    v /= _norm(v)
    if b - a < 1e-12:
        return v * b
    return v * b * rng.uniform((a / b) ** D, 1.0) ** (1.0 / D)


def haar(rng, D):
    Q, R = np.linalg.qr(rng.normal(size=(D, D)))
    s = np.sign(np.diag(R))
    s[s == 0.0] = 1.0
    return Q * s


# name, tag, rotated, position of the unconstrained minimiser
SYNTH = [
    ("Rot-Rastrig", "Ras", True, "interior"),
    ("Rot-Ackley", "Ack", True, "interior"),
    ("Rot-Levy", "Lev", True, "interior"),
    ("Rot-Ellips", "Ell", True, "interior"),
    ("Bnd-Rosenbr", "Ros", False, "outer wall"),
    ("Ext-Ellips", "Ext", True, "outside"),
    ("InB-Rosenbr", "InR", False, "inner wall"),
    ("Inn-Ellips", "Inn", True, "inner ball"),
]


def _shift_range(place, sh):
    t = sh.r_out - sh.r_in
    return {"interior": (sh.r_in + 0.4 * t, sh.r_out - 0.4 * t),
            "outer wall": (sh.r_out, sh.r_out), "outside": (1.125 * sh.r_out,) * 2,
            "inner wall": (sh.r_in, sh.r_in), "inner ball": (0.87 * sh.r_in,) * 2}[place]


def quadratic_on_sphere(w, sp, R):
    """Global minimum of sum w_i (z_i - sp_i)^2 on ||z|| = R (secular equation)."""
    from scipy.optimize import brentq
    wmin = float(w.min())

    def h(mu):
        return _norm(w * sp / (w + mu)) - R
    lo = -wmin * (1.0 - 1e-12)
    hi = 1.0
    while h(hi) > 0.0:
        hi *= 4.0
    mu = brentq(h, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500)
    z = w * sp / (w + mu)
    z *= R / _norm(z)
    return float(np.sum(w * (z - sp) ** 2))


def make_synth(idx, D, rng, sh):
    """Returns x0, f, grad, f_star. f_star is the exact constrained minimum."""
    name, _, rot, place = SYNTH[idx]
    x0 = shell_point(rng, D, sh.r_in, sh.r_out)
    s = shell_point(rng, D, *_shift_range(place, sh))
    Q = haar(rng, D) if rot else None
    two_pi = 2.0 * math.pi
    if name == "Rot-Rastrig":
        def f(x):
            z = (x - s) @ Q
            return 10.0 * D + float(np.sum(z * z - 10.0 * np.cos(two_pi * z)))

        def g(x):
            z = (x - s) @ Q
            return Q @ (2.0 * z + 10.0 * two_pi * np.sin(two_pi * z))
        return x0, f, g, 0.0
    if name == "Rot-Ackley":
        c0 = 20.0 + math.e

        def f(x):
            z = (x - s) @ Q
            r = math.sqrt(float(np.dot(z, z)) / D)
            return -20.0 * math.exp(-0.2 * r) - math.exp(float(np.sum(np.cos(two_pi * z))) / D) + c0

        def g(x):
            z = (x - s) @ Q
            r = math.sqrt(float(np.dot(z, z)) / D)
            e = math.exp(float(np.sum(np.cos(two_pi * z))) / D)
            a = 4.0 * math.exp(-0.2 * r) / (D * r) if r > 1e-12 else 0.0
            return Q @ (a * z + (two_pi / D * e) * np.sin(two_pi * z))
        return x0, f, g, 0.0
    if name == "Rot-Levy":
        c, pi = 0.625, math.pi

        def f(x):
            w = 1.0 + c * ((x - s) @ Q)
            v = w[:-1] - 1.0
            u = w[-1] - 1.0
            return (math.sin(pi * w[0]) ** 2
                    + float(np.sum(v * v * (1.0 + 10.0 * np.sin(pi * w[:-1] + 1.0) ** 2)))
                    + u * u * (1.0 + math.sin(two_pi * w[-1]) ** 2))

        def g(x):
            w = 1.0 + c * ((x - s) @ Q)
            v = w[:-1] - 1.0
            u = w[-1] - 1.0
            gw = np.zeros(D)
            gw[0] = pi * math.sin(two_pi * w[0])
            gw[:-1] += (2.0 * v * (1.0 + 10.0 * np.sin(pi * w[:-1] + 1.0) ** 2)
                        + v * v * 10.0 * pi * np.sin(2.0 * pi * w[:-1] + 2.0))
            gw[-1] += (2.0 * u * (1.0 + math.sin(two_pi * w[-1]) ** 2)
                       + u * u * two_pi * math.sin(4.0 * pi * w[-1]))
            return Q @ (c * gw)
        return x0, f, g, 0.0
    if name.endswith("Ellips"):
        w = np.logspace(0.0, 4.0, D)

        def f(x):
            z = (x - s) @ Q
            return float(np.sum(w * z * z))

        def g(x):
            return Q @ (2.0 * w * ((x - s) @ Q))
        fs = 0.0
        if place == "outside":
            fs = quadratic_on_sphere(w, s @ Q, sh.r_out)
        elif place == "inner ball":
            fs = quadratic_on_sphere(w, s @ Q, sh.r_in)
        return x0, f, g, fs

    def f(x):                                        # Rosenbrock, coefficient 10
        z = x - s + 1.0
        a, b = z[1:] - z[:-1] ** 2, 1.0 - z[:-1]
        return float(np.sum(10.0 * a * a + b * b))

    def g(x):
        z = x - s + 1.0
        a = z[1:] - z[:-1] ** 2
        o = np.zeros(D)
        o[:-1] = -40.0 * z[:-1] * a - 2.0 * (1.0 - z[:-1])
        o[1:] += 20.0 * a
        return o
    return x0, f, g, 0.0


# Simulated beamforming problems: name, tag, antennas, users, protected receivers, eta
BEAM = [
    ("BF20-Pure", "B20P", 10, 8, 0, 0.0), ("BF40-Pure", "B40P", 20, 8, 0, 0.0),
    ("BF64-Pure", "B64P", 32, 8, 0, 0.0), ("BF20-Sec", "B20S", 10, 8, 4, 0.05),
    ("BF40-Sec", "B40S", 20, 8, 4, 0.05), ("BF64-Sec", "B64S", 32, 8, 4, 0.05),
    ("BF20-Leak", "B20L", 10, 0, 20, 1.0), ("BF40-Leak", "B40L", 20, 0, 40, 1.0),
    ("BF64-Leak", "B64L", 32, 0, 64, 1.0),
]
NOISE, TAU = 0.1, 0.25


def _channels(rng, n, Nt):
    a, b = (rng.normal(scale=math.sqrt(0.5), size=(n, Nt)) for _ in range(2))
    return np.hstack([a, b]), np.hstack([-b, a])


def make_beam(idx, rng, sh):
    """Returns x0, f, grad, f_star (nan if unknown), metrics(x) -> (min user SNR, leakage) in dB.
    The -Leak problems minimise the mean leakage at a required minimum power, so the lower
    power limit (inner wall) is active and the optimum is the smallest eigenvector."""
    _, _, Nt, K, M, eta = BEAM[idx]
    D = 2 * Nt
    x0 = shell_point(rng, D, sh.r_in, sh.r_out)
    Cu = _channels(rng, K, Nt) if K else None
    Ce = _channels(rng, M, Nt) if M else None
    A = None
    if M:
        A = (Ce[0].T @ Ce[0] + Ce[1].T @ Ce[1]) / (NOISE * M)

    def snr(x):
        return ((Cu[0] @ x) ** 2 + (Cu[1] @ x) ** 2) / NOISE

    def f(x):
        v = 0.0
        if K:
            z = -snr(x) / TAU
            zm = float(z.max())
            v = TAU * (zm + math.log(float(np.mean(np.exp(z - zm)))))
        return v + eta * float(x @ A @ x) if M else v

    def g(x):
        o = np.zeros(D)
        if K:
            u, v = Cu[0] @ x, Cu[1] @ x
            z = -(u * u + v * v) / (NOISE * TAU)
            w = np.exp(z - z.max())
            w /= w.sum()
            o = -2.0 / NOISE * (Cu[0].T @ (w * u) + Cu[1].T @ (w * v))
        return o + 2.0 * eta * (A @ x) if M else o

    def metrics(x):
        a = 10.0 * math.log10(max(float(snr(x).min()), 1e-12)) if K else math.nan
        b = 10.0 * math.log10(max(float(x @ A @ x), 1e-12)) if M else math.nan
        return a, b
    fs = math.nan
    if not K:
        fs = eta * sh.r_in ** 2 * float(np.linalg.eigvalsh(A)[0])
    return x0, f, g, fs, metrics


PCA_SETS = ["BreastCancer", "Ionosphere", "Sonar", "Digits"]


def load_pca(name):
    from sklearn.datasets import load_breast_cancer, load_digits, fetch_openml
    if name == "BreastCancer":
        X = load_breast_cancer().data
    elif name == "Digits":
        X = load_digits().data
    else:                                            # a local copy of the features is used if there is one
        local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name + ".csv")
        if os.path.exists(local):
            X = np.loadtxt(local, delimiter=",")
        else:
            X = fetch_openml(data_id={"Ionosphere": 59, "Sonar": 40}[name], as_frame=False,
                             parser="auto").data
    X = np.asarray(X, dtype=float)
    sd = X.std(axis=0)
    X = X[:, sd > 1e-12]
    return np.ascontiguousarray((X - X.mean(axis=0)) / X.std(axis=0))


def make_pca(X, loss):
    n = X.shape[0]
    sq = np.sum(X * X, axis=1)
    s2 = float(np.median(np.sqrt(sq))) ** 2 / 2.0

    def parts(v):
        p = X @ v
        vv = float(v @ v)
        return p, vv, np.maximum(0.0, sq - (2.0 - vv) * p * p)

    def f(v):
        e = parts(v)[2]
        return float(np.mean(-np.expm1(-e / (2 * s2)))) if loss == "Welsch" else float(np.mean(np.log1p(e / s2)))

    def g(v):
        p, vv, e = parts(v)
        w = np.exp(-e / (2 * s2)) / (2 * s2) if loss == "Welsch" else 1.0 / (s2 + e)
        wp = w * p
        return (-2.0 * (2.0 - vv) * (X.T @ wp) + 2.0 * float(wp @ p) * v) / n
    return f, g


def gradient_error(f, g, x):
    h, ga = 1e-6, g(x)
    gn = np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(x.size)])
    return _norm(ga - gn) / max(1.0, _norm(ga))
