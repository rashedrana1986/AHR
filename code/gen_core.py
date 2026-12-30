"""gen_core.py -- new problems, noisy gradients and two extra methods for the generalisation study.

ahr_core.py is imported unchanged. Nothing in this file was used to develop the rule of AHR.
"""
import ahr_core as C                      # first: sets one thread per process
import math
import numpy as np
from scipy.optimize import brentq

C.STAGE.update(gen_tune=21, gen=22, noise_tune=23, noise=24, geo=25, budget=26, real=27, gen_check=28)
_norm = C._norm


# ----------------------------------------------------------------------------
# New problem families. Every exact minimum value on the shell is known.
# "wall": the solution lies on a wall and the gradient there is not zero. For these four
# families the theory (Proposition 6) predicts a gain of AHR; for the other four it does not.
# ----------------------------------------------------------------------------
NEW = [("Griewank", "interior", False), ("Zakharov", "outer wall, zero gradient", False),
       ("Discus", "interior", False), ("PhaseRet", "interior", False),
       ("Ext-Cigar", "outer wall", True), ("Indef-Quad", "outer wall", True),
       ("Logistic", "outer wall", True), ("Inn-LSQ", "inner wall", True)]
NEW_NAMES = [p[0] for p in NEW]
OLD_NAMES = [p[0] for p in C.SYNTH]


def quad_on_sphere(A, b, R):
    """Global minimiser and value of 0.5 x'Ax - b'x on ||x|| = R (easy case of the secular equation)."""
    lam, U = np.linalg.eigh(A)
    c = U.T @ b
    lmin = float(lam[0])

    def h(mu):
        return _norm(c / (lam + mu)) - R
    scale = max(1.0, float(np.abs(lam).max()))
    lo, hi = -lmin + 1e-13 * scale, -lmin + scale
    while h(hi) > 0.0:
        hi = -lmin + 4.0 * (hi + lmin)
    if h(lo) < 0.0:
        raise RuntimeError("hard case of the secular equation")
    mu = brentq(h, lo, hi, xtol=1e-15 * scale, rtol=1e-14, maxiter=1000)
    z = c / (lam + mu)
    z *= R / _norm(z)
    x = U @ z
    return x, float(0.5 * x @ (A @ x) - b @ x)


def _logistic(X, y, l2=0.0):
    m = X.shape[0]
    Z = X * y[:, None]

    def f(x):
        return float(np.mean(np.logaddexp(0.0, -(Z @ x)))) + 0.5 * l2 * float(x @ x)

    def g(x):
        t = Z @ x
        s = np.exp(-np.logaddexp(0.0, t))              # 1 / (1 + exp(t))
        return -(Z.T @ s) / m + l2 * x

    def hess(x):
        t = Z @ x
        p = np.exp(-np.logaddexp(0.0, t) - np.logaddexp(0.0, -t))
        return (Z.T * p) @ Z / m + l2 * np.eye(x.size)
    return f, g, hess


def ball_minimum_convex(f, g, hess, D, R):
    """Minimum of a convex f on ||x|| <= R when the unconstrained minimiser lies outside.
    Solves grad f + mu x = 0 by Newton's method and ||x(mu)|| = R by bisection on log(mu)."""
    state = {"x": np.zeros(D)}

    def x_of(mu):
        x = state["x"].copy()
        for _ in range(200):
            r = g(x) + mu * x
            if _norm(r) < 1e-13 * max(1.0, mu * R):
                break
            p = -np.linalg.solve(hess(x) + mu * np.eye(D), r)
            F0, t = f(x) + 0.5 * mu * float(x @ x), 1.0
            while f(x + t * p) + 0.5 * mu * float((x + t * p) @ (x + t * p)) > F0 + 1e-4 * t * float(r @ p) and t > 1e-10:
                t *= 0.5
            x = x + t * p
        state["x"] = x
        return x
    hi = 1.0
    while _norm(x_of(hi)) > R:
        hi *= 4.0
    lo = hi
    while _norm(x_of(lo)) < R:
        lo /= 4.0
        if lo < 1e-12:
            raise RuntimeError("the minimiser lies inside the ball")
    mu = math.exp(brentq(lambda s: _norm(x_of(math.exp(s))) - R, math.log(lo), math.log(hi), xtol=1e-14, rtol=1e-14))
    x = x_of(mu)
    x = x * (R / _norm(x))
    return x, f(x)


def make_new(idx, D, rng, sh):
    """Returns x0, f, grad, f_star, x_star (one global minimiser on the shell)."""
    name = NEW_NAMES[idx]
    x0 = C.shell_point(rng, D, sh.r_in, sh.r_out)
    t = sh.r_out - sh.r_in
    mid = (sh.r_in + 0.4 * t, sh.r_out - 0.4 * t)
    if name == "Griewank":
        s, Q = C.shell_point(rng, D, *mid), C.haar(rng, D)
        c, root = 10.0, np.sqrt(np.arange(1.0, D + 1.0))

        def f(x):
            z = c * ((x - s) @ Q)
            return 1.0 + float(z @ z) / 4000.0 - float(np.prod(np.cos(z / root)))

        def g(x):
            z = c * ((x - s) @ Q)
            u = np.cos(z / root)
            left = np.concatenate([[1.0], np.cumprod(u[:-1])])
            right = np.concatenate([np.cumprod(u[::-1][:-1])[::-1], [1.0]])
            return c * (Q @ (z / 2000.0 + np.sin(z / root) / root * left * right))
        return x0, f, g, 0.0, s
    if name == "Zakharov":                               # normalised weights, minimiser on the outer wall
        s, Q = C.shell_point(rng, D, sh.r_out, sh.r_out), C.haar(rng, D)
        a = np.arange(1.0, D + 1.0)
        a = Q @ (a * (3.0 / _norm(a)))

        def f(x):
            z = x - s
            u = float(a @ z)
            return float(z @ z) + u ** 2 + u ** 4

        def g(x):
            z = x - s
            u = float(a @ z)
            return 2.0 * z + (2.0 * u + 4.0 * u ** 3) * a
        return x0, f, g, 0.0, s
    if name == "Discus":                                 # condition number 1e6
        s = C.shell_point(rng, D, *mid)
        q = rng.normal(size=D)
        q /= _norm(q)

        def f(x):
            z = x - s
            u = float(q @ z)
            return float(z @ z) + (1e6 - 1.0) * u * u

        def g(x):
            z = x - s
            return 2.0 * z + 2.0 * (1e6 - 1.0) * float(q @ z) * q
        return x0, f, g, 0.0, s
    if name == "PhaseRet":                               # recover x from squared linear measurements
        s = C.shell_point(rng, D, *mid)
        W = rng.normal(size=(8 * D, D))
        y = (W @ s) ** 2
        m = 8 * D

        def f(x):
            r = (W @ x) ** 2 - y
            return float(r @ r) / (4.0 * m)

        def g(x):
            p = W @ x
            return W.T @ ((p * p - y) * p) / m
        return x0, f, g, 0.0, s
    if name == "Ext-Cigar":                              # one flat direction, minimiser outside the shell
        s = C.shell_point(rng, D, 1.125 * sh.r_out, 1.125 * sh.r_out)
        q = rng.normal(size=D)
        q /= _norm(q)
        A = 2.0 * (1e3 * np.eye(D) + (1.0 - 1e3) * np.outer(q, q))
        b = A @ s
        xs, v = quad_on_sphere(A, b, sh.r_out)

        def f(x):
            z = x - s
            u = float(q @ z)
            return 1e3 * float(z @ z) + (1.0 - 1e3) * u * u

        def g(x):
            z = x - s
            return 2.0 * (1e3 * z + (1.0 - 1e3) * float(q @ z) * q)
        return x0, f, g, f(xs), xs
    if name == "Indef-Quad":                             # generalised trust-region problem, indefinite matrix
        M = rng.normal(size=(D, D))
        A = 10.0 * (M + M.T) / math.sqrt(2.0 * D)
        b = 2.0 * rng.normal(size=D) * sh.r_out / 4.0
        xs, v = quad_on_sphere(A, b, sh.r_out)

        def f(x):
            return 0.5 * float(x @ (A @ x)) - float(b @ x)

        def g(x):
            return A @ x - b
        return x0, f, g, f(xs), xs
    m = 5 * D
    if name == "Logistic":                               # norm-limited logistic regression, 2% wrong labels
        X = rng.normal(size=(m, D))
        w = C.shell_point(rng, D, 3.0 * sh.r_out, 3.0 * sh.r_out)
        y = np.where(X @ w >= 0.0, 1.0, -1.0) * np.where(rng.uniform(size=m) < 0.02, -1.0, 1.0)
        f, g, hess = _logistic(X, y)
        xs, v = ball_minimum_convex(f, g, hess, D, sh.r_out)
        return x0, f, g, v, xs
    # Inn-LSQ: least squares with correlated features, unconstrained solution inside the inner ball
    E = rng.normal(size=(m, D))
    X = np.empty_like(E)
    X[:, 0] = E[:, 0]
    for j in range(1, D):
        X[:, j] = 0.9 * X[:, j - 1] + math.sqrt(1.0 - 0.81) * E[:, j]
    w = C.shell_point(rng, D, 0.55 * sh.r_in, 0.55 * sh.r_in)
    y = X @ w + 0.1 * sh.r_in * rng.normal(size=m)
    A, b = X.T @ X / m, X.T @ y / m
    k = 0.5 * float(y @ y) / m
    xs, v = quad_on_sphere(A, b, sh.r_in)

    def f(x):
        return 0.5 * float(x @ (A @ x)) - float(b @ x) + k

    def g(x):
        return A @ x - b
    return x0, f, g, f(xs), xs


def make_problem(name, D, rng, sh):
    """x0, f, grad, f_star for an old or a new function."""
    if name in NEW_NAMES:
        return make_new(NEW_NAMES.index(name), D, rng, sh)[:4]
    return C.make_synth(OLD_NAMES.index(name), D, rng, sh)


def pid(name):
    """Number of the problem in the random keys; different for old and new functions."""
    return 300 + NEW_NAMES.index(name) if name in NEW_NAMES else OLD_NAMES.index(name)


# ----------------------------------------------------------------------------
# Real data: classification with a norm-limited linear model, gradients from mini-batches
# ----------------------------------------------------------------------------
REAL = ["BreastCancer", "Wine", "Digits"]
_DATA = {}


def load_real(name):
    if name not in _DATA:
        from sklearn.datasets import load_breast_cancer, load_digits, load_wine
        d = {"BreastCancer": load_breast_cancer, "Wine": load_wine, "Digits": load_digits}[name]()
        X = np.asarray(d.data, dtype=float)
        sd = X.std(axis=0)
        X = (X[:, sd > 1e-12] - X[:, sd > 1e-12].mean(axis=0)) / sd[sd > 1e-12]
        X = np.hstack([X, np.ones((len(X), 1))])
        _DATA[name] = np.ascontiguousarray(X), np.eye(d.target.max() + 1)[d.target]
    return _DATA[name]


def make_real(name, rng, sh):
    """Softmax regression. Returns x0, f, grad(x), grad(x, rows), number of rows."""
    X, Y = load_real(name)
    n, p = X.shape
    k = Y.shape[1]

    def f(x):
        S = X @ x.reshape(p, k)
        mx = S.max(axis=1, keepdims=True)
        return float(np.mean(mx[:, 0] + np.log(np.sum(np.exp(S - mx), axis=1)) - np.sum(S * Y, axis=1)))

    def g(x, rows=slice(None)):
        A = X[rows]
        S = A @ x.reshape(p, k)
        P = np.exp(S - S.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        return (A.T @ (P - Y[rows])).ravel() / len(A)
    return C.shell_point(rng, p * k, sh.r_in, sh.r_out), f, g, n


# ----------------------------------------------------------------------------
# Noisy gradients
# ----------------------------------------------------------------------------
class NoisyOracle(C.Oracle):
    """Exact function values, gradients with relative noise or from mini-batches.
    level: the expected squared error of the gradient is (level * ||g||)^2.
    Every method of a run receives the same sequence of random numbers."""

    def __init__(self, f, g, max_fe, sh, rng, level=0.0, batch=0, n=0, history=False):
        super().__init__(f, g, max_fe, sh, history)
        self.rng, self.level, self.batch, self.n = rng, level, batch, n

    def g(self, x):
        self.ge += 1
        if self.batch:
            return self._g(x, self.rng.integers(0, self.n, size=self.batch))
        g = self._g(x)
        if self.level > 0.0:
            g = g + (self.level * _norm(g) / math.sqrt(x.size)) * self.rng.normal(size=x.size)
        return g


class SmoothRule(C.WallRule):
    """AHR for noisy gradients (secondary method, stated in the protocol before the runs): the three
    inner products of the curvature estimate are averaged with the constant gamma of AHR."""

    def reset(self):
        super().reset()
        self.s = None

    def observe(self, x, g):
        xh = x / max(_norm(x), 1e-12)
        gt = g - float(np.dot(g, xh)) * xh
        if self.x is not None:
            u = x - self.x
            u = u - float(np.dot(u, xh)) * xh
            y = gt - self.gt + float(np.dot(self.gt, xh)) * xh
            v = np.array([np.dot(u, u), np.dot(u, y), np.dot(y, y)])
            if v[0] > 1e-300:
                self.k += 1
                v = v / v[0]                             # independent of the step length
                e = self.opt["ema"]
                self.s = v if self.s is None else e * self.s + (1.0 - e) * v
                self.curv = float(self.s[2] / self.s[1]) if self.k % 2 == 0 and self.s[1] > 1e-300 else float(self.s[1])
        self.x, self.gt = x, gt


def run_smooth(orc, x0, base, sh, sm, rngs):
    keep = C.WallRule
    C.WallRule = SmoothRule
    try:
        return C.run_wrapped(orc, x0, base, "ahr", sh, sm, rngs)
    finally:
        C.WallRule = keep


# ----------------------------------------------------------------------------
# Spectral projected gradient: a strong reference that may use trial points
# ----------------------------------------------------------------------------
def run_spg(orc, x0, sh, sm=1.0, rngs=None, memory=10):
    """Projection arc with Barzilai-Borwein length, step cap and non-monotone Armijo test. Rejected trial
    points are counted in the budget, so the method violates the rule 'no trial points' of the paper."""
    aud = C.Audit(sh)
    esc = C.Escape(sh, rngs, False)
    x = x0.copy()
    try:
        fx = f_loc = orc.f(x)
        old, stag, xp, gp = [fx], 0, None, None
        while True:
            if esc.rem > 0:
                y = esc.step(x)
                aud.move(x, y)
                x = y
                fx = orc.f(x)
                if esc.rem == 0:
                    f_loc, stag, old, xp, gp = fx, 0, [fx], None, None
                continue
            if stag > C.PATIENCE:
                esc.start(x.size)
                stag = 0
                continue
            g = orc.g(x)
            n = _norm(g)
            al = sh.s_max / max(n, 1e-300)
            if xp is not None:
                u, y = x - xp, g - gp
                uy = float(u @ y)
                if uy > 1e-300:
                    al = min(al, sm * float(u @ u) / uy)
            xp, gp, ref, a = x, g, max(old[-memory:]), al
            aud.proposal(x, -g, a * n)
            for _ in range(12):
                z = C.project(x - a * g, sh)
                fz = orc.f(z)
                d = z - x
                if fz <= ref - 1e-4 * float(d @ d) / (2.0 * a):
                    break
                a *= 0.25
            aud.move(x, z)
            x, fx = z, fz
            old.append(fx)
            if fx < f_loc - C.STAG_TOL:
                f_loc, stag = fx, 0
            else:
                stag += 1
    except C.BudgetReached:
        pass
    return aud, math.nan
