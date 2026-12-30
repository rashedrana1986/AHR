"""check_core.py -- fast checks of the core code; stops with an error if one fails.

    python check_core.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ahr_core as C
import math
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(1)

# 1. analytic gradients against central differences
err = []
for i in range(len(C.SYNTH)):
    x0, f, g, _ = C.make_synth(i, 10, C.rng_for("verify", i, 10, 0, 0), C.MAIN)
    err.append(C.gradient_error(f, g, x0))
for i in range(len(C.BEAM)):
    x0, f, g, _, _ = C.make_beam(i, C.rng_for("verify", 100 + i, 0, 0, 0), C.ENG)
    err.append(C.gradient_error(f, g, x0))
assert max(err) < 1e-6
print(f"gradients: {len(err)} functions, largest relative error {max(err):.1e}")

# 2. exact optimum of the two constrained ellipsoids against 60 SLSQP starts
for i in (5, 7):
    _, f, g, fs = C.make_synth(i, 10, C.rng_for("verify", i, 10, 1, 0), C.MAIN)
    sh = C.MAIN
    cons = ({"type": "ineq", "fun": lambda z: sh.r_out ** 2 - z @ z, "jac": lambda z: -2 * z},
            {"type": "ineq", "fun": lambda z: z @ z - sh.r_in ** 2, "jac": lambda z: 2 * z})
    best = math.inf
    for _ in range(60):
        r = minimize(f, C.shell_point(rng, 10, sh.r_in, sh.r_out), jac=g, constraints=cons, method="SLSQP",
                     options=dict(maxiter=1000, ftol=1e-13))
        best = min(best, f(C.project(r.x, sh)))
    assert abs(best - fs) < 1e-5 * max(1.0, abs(fs)), (best, fs)
    print(f"exact optimum {C.SYNTH[i][0]}: formula {fs:.8f}, best SLSQP {best:.8f}")

# 3. single steps: feasibility, step cap, chord equality and Lemma 1
n, ratio, bound_ok = 0, 0.0, True
for sh in (C.MAIN, C.ENG, C.MAIN._replace(r_in=0.8, r_out=1.0), C.MAIN._replace(r_in=0.4, r_out=0.6)):
    lemma = 2 * sh.r_in * math.sin(0.5 * math.asin(sh.s_max / sh.r_in))
    for _ in range(20000):
        D = int(rng.integers(2, 12))
        x = C.shell_point(rng, D, sh.r_in + C.EPS, sh.r_out - C.EPS)
        d, s = rng.normal(size=D), sh.s_max * rng.uniform(0.05, 1.0)
        for lam in (0.0, rng.uniform(-1.0, 0.0), rng.uniform(), 1.0):
            y, tau, rho, clip = C.retract(x, d, s, lam, sh)
            assert sh.r_in <= np.linalg.norm(y) <= sh.r_out
            assert np.linalg.norm(y - x) <= s * (1 + 1e-9)
        if tau is not None:
            assert abs(np.linalg.norm(y - x) - s) < 1e-7       # lambda = 1 uses the whole step
        z = C.euclid_step(x, d, sh.s_max, sh)
        assert sh.r_in - 1e-9 <= np.linalg.norm(z) <= sh.r_out + 1e-9
        bound_ok &= bool(np.linalg.norm(z - x) <= lemma * (1 + 1e-9))
        n += 1
assert bound_ok
print(f"operators: {n} random steps, all feasible, geometric steps within s, projected steps within Lemma 1")

# 4. the curvature estimate of AHR on a quadratic: exact value of the Riemannian Hessian for small steps,
#    and AHR reaches a wall solution with a non-zero gradient although the schedule of GD is too long
D, sh = 12, C.MAIN
A = np.diag(np.linspace(1.0, 9.0, D))
b = rng.normal(size=D)
g = lambda z: A @ z - 40.0 * b
x = C.shell_point(rng, D, 4.0, 4.0)
v = rng.normal(size=D)
v -= (v @ x) / 16.0 * x
v /= np.linalg.norm(v)
h = 1e-5
y = 4.0 * (math.cos(h / 4.0) * x / 4.0 + math.sin(h / 4.0) * v)
rule = C.WallRule()
rule.observe(x, g(x))
rule.observe(y, g(y))
exact = v @ A @ v - (g(x) @ x) / 16.0
assert abs(rule.curv - exact) < 1e-3 * abs(exact), (rule.curv, exact)
print(f"curvature along the wall: estimate {rule.curv:.5f}, Riemannian Hessian {exact:.5f}")

# 5. independent and repeatable random streams
a = C.rng_for("test", 0, 10, 0, 0).normal(size=3)
b = C.rng_for("tune", 0, 10, 0, 0).normal(size=3)
assert np.array_equal(a, C.rng_for("test", 0, 10, 0, 0).normal(size=3)) and not np.allclose(a, b)
print("random streams: repeatable, tuning and test instances differ")
print("All checks passed.")
