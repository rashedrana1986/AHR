"""check_general.py -- fast checks of the new problems and methods; stops with an error if one fails."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ahr_core as C
import gen_core as G
import math
import numpy as np
from scipy.optimize import minimize

sh = C.MAIN
rng = np.random.default_rng(3)
cons = ({"type": "ineq", "fun": lambda z: sh.r_out ** 2 - z @ z, "jac": lambda z: -2 * z},
        {"type": "ineq", "fun": lambda z: z @ z - sh.r_in ** 2, "jac": lambda z: 2 * z})
for i, (name, place, gain) in enumerate(G.NEW):
    worst = 0.0
    for r in range(3):
        x0, f, g, fs, xs = G.make_new(i, 12, C.rng_for("gen_check", 300 + i, 12, r, 0), sh)
        err = C.gradient_error(f, g, x0)
        assert err < 2e-5, (name, "gradient", err)
        rad = np.linalg.norm(xs)
        assert sh.r_in - 1e-9 <= rad <= sh.r_out + 1e-9 and abs(f(xs) - fs) < 1e-8 * max(1.0, abs(fs)), name
        assert abs(rad - (sh.r_in if place.startswith("inner") else sh.r_out)) < 1e-9 or place == "interior", name
        gr = g(xs)
        rd = float(gr @ xs) / rad
        tg = np.linalg.norm(gr - rd * xs / rad)
        scale = max(1.0, np.linalg.norm(g(x0)))
        assert tg < 1e-7 * scale, (name, "not stationary", tg)
        assert (abs(rd) > 1e-3) == gain, (name, "radial gradient", rd)
        if gain:
            assert (rd < 0) == place.startswith("outer"), name
        for _ in range(12):                              # no start finds a lower feasible value
            s = minimize(f, C.shell_point(rng, 12, sh.r_in, sh.r_out), jac=g, constraints=cons, method="SLSQP",
                         options=dict(maxiter=500, ftol=1e-14))
            worst = min(worst, (f(C.project(s.x, sh)) - fs) / max(1.0, abs(fs)))
    assert worst > -1e-7, (name, worst)
    print(f"{name:<11} gradient, exact minimum and position of the solution confirmed ({place})")
for name in G.REAL:
    x0, f, g, n = G.make_real(name, C.rng_for("gen_check", 1, 0, 0, 0), sh)
    if x0.size < 100:
        assert C.gradient_error(f, g, x0) < 1e-5, name
    full = np.mean([g(x0, np.array([i])) for i in range(n)], axis=0)
    assert np.allclose(full, g(x0), atol=1e-10), name
    print(f"{name:<13} D = {x0.size}, rows = {n}: mini-batch gradients average to the full gradient")
x0, f, g, fs, _ = G.make_new(5, 20, C.rng_for("gen_check", 305, 20, 0, 0), sh)
o = G.NoisyOracle(f, g, 10, sh, np.random.default_rng(0), 0.1)
e = np.array([o.g(x0) - g(x0) for _ in range(20000)])
assert abs(math.sqrt(np.mean(np.sum(e * e, axis=1))) / np.linalg.norm(g(x0)) - 0.1) < 1e-3
print("noisy gradients: root mean square error equals the stated level")
o = G.NoisyOracle(f, g, 1000, sh, np.random.default_rng(0))
G.run_spg(o, x0, sh, 1.0, C.escape_rngs("gen_check", 0, 20, 0))
assert o.infeasible == 0 and o.fe == 1000
a = G.NoisyOracle(f, g, 1000, sh, np.random.default_rng(0))
G.run_smooth(a, x0, "bb", sh, 1.0, C.escape_rngs("gen_check", 0, 20, 0))
assert a.infeasible == 0 and C.WallRule.__name__ == "WallRule"
print("SPG and smoothed AHR: all evaluated points feasible")
print("All checks passed.")
