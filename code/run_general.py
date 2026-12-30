"""run_general.py -- does AHR keep its advantage outside the setting in which it was developed?

    python run_general.py --out results_general            full study
    python run_general.py --out quick_general --quick      small check of the whole pipeline

Finished blocks are kept in <out>/blocks, so an interrupted run continues where it stopped.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ahr_core as C
import gen_core as G
import run_study as R
import argparse
import json
import math
import time
import numpy as np
import pandas as pd

METHODS = list(R.MAIN) + ["RCG"]
SMOOTH = [f"AHRs-{R.BN[b]}" for b in R.BASES]
# multipliers selected in the main study (tab. "Selected step multipliers"), not changed here
FROZEN = {"Proj-GD": 4.0, "Riem-GD": 4.0, "Chord-GD": 1.0, "AHR-GD": 4.0, "Proj-Mom": 2.0, "Riem-Mom": 2.0,
          "Chord-Mom": 1.0, "AHR-Mom": 1.0, "Proj-Adam": 4.0, "Riem-Adam": 4.0, "Chord-Adam": 4.0, "AHR-Adam": 4.0,
          "Proj-BB": 1.0, "Riem-BB": 1.0, "Chord-BB": 1.0, "AHR-BB": 1.0, "RCG": 4.0, "SPG": 1.0}
FROZEN.update({s: FROZEN[s.replace("AHRs", "AHR")] for s in SMOOTH})
COLS = ["stage", "setting", "problem", "D", "run", "method", "sm", "f_best", "gap", "fe", "ge", "infeasible",
        "descent", "contact", "cap", "max_step", "avg_lam"]
CKPT = [100, 200, 500, 1000, 2000, 5000]


def solve(m, sm, x0, orc, sh, rngs):
    if m == "RCG":
        return C.run_rcg(orc, x0, sh, sm, rngs)
    if m == "SPG":
        return G.run_spg(orc, x0, sh, sm, rngs)
    if m.startswith("AHRs-"):
        return G.run_smooth(orc, x0, m.split("-")[1].lower(), sh, sm, rngs)
    b, w, lam = R.ALL[m]
    return C.run_wrapped(orc, x0, b, w, sh, sm, rngs, lam)


def row(stage, setting, p, D, run, m, sm, o, aud, al, fs):
    return (stage, setting, p, D, run, m, sm, o.best, o.best - fs, o.fe, o.ge, o.infeasible, aud.descent, aud.contact,
            aud.cap, aud.max_step, al)


def job(a):
    """All methods of a plan on one instance. level: relative gradient noise."""
    stage, setting, name, D, run, sh, plan, level, max_fe = a
    k = G.pid(name)
    x0, f, g, fs = G.make_problem(name, D, C.rng_for(stage, k, D, run, 0), sh)
    rows, cur = [], {}
    for m, sm in plan:
        o = G.NoisyOracle(f, g, max_fe, sh, C.rng_for(stage, k, D, run, 21), level, history=max_fe > R.MAX_FE)
        aud, al = solve(m, sm, x0, o, sh, C.escape_rngs(stage, k, D, run))
        rows.append(row(stage, setting, name, D, run, m, sm, o, aud, al, fs))
        if o.hist is not None:
            cur[f"{name}|{D}|{m}|{run}"] = o.hist[np.array(CKPT) - 1] - fs
    return rows, cur


def job_real(a):
    name, batch, run, plan = a
    sh = C.MAIN
    k = 400 + G.REAL.index(name)
    x0, f, g, n = G.make_real(name, C.rng_for("real", k, 0, run, 0), sh)
    rows = []
    for m, sm in plan:
        o = G.NoisyOracle(f, g, R.MAX_FE, sh, C.rng_for("real", k, 0, run, 21), 0.0, batch, n)
        aud, al = solve(m, sm, x0, o, sh, C.escape_rngs("real", k, 0, run))
        rows.append(row("real", f"batch={batch or 'all'}", name, x0.size, run, m, sm, o, aud, al, 0.0))
    return rows, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_general")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    q = a.quick
    t0 = time.time()
    st = R.Study(a.out, q, a.workers)
    env = R.environment()
    env["workers"] = a.workers
    with open(os.path.join(a.out, "environment.json"), "w") as fh:
        json.dump(env, fh, indent=2)
    print("Environment:", env, flush=True)
    grid = [1.0, 4.0] if q else R.GRID
    n_tune, n_test, n_small = (2, 3, 2) if q else (10, 30, 20)
    big = [30, 60] if q else [100, 200]
    new_dims = [20] + big
    sh = C.MAIN
    bench = [(p, D) for p in G.NEW_NAMES for D in new_dims] + [(p, D) for p in G.OLD_NAMES for D in big]
    bench.sort(key=lambda t: -t[1])                      # long jobs first: better use of many processes
    frozen = [(m, FROZEN[m]) for m in METHODS + ["SPG"]]

    def dump():
        with open(os.path.join(a.out, "steps_general.json"), "w") as fh:
            json.dump(steps, fh, indent=2)
    steps = {"frozen": FROZEN, "grid": grid}

    print("\n[1] New problem families and D = 100, 200: step-size tuning on separate instances", flush=True)
    plan = [(m, s) for m in METHODS for s in grid]
    tune = st.block("gen_tune", job, [("gen_tune", "main", p, D, r, sh, plan, 0.0, R.MAX_FE) for p, D in bench
                                      for r in range(n_tune)], COLS)
    for suite, names in (("new", G.NEW_NAMES), ("old", G.OLD_NAMES)):
        t = tune[tune.problem.isin(names)]
        steps[suite] = R.choose_steps(t.assign(score=t.gap), METHODS)
    dump()

    print("\n[2] New problem families and D = 100, 200: test", flush=True)
    jobs = []
    for p, D in bench:
        s = steps["new" if p in G.NEW_NAMES else "old"]
        plan = sorted(set(frozen) | {(m, s[m]) for m in METHODS})
        jobs += [("gen", "main", p, D, r, sh, plan, 0.0, R.MAX_FE) for r in range(n_test)]
    st.block("gen_test", job, jobs, COLS)

    print("\n[3] Noisy gradients, 16 functions, D = 50", flush=True)
    D, names = (20 if q else 50), G.NEW_NAMES + G.OLD_NAMES
    levels = [0.0, 0.1] if q else [0.0, 0.01, 0.1, 0.5]
    noisy = METHODS + SMOOTH
    for lv in levels:
        plan = [(m, s) for m in noisy for s in grid]
        t = st.block(f"noise_tune_{lv:g}", job, [("noise_tune", f"noise={lv:g}", p, D, r, sh, plan, lv, R.MAX_FE)
                                                for p in names for r in range(n_tune)], COLS)
        steps[f"noise={lv:g}"] = R.choose_steps(t.assign(score=t.gap), noisy)
    dump()
    for lv in levels:
        s = steps[f"noise={lv:g}"]
        plan = sorted({(m, s[m]) for m in noisy} | {(m, FROZEN[m]) for m in noisy})
        st.block(f"noise_test_{lv:g}", job, [("noise", f"noise={lv:g}", p, D, r, sh, plan, lv, R.MAX_FE)
                                            for p in names for r in range(n_test)], COLS)

    print("\n[4] Other shells, new families, D = 50, multipliers of the main study", flush=True)
    shells = {"[3.8,4.0]": sh, "[2.0,4.0]": sh._replace(r_in=2.0), "[0.8,1.0]": sh._replace(r_in=0.8, r_out=1.0),
              "[0.4,0.6]": sh._replace(r_in=0.4, r_out=0.6)}
    st.block("shells", job, [("geo", s, p, D, r, v, frozen, 0.0, R.MAX_FE) for s, v in shells.items()
                             for p in G.NEW_NAMES for r in range(n_small)], COLS)

    print("\n[5] Budgets from 100 to 5000 evaluations, 16 functions, D = 100, multipliers of the main study", flush=True)
    st.block("budget", job, [("budget", "main", p, big[0], r, sh, frozen, 0.0, 5000) for p in names
                             for r in range(n_small)], COLS)

    print("\n[6] Real data: norm-limited softmax regression, full and mini-batch gradients", flush=True)
    plan = frozen + [(m, FROZEN[m]) for m in SMOOTH]
    st.block("real", job_real, [(d, b, r, plan) for d in reversed(G.REAL) for b in (0, 32) for r in range(n_test)], COLS)

    st.pool.close()
    st.pool.join()
    log = os.path.join(a.out, "run_times.json")
    old = json.load(open(log)) if os.path.exists(log) else {}
    old.update(st.log)
    json.dump(old, open(log, "w"), indent=2)
    print(f"\nAll experiments finished in {(time.time() - t0) / 60:.1f} min. Results: {a.out}", flush=True)


if __name__ == "__main__":
    main()
