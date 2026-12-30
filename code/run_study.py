"""run_study.py -- runs every experiment of the AHR study and writes raw CSV files.

    python run_study.py --out results            full study
    python run_study.py --out quick --quick      small check of the whole pipeline

Finished blocks are kept in <out>/blocks, so an interrupted run continues where it stopped.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ahr_core as C                     # sets one thread per process before NumPy loads
import argparse
import json
import math
import platform
import time
from importlib.metadata import version
from multiprocessing import get_context
import numpy as np
import pandas as pd

BASES = ["gd", "mom", "adam", "bb"]
BN = dict(gd="GD", mom="Mom", adam="Adam", bb="BB")
WRAPS = [("Proj", "proj", None), ("Riem", "riem", None), ("Chord", "chord", None), ("AHR", "ahr", None)]
FIXED = [("Fix0.25", "fix", 0.25), ("Fix0.50", "fix", 0.50), ("Fix0.75", "fix", 0.75)]
ABL = [("Extend", "extend", None), ("AIMD", "aimd", None)]      # AHR that never shortens; earlier rule
GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]        # multiplies alpha0, the Adam rate or the BB step
MAX_FE = 1000
CKPT = np.arange(0, MAX_FE + 1, 20)
CURVES = [f"{w}-{b}" for b in ("Adam", "BB") for w in ("Proj", "Riem", "Chord", "AHR")] + ["RCG"]


def methods(fixed):
    out = {}
    for b in BASES:
        for w, key, lam in WRAPS + (FIXED + ABL if fixed else []):
            out[f"{w}-{BN[b]}"] = (b, key, lam)
    return out


MAIN = methods(False)
ALL = methods(True)
TUNED = list(ALL) + ["RCG"]                         # methods with a step parameter

COLS = ["stage", "setting", "problem", "D", "run", "method", "sm", "f_best", "gap", "fe", "ge",
        "infeasible", "descent", "contact", "cap", "max_step", "dip", "max_dip", "avg_lam"]


def solve(name, sm, prob, sh, stage, key, **kw):
    """Runs one method on one instance and returns (oracle, audit, mean lambda)."""
    x0, f, g = prob
    orc = C.Oracle(f, g, MAX_FE, sh, history=kw.pop("history", False))
    rngs = C.escape_rngs(stage, *key)
    if name == "RCG":
        aud, al = C.run_rcg(orc, x0, sh, sm, rngs)
    elif name == "SLSQP":
        aud, al = C.run_slsqp(orc, x0, sh, rngs[0])
    else:
        b, w, lam = ALL[name]
        aud, al = C.run_wrapped(orc, x0, b, w, sh, sm, rngs, lam, **kw)
    return orc, aud, al


def record(stage, setting, pname, D, run, m, sm, orc, aud, al, fs):
    gap = orc.best - fs if not math.isnan(fs) else math.nan
    return (stage, setting, pname, D, run, m, sm, orc.best, gap, orc.fe, orc.ge, orc.infeasible,
            aud.descent, aud.contact, aud.cap, aud.max_step, aud.dip, aud.max_dip, al)


def job_synth(a):
    stage, setting, idx, D, run, sh, plan, kw, curves = a
    x0, f, g, fs = C.make_synth(idx, D, C.rng_for(stage, idx, D, run, 0), sh)
    rows, cur = [], {}
    for m, sm in plan:
        o, aud, al = solve(m, sm, (x0, f, g), sh, stage, (idx, D, run), history=curves, **kw)
        rows.append(record(stage, setting, C.SYNTH[idx][0], D, run, m, sm, o, aud, al, fs))
        if curves and m in CURVES:
            h = np.concatenate([[o.hist[0]], o.hist])[CKPT] - fs
            cur[f"{C.SYNTH[idx][0]}|{m}|{sm}|{run}"] = h
    return rows, cur


def job_beam(a):
    stage, idx, run, plan = a
    sh = C.ENG
    x0, f, g, fs, met = C.make_beam(idx, C.rng_for(stage, 100 + idx, 0, run, 0), sh)
    rows = []
    for m, sm in plan:
        o, aud, al = solve(m, sm, (x0, f, g), sh, stage, (100 + idx, 0, run))
        rows.append(record(stage, "main", C.BEAM[idx][0], x0.size, run, m, sm, o, aud, al, fs)
                    + met(o.x_best) + (float(np.linalg.norm(o.x_best)),))
    return rows, {}


_PCA = {}


def job_pca(a):
    ds, loss, run, plan = a
    if ds not in _PCA:
        _PCA[ds] = C.load_pca(ds)
    X = _PCA[ds]
    f, g = C.make_pca(X, loss)
    idx, D, sh = 200 + 2 * C.PCA_SETS.index(ds) + (loss == "Cauchy"), X.shape[1], C.ENG
    x0 = C.shell_point(C.rng_for("pca", idx, D, run, 0), D, sh.r_in, sh.r_out)
    rows, cur = [], {}
    for m, sm in plan:
        o, aud, al = solve(m, sm, (x0, f, g), sh, "pca", (idx, D, run), history=True)
        rows.append(record("pca", "main", f"{ds}-{loss}", D, run, m, sm, o, aud, al, math.nan))
        cur[f"{ds}-{loss}|{m}|{run}"] = o.hist
    return rows, cur


class Study:
    def __init__(self, out, quick, workers):
        self.out, self.quick = out, quick
        self.blocks = os.path.join(out, "blocks")
        os.makedirs(self.blocks, exist_ok=True)
        self.pool = get_context("fork" if sys.platform.startswith("linux") else "spawn").Pool(workers)
        self.log = {}

    def block(self, name, fn, jobs, cols=COLS):
        """Runs one block of jobs in parallel and stores it; skips a stored block."""
        path = os.path.join(self.blocks, name + ".csv")
        if os.path.exists(path):
            print(f"  {name}: found, skipped", flush=True)
            return pd.read_csv(path)
        t = time.time()
        rows, cur = [], {}
        n, step = len(jobs), max(1, len(jobs) // 5)
        for i, (r, c) in enumerate(self.pool.imap(fn, jobs, chunksize=1), 1):
            rows += r
            cur.update(c)
            if i % step == 0 or i == n:
                print(f"  {name}: {i}/{n} jobs, {time.time() - t:.0f} s", flush=True)
        df = pd.DataFrame(rows, columns=cols)
        if cur:
            np.savez_compressed(os.path.join(self.blocks, name + "_curves.npz"), **cur)
        df.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        self.log[name] = round(time.time() - t, 1)
        return df


def choose_steps(df, names):
    """One multiplier per method: lowest mean rank over the tuning benchmarks (median value)."""
    med = df.groupby(["method", "problem", "D", "sm"]).score.median().unstack("sm")
    out = {}
    for m in names:
        r = med.loc[m].round(9).rank(axis=1).mean()
        best = r[r <= r.min() + 1e-12].index
        out[m] = float(min(best, key=lambda s: abs(math.log2(s))))
    return out


def environment():
    def read(p, key):
        try:
            with open(p) as fh:
                for ln in fh:
                    if ln.startswith(key):
                        return ln.split(":" if ":" in ln else "=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return "unknown"
    mem = read("/proc/meminfo", "MemTotal").split()[0]
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=version("scipy"),
                pandas=pd.__version__, sklearn=version("scikit-learn"), matplotlib=version("matplotlib"),
                cpu=read("/proc/cpuinfo", "model name"), machine=platform.machine(),
                logical_cpus=os.cpu_count(), ram_gb=round(int(mem) / 1048576, 1) if mem.isdigit() else None,
                os=read("/etc/os-release", "PRETTY_NAME"),
                threads_per_process=os.environ["OMP_NUM_THREADS"])


def gradient_check():
    n = 0
    for i in range(len(C.SYNTH)):
        x0, f, g, _ = C.make_synth(i, 10, C.rng_for("verify", i, 10, 0, 0), C.MAIN)
        assert C.gradient_error(f, g, x0) < 1e-5, C.SYNTH[i][0]
        n += 1
    for i in range(len(C.BEAM)):
        x0, f, g, _, _ = C.make_beam(i, C.rng_for("verify", 100 + i, 0, 0, 0), C.ENG)
        assert C.gradient_error(f, g, x0) < 1e-5, C.BEAM[i][0]
        n += 1
    return n


def timing(out, quick):
    """Wrapper cost with a very cheap objective, one process, random order, no audit."""
    path = os.path.join(out, "blocks", "timing.csv")
    if os.path.exists(path):
        return
    rows, reps = [], 3 if quick else 25
    order = C.rng_for("timing", 0, 0, 0, 0)
    for D in (10, 50, 200):
        x0 = C.shell_point(C.rng_for("timing", 0, D, 0, 1), D, 3.8, 4.0)
        c = C.shell_point(C.rng_for("timing", 0, D, 0, 2), D, 4.5, 4.5)
        f, g = (lambda x: float(np.dot(x - c, x - c))), (lambda x: 2.0 * (x - c))
        todo = [(m, r) for r in range(reps) for m in MAIN]
        for k in order.permutation(len(todo)):
            m, r = todo[k]
            b, w, lam = MAIN[m]
            o = C.Oracle(f, g, MAX_FE, C.MAIN)
            rngs = C.escape_rngs("timing", 0, D, 0)
            t = time.process_time()
            C.run_wrapped(o, x0, b, w, C.MAIN, 1.0, rngs, lam, audit=False)
            rows.append((D, m, r, 1000.0 * (time.process_time() - t)))
    pd.DataFrame(rows, columns=["D", "method", "rep", "ms"]).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    q = a.quick
    dims = [10, 20] if q else [10, 20, 50]
    n_tune, n_test, n_sens, n_pca = (2, 3, 2, 2) if q else (10, 30, 20, 20)
    grid = [1.0, 4.0] if q else GRID
    t0 = time.time()
    st = Study(a.out, q, a.workers)
    env = environment()
    with open(os.path.join(a.out, "environment.json"), "w") as fh:
        json.dump(env, fh, indent=2)
    print("Environment:", env, flush=True)
    print(f"Gradient check passed for {gradient_check()} functions", flush=True)
    synth = range(len(C.SYNTH))

    print("\n[1] Step-size tuning on separate instances", flush=True)
    plan = [(m, s) for m in TUNED for s in grid]
    parts = [st.block(f"tune_D{D}", job_synth, [("tune", "main", i, D, r, C.MAIN, plan, {}, False)
                                               for i in synth for r in range(n_tune)]) for D in dims]
    tune = pd.concat(parts)
    step = choose_steps(tune.assign(score=tune.gap), TUNED)
    beam = range(len(C.BEAM))
    bcols = COLS + ["min_snr_db", "leak_db", "r_best"]
    bplan = [(m, s) for m in list(MAIN) + ["RCG"] for s in grid]
    et = st.block("eng_tune", job_beam, [("eng_tune", i, r, bplan) for i in beam for r in range(n_tune)], bcols)
    step_eng = choose_steps(et.assign(score=et.f_best), list(MAIN) + ["RCG"])
    with open(os.path.join(a.out, "tuned_steps.json"), "w") as fh:
        json.dump(dict(grid=grid, synthetic=step, beamforming=step_eng), fh, indent=2)
    print("  synthetic:", step, "\n  beamforming:", step_eng, flush=True)

    print("\n[2] Synthetic test suite", flush=True)
    plan = sorted({(m, step[m]) for m in TUNED} | {(m, 1.0) for m in list(MAIN) + ["RCG"]})
    plan += [("SLSQP", 1.0)]
    for D in dims:
        st.block(f"test_D{D}", job_synth, [("test", "main", i, D, r, C.MAIN, plan, {}, D == dims[-1])
                                          for i in synth for r in range(n_test)])

    print("\n[3] Sensitivity (D = 20)", flush=True)
    idx = [0, 2, 3, 5, 7]
    sh = C.MAIN
    settings = {"base": sh, "dR=0.05": sh._replace(r_in=3.95), "dR=0.50": sh._replace(r_in=3.50),
                "smax=0.10": sh._replace(s_max=0.10), "smax=0.35": sh._replace(s_max=0.35),
                "Rin=0.80": sh._replace(r_in=0.80, r_out=1.00), "Rin=0.40": sh._replace(r_in=0.40, r_out=0.60)}
    plan = [(m, step[m]) for m in MAIN]
    st.block("sens_shell", job_synth, [("sens", s, i, 20, r, v, plan, {}, False)
                                       for s, v in settings.items() for i in idx for r in range(n_sens)])
    var = {"ema=0.50": dict(ema=0.50), "ema=0.85": dict(ema=0.85), "curv=1": dict(curv="first"),
           "curv=2": dict(curv="second"), "short=never": dict(shorten="never"),
           "short=always": dict(shorten="always")}
    plan = [(m, step[m]) for m in MAIN if m.startswith("AHR")]
    st.block("sens_ahr", job_synth, [("sens", s, i, 20, r, sh, plan, dict(ahr={**C.AHR, **v}), False)
                                     for s, v in var.items() for i in idx for r in range(n_sens)])

    print("\n[4] Escape ablation (GD)", flush=True)
    plan = [(m, step[m]) for m in ("Riem-GD", "Chord-GD", "AHR-GD")]
    st.block("escape", job_synth, [("escape", e, i, D, r, sh, plan, dict(escape=e), False)
                                   for e in ("none", "sub", "full") for i in synth for D in dims
                                   for r in range(n_sens)])

    print("\n[5] Simulated beamforming", flush=True)
    plan = sorted({(m, s) for m in list(MAIN) + ["RCG"] for s in (1.0, step[m], step_eng[m])})
    plan += [("SLSQP", 1.0)]
    st.block("beam", job_beam, [("eng", i, r, plan) for i in beam for r in range(n_test)], bcols)

    print("\n[6] Robust PCA: evaluations needed to reach the common optimum", flush=True)
    plan = [(m, step[m]) for m in list(MAIN) + ["RCG"]] + [("SLSQP", 1.0)]
    for ds in C.PCA_SETS:
        try:
            X = C.load_pca(ds)
        except Exception as e:
            print(f"  {ds}: could not be loaded ({type(e).__name__}); run again when online", flush=True)
            continue
        _PCA[ds] = X
        for loss in ("Welsch", "Cauchy"):
            f, g = C.make_pca(X, loss)
            x = C.shell_point(C.rng_for("verify", 200, X.shape[1], 0, 0), X.shape[1], 0.95, 1.0)
            assert C.gradient_error(f, g, x) < 1e-5, ds
        st.block(f"pca_{ds}", job_pca, [(ds, l, r, plan) for l in ("Welsch", "Cauchy") for r in range(n_pca)])

    st.pool.close()
    st.pool.join()
    print("\n[7] Timing (one process)", flush=True)
    timing(a.out, q)
    log = os.path.join(a.out, "run_times.json")
    old = json.load(open(log)) if os.path.exists(log) else {}
    old.update(st.log)
    json.dump(old, open(log, "w"), indent=2)
    print(f"\nAll experiments finished in {(time.time() - t0) / 60:.1f} min. Results: {a.out}", flush=True)


if __name__ == "__main__":
    main()
