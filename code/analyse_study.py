"""analyse_study.py -- statistics, LaTeX tables, figures and the number list for the manuscript.

    python analyse_study.py --out results

Every number quoted in the paper should be copied from <out>/manuscript_numbers.csv or from a
file in <out>/tables, so that text, tables and raw data cannot disagree.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import glob
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ahr_core as C

TOL = 1e-6                                   # pairs closer than this count as ties
B3 = ["GD", "Mom", "Adam", "BB"]
BNAME = {"GD": "Gradient descent", "Mom": "Norm. momentum", "Adam": "Adam", "BB": "Barzilai-Borwein"}
W4 = ["Proj", "Riem", "Chord", "AHR"]
MAIN = [f"{w}-{b}" for b in B3 for w in W4]
FEAS = MAIN + ["RCG"]                 # methods that evaluate feasible points only
PORD = [p[0] for p in C.SYNTH]
BORD = [p[0] for p in C.BEAM]
COL = {"Proj": "#C44E52", "Riem": "#2F6DB3", "Chord": "#7A4FA3", "AHR": "#1B8A5A", "RCG": "#555555"}
MRK = {"Proj": "s", "Riem": "o", "Chord": "^", "AHR": "D", "RCG": "v"}
DSH = {"Proj": "--", "Riem": "-.", "Chord": ":", "AHR": "-", "RCG": (0, (5, 1, 1, 1, 1, 1))}
NUM = []


def note(key, value, meaning):
    NUM.append((key, value, meaning))


# ---------------------------------------------------------------- statistics
def pair(a, b):
    """Two-sided Wilcoxon signed-rank test without ties; lower values are better for a."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[np.abs(d) > TOL]
    w, l = int((d < -TOL).sum()), int((d > TOL).sum())
    if nz.size == 0:
        return w, d.size, l, 1.0, 0.0
    r = rankdata(np.abs(nz))
    wp, wm = r[nz < 0].sum(), r[nz > 0].sum()
    return w, int(d.size - nz.size), l, float(wilcoxon(nz).pvalue), float((wp - wm) / (wp + wm))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(p.size), 0.0
    for i, j in enumerate(np.argsort(p, kind="mergesort")):
        run = max(run, p[j] * (p.size - i))
        adj[j] = min(1.0, run)
    return adj


def tie_ranks(row):
    row = np.asarray(row, float)
    o = np.argsort(row, kind="mergesort")
    r, s = np.empty(row.size), 0
    while s < row.size:
        e = s + 1
        while e < row.size and row[o[e]] - row[o[e - 1]] <= TOL:
            e += 1
        r[o[s:e]] = 0.5 * (s + 1 + e)
        s = e
    return r


def family(wide, comps, val):
    """Paired tests for one family; wide has one row per (benchmark, run)."""
    rec = []
    for key, g in wide.groupby(level=["problem", "D"], sort=False):
        for a, b in comps:
            w, t, l, p, r = pair(g[a], g[b])
            ma, mb = float(g[a].median()), float(g[b].median())
            gain = 100.0 * (mb - ma) / abs(mb) if abs(mb) > TOL else math.nan
            rec.append((a, b, *key, w, t, l, p, r, ma, mb, gain))
    df = pd.DataFrame(rec, columns=["method", "opponent", "problem", "D", "W", "T", "L", "p_raw",
                                    "r_rb", "median_method", "median_opponent", "gain_pct"])
    df["p_holm"] = holm(df.p_raw)
    sig = df.p_holm < 0.05
    df["result"] = np.where(sig & (df.r_rb > 0), "win", np.where(sig & (df.r_rb < 0), "loss", "ns"))
    df["family_size"], df["values"] = len(df), val
    return df


def friedman(med, methods):
    R = np.array([tie_ranks(v) for v in med[methods].values])
    st = friedmanchisquare(*R.T)
    k, n = len(methods), len(R)
    cd = studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0) * math.sqrt(k * (k + 1) / (6.0 * n))
    return pd.DataFrame(R, columns=methods, index=med.index), float(st.statistic), float(st.pvalue), cd


def excess(med):
    """Mean log10 distance to the best median of each benchmark (columns = methods)."""
    v = np.log10(med.clip(lower=0) + TOL)
    return v.sub(v.min(axis=1), axis=0)


# ---------------------------------------------------------------- LaTeX
def num(v, d=3):
    if v is None or not np.isfinite(v):
        return "--"
    if abs(v) < 5e-10:
        return "0"
    if abs(v) < 1e-2 or abs(v) >= 1e4:
        e = math.floor(math.log10(abs(v)) + 1e-12)
        m = f"{v / 10 ** e:.1f}"
        if m.lstrip("-") == "10.0":
            m, e = m.replace("10.0", "1.0"), e + 1
        return rf"${m}\mathrm{{e}}{{{e}}}$"
    dec = max(0, d - int(math.floor(math.log10(abs(v)))))
    return f"{v:.{min(dec, 3)}f}".replace("-", "$-$", 1) if v < 0 else f"{v:.{min(dec, 3)}f}"


def sc(m):
    return rf"\textsc{{{'RCG+Esc' if m == 'RCG' else m}}}"


def table(out, name, spec, head, rows, caption, side=False, size="footnotesize"):
    """Writes one table; side=True gives a landscape page (package rotating, loaded by sn-jnl)."""
    env, pos = ("sidewaystable", "") if side else ("table", "[t]")
    s = [rf"\begin{{{env}}}{pos}", r"  \centering", rf"  \{size}", r"  \setlength{\tabcolsep}{4pt}",
         rf"  \caption{{{caption}}}", rf"  \label{{tab:{name}}}", rf"  \begin{{tabular}}{{{spec}}}", r"    \toprule",
         "    " + " & ".join(head) + r" \\", r"    \midrule"]
    s += ["    " + (r if r == r"\midrule" else r + r" \\") for r in rows]
    s += [r"    \bottomrule", r"  \end{tabular}", rf"\end{{{env}}}", ""]
    with open(os.path.join(out, "tables", f"tab_{name}.tex"), "w") as fh:
        fh.write("\n".join(s))


def iqr(x):
    return float(x.quantile(0.75) - x.quantile(0.25))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ap.parse_args().out
    for d in ("tables", "figures", "csv"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    def rd(pat):
        fs = sorted(glob.glob(os.path.join(out, "blocks", pat + ".csv")))
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    steps = json.load(open(os.path.join(out, "tuned_steps.json")))
    st, se = steps["synthetic"], steps["beamforming"]
    st.update(SLSQP=1.0)
    se.update(SLSQP=1.0)
    tune, test = rd("tune_D*"), rd("test_D*")
    sens = pd.concat([rd("sens_shell"), rd("sens_ahr")], ignore_index=True)
    esc, beam, pca, tim = rd("escape"), rd("beam"), rd("pca_*"), rd("timing")
    test["gap"], tune["gap"] = test.gap.clip(lower=0), tune.gap.clip(lower=0)

    def at(df, step):
        return df[np.isclose(df.sm, df.method.map(step).astype(float))]
    T = at(test, st)
    wide = T.pivot_table(index=["problem", "D", "run"], columns="method", values="gap", sort=False)
    med = wide.groupby(level=["problem", "D"], sort=False).median()
    dflt = test[test.sm == 1.0].pivot_table(index=["problem", "D", "run"], columns="method", values="gap", sort=False)
    dims = sorted(test.D.unique())
    tag = {p[0]: p[1] for p in C.SYNTH} | {p[0]: p[1] for p in C.BEAM}

    # ---- step sizes
    rows = [" & ".join([sc(w)] + [f"{st[f'{w}-{b}']:g}" for b in B3] + [f"{se[f'{w}-{b}']:g}" for b in B3]) for w in W4]
    rows += [r"\midrule"] + [" & ".join([rf"$\lambda={w[3:]}$"] + [f"{st[f'{w}-{b}']:g}" for b in B3] + ["--"] * 4)
                             for w in ("Fix0.25", "Fix0.50", "Fix0.75")]
    rows += [" & ".join([sc(w)] + [f"{st[f'{w}-{b}']:g}" for b in B3] + ["--"] * 4) for w in ("Extend", "AIMD")]
    rows += [" & ".join([sc("RCG+Esc"), f"{st['RCG']:g}", "--", "--", "--", f"{se['RCG']:g}", "--", "--", "--"])]
    table(out, "steps", "lcccccccc", ["Operator"] + [f"{sc(b)}" for b in B3] + [f"{sc(b)} (BF)" for b in B3], rows,
          "Selected step multipliers. Each method was tuned on separate instances with the same grid "
          f"$\\{{{', '.join(f'{g:g}' for g in steps['grid'])}\\}}$, which multiplies $\\alpha_0$, "
          "$\\eta$ or the Barzilai--Borwein step; the multiplier with the lowest mean rank was kept. BF: beamforming.")
    edge = [m for m, v in {**st}.items() if m != "SLSQP" and v in (min(steps["grid"]), max(steps["grid"]))]
    note("tuned_at_grid_edge", "; ".join(edge) or "none", "methods whose best multiplier is the smallest or largest grid value")

    # ---- synthetic tables
    for D in dims:
        rows = []
        for p in PORD:
            g = T[(T.problem == p) & (T.D == D)]
            m = g.groupby("method").gap.median()
            q = g.groupby("method").gap.apply(iqr)
            for i, b in enumerate(B3):
                v = [m[f"{w}-{b}"] for w in W4]
                best = min(v)
                dag = r"$^{\dagger}$" if i == 0 and m["RCG"] < min(m[x] for x in MAIN) - TOL else ""
                cells = [(rf"\textbf{{{num(x)}}}" if x <= best + TOL else num(x)) + f" ({num(q[f'{w}-{b}'], 2)})"
                         for w, x in zip(W4, v)]
                lam = g[g.method == f"AHR-{b}"].avg_lam.mean()
                ref = [num(m[r]) for r in ("RCG", "SLSQP")] if i == 0 else [""] * 2
                rows.append(" & ".join([sc(p) + dag if i == 0 else "", b] + cells + [num(lam, 2)] + ref))
            rows.append(r"\midrule")
        table(out, f"synth_D{D}", "llccccccc",
              ["Problem", "Base"] + [sc(w) for w in W4] + [r"$\bar\lambda$", sc("RCG+Esc"), sc("SLSQP")],
              rows[:-1], f"Synthetic suite at $D={D}$: median (IQR) of the optimality gap $f_{{\\mathrm{{best}}}}-f^\\star$ "
              f"over {T.run.nunique()} runs at the tuned step sizes. Bold marks the lowest median among the four operators "
              "for one base optimizer, not among all columns; $\\dagger$ marks problems where \\textsc{RCG+Esc} has a "
              "lower median than all sixteen combinations. \\textsc{SLSQP} "
              "evaluates points outside the shell and has no step cap. $a\\mathrm{e}b$ denotes $a\\times10^{b}$.", side=True, size="scriptsize")

    # ---- ranks
    R, chi, pf, cd = friedman(med, FEAS)
    byf = med.groupby(level="problem", sort=False)
    R8 = R.groupby(level="problem", sort=False).mean()
    st8 = friedmanchisquare(*np.array([rankdata(v) for v in R8.values]).T)
    note("synthetic_friedman", f"chi2={chi:.3f}; p={pf:.2e}; N={len(R)}; k={len(FEAS)}; CD={cd:.3f}", "tuned steps, feasible methods")
    note("synthetic_friedman_by_function", f"chi2={st8.statistic:.3f}; p={st8.pvalue:.2e}; N={len(R8)}", "ranks averaged over D first")
    Bm = beam.copy()
    Bt = at(Bm, se)
    bwide = Bt.pivot_table(index=["problem", "D", "run"], columns="method", values="f_best", sort=False)
    bmed = bwide.groupby(level=["problem", "D"], sort=False).median()
    RB, chib, pb, cdb = friedman(bmed, FEAS)
    note("beamforming_friedman", f"chi2={chib:.3f}; p={pb:.2e}; N={len(RB)}; k={len(FEAS)}; CD={cdb:.3f}", "steps tuned on beamforming instances")
    ranks = pd.DataFrame({"synthetic": R.mean(), "beamforming": RB.mean()}).sort_values("synthetic")
    ranks.to_csv(os.path.join(out, "csv", "ranks.csv"))
    best_s, best_b = ranks.synthetic.min(), ranks.beamforming.min()
    table(out, "ranks", "lcccc", ["Method", "Synthetic", "vs. best", "Beamforming", "vs. best"],
          [" & ".join([sc(m + ("+Esc" if m == "RCG" else "")), f"{r.synthetic:.2f}",
                       "best" if r.synthetic == best_s else ("within CD" if r.synthetic - best_s <= cd else "$>$CD"),
                       f"{r.beamforming:.2f}",
                       "best" if r.beamforming == best_b else ("within CD" if r.beamforming - best_b <= cdb else "$>$CD")])
           for m, r in ranks.iterrows()],
          f"Mean ranks of the methods that evaluate feasible points only (1 is best). Synthetic: $N={len(R)}$, "
          f"$\\chi^2={chi:.2f}$, CD$={cd:.2f}$. Beamforming: $N={len(RB)}$, $\\chi^2={chib:.2f}$, CD$={cdb:.2f}$. "
          "Critical differences follow the Nemenyi approximation at $\\alpha=0.05$.")

    # ---- paired tests
    comps = [(f"AHR-{b}", o) for b in B3 for o in (f"Proj-{b}", f"Riem-{b}", f"Chord-{b}", "RCG")]
    post = [(f"Chord-{b}", o) for b in B3 for o in (f"Proj-{b}", f"Riem-{b}")]
    fixc = [(f"AHR-{b}", f"{w}-{b}") for b in B3 for w in ("Fix0.25", "Fix0.50", "Fix0.75", "Extend", "AIMD")]
    rule = [(f"{w}-{b}", f"{o}-{b}") for b in B3 for w in ("Extend", "AIMD") for o in ("Proj", "Riem")]
    F = {"synthetic_AHR": family(wide, comps, "gap, tuned"), "synthetic_Chord": family(wide, post, "gap, tuned"),
         "synthetic_AHR_default_step": family(dflt, comps, "gap, multiplier 1"),
         "synthetic_AHR_vs_fixed": family(wide, fixc, "gap, tuned"),
         "synthetic_other_rules": family(wide, rule, "gap, tuned"),
         "synthetic_other_rules_default_step": family(test[test.sm == 1.0].pivot_table(
             index=["problem", "D", "run"], columns="method", values="gap", sort=False), rule, "gap, multiplier 1")
         if {f"{w}-{b}" for b in B3 for w in ("Extend", "AIMD")} <= set(test[test.sm == 1.0].method) else None,
         "beamforming_AHR": family(bwide, comps, "objective, tuned"),
         "beamforming_Chord": family(bwide, post, "objective, tuned")}
    tr = at(Bm, st).pivot_table(index=["problem", "D", "run"], columns="method", values="f_best", sort=False)
    F["beamforming_AHR_transferred_step"] = family(tr, comps, "objective, synthetic multipliers")
    b1 = Bm[Bm.sm == 1.0].pivot_table(index=["problem", "D", "run"], columns="method", values="f_best", sort=False)
    F["beamforming_AHR_default_step"] = family(b1, comps, "objective, multiplier 1")
    F = {k: d for k, d in F.items() if d is not None}
    for k, d in F.items():
        d.to_csv(os.path.join(out, "csv", f"paired_{k}.csv"), index=False)
        for (a, b), g in d.groupby(["method", "opponent"], sort=False):
            w, n, l = [(g.result == x).sum() for x in ("win", "ns", "loss")]
            note(f"{k}|{a} vs {b}", f"{w}W/{n}NS/{l}L", f"Holm family of {g.family_size.iloc[0]}; mean r_rb {g.r_rb.mean():+.3f}")
        op = d.opponent.str.split("-").str[0]
        for o, g in d.groupby(op, sort=False):
            w, n, l = [(g.result == x).sum() for x in ("win", "ns", "loss")]
            big = ((g.result == "win") & (g.gain_pct.abs() >= 1)).sum()
            note(f"{k}|all bases vs {o}", f"{w}W/{n}NS/{l}L", f"{big} of the wins have a median difference of at least 1%")

    def summary(key):
        d = F[key]
        rows = []
        for (a, b), g in d.groupby(["method", "opponent"], sort=False):
            c = [(g.result == x).sum() for x in ("win", "ns", "loss")]
            big = ((g.result == "win") & (g.gain_pct.abs() >= 1)).sum()
            rows.append(" & ".join([f"{sc(a)} vs {sc(b)}"] + [str(x) for x in c] + [f"${g.r_rb.mean():+.2f}$", str(big)]))
        return rows
    for suite, lab in (("synthetic", "Synthetic suite"), ("beamforming", "Simulated beamforming")):
        a, c = F[f"{suite}_AHR"], F[f"{suite}_Chord"]
        table(out, f"paired_{suite}", "lccccc", ["Comparison", "Win", "NS", "Loss", r"mean $r_{\mathrm{rb}}$", r"Wins $\ge1\%$"],
              summary(f"{suite}_AHR") + [r"\midrule"] + summary(f"{suite}_Chord"),
              f"{lab}: paired Wilcoxon signed-rank tests at the tuned step sizes, Holm correction within each family "
              f"(top: $m={len(a)}$; bottom: \\textsc{{Chord}} follow-up, $m={len(c)}$). The last column counts wins "
              "whose medians differ by at least 1\\%.")

    # ---- main win-loss table
    keys = ["synthetic_AHR_default_step", "synthetic_AHR", "beamforming_AHR_default_step", "beamforming_AHR_transferred_step",
            "beamforming_AHR"]
    pairs = [(f"AHR-{b}", o) for b in B3 for o in (f"Proj-{b}", f"Riem-{b}", f"Chord-{b}", "RCG")]
    rows = []
    for a, o in pairs + [("All bases", o) for o in ("Proj", "Riem", "Chord", "RCG")]:
        cells = []
        for k in keys:
            d = F[k]
            g = d[d.opponent.str.split("-").str[0] == o] if a == "All bases" else d[(d.method == a) & (d.opponent == o)]
            cells.append("/".join(str(int((g.result == x).sum())) for x in ("win", "ns", "loss")))
        first = o.startswith("Proj")
        rows.append(" & ".join([(a if a == "All bases" else sc(a)) if first else "", sc(o + ("+Esc" if o == "RCG" else ""))] + cells))
        if o == "RCG" and a != "All bases":
            rows.append(r"\midrule")
    table(out, "winloss", "llccccc", ["Method", "Opponent", r"Syn., $\nu=1$", "Syn., tuned", r"BF, $\nu=1$", "BF, transferred", "BF, tuned"],
          rows, "Paired Wilcoxon signed-rank tests of \\textsc{AHR}: significant wins / not significant / significant losses after Holm "
          f"correction inside each column ($m={len(F['synthetic_AHR'])}$ for the synthetic suite, Syn.; $m={len(F['beamforming_AHR'])}$ for "
          "beamforming, BF). With $\\nu=1$ all operators share one step setting. In the tuned columns every method uses its own "
          "multiplier (Table~\\ref{tab:steps}); transferred means the multipliers of the synthetic suite.")

    # ---- fixed lambda
    cols = ["Riem", "Fix0.25", "Fix0.50", "Fix0.75", "Chord", "AHR"]
    rows, lamfig = [], {}
    for b in B3:
        e = excess(med[[f"{c}-{b}" for c in cols]]).mean()
        lamfig[b] = e.values
        d = F["synthetic_AHR_vs_fixed"]
        d2 = pd.concat([d, F["synthetic_AHR"]])
        wl = []
        for c in cols[:-1]:
            g = d2[(d2.method == f"AHR-{b}") & (d2.opponent == f"{c}-{b}")]
            wl.append(f"{(g.result == 'win').sum()}--{(g.result == 'loss').sum()}")
        rows.append(" & ".join([b] + [f"{x:.3f}" if x > e.min() else rf"\textbf{{{x:.3f}}}" for x in e.values]))
        rows.append(" & ".join([r"\quad\textsc{AHR} win--loss"] + wl + ["--"]))
    table(out, "fixed_lambda", "lcccccc", ["Base", r"$\lambda=0$", "0.25", "0.50", "0.75", r"$\lambda=1$", sc("AHR")], rows,
          "Adaptive against constant $\\lambda$, each at its own tuned step size. Entries are the mean "
          "$\\log_{10}$ distance to the best median of the row's six variants (0 is best); the second line gives "
          "significant wins and losses of \\textsc{AHR}.")

    # ---- adaptive rules
    def wnl(key, a, o):
        d = F[key]
        g = d[d.method.isin(a) & d.opponent.isin(o)]
        return "/".join(str(int((g.result == x).sum())) for x in ("win", "ns", "loss"))
    rows, tot = [], []
    for b in B3 + ["All bases"]:
        bs = B3 if b == "All bases" else [b]
        P = [f"Proj-{x}" for x in bs]
        e = excess(med[[f"{w}-{x}" for x in bs for w in ("AIMD", "Extend", "AHR")]]) if b != "All bases" else None
        dist = [f"{e[f'{w}-{b}'].mean():.3f}" for w in ("AIMD", "Extend", "AHR")] if e is not None else ["--"] * 3
        rows += ([r"\midrule"] if b == "All bases" else []) + [" & ".join(
            [b if b == "All bases" else sc(b), wnl("synthetic_other_rules", [f"AIMD-{x}" for x in bs], P),
             wnl("synthetic_other_rules", [f"Extend-{x}" for x in bs], P), wnl("synthetic_AHR", [f"AHR-{x}" for x in bs], P),
             wnl("synthetic_AHR_vs_fixed", [f"AHR-{x}" for x in bs], [f"AIMD-{x}" for x in bs]),
             wnl("synthetic_AHR_vs_fixed", [f"AHR-{x}" for x in bs], [f"Extend-{x}" for x in bs])] + dist)]
    table(out, "rules", "lcccccccc", ["", "\\multicolumn{3}{c}{against \\textsc{Proj}}", "\\multicolumn{2}{c}{\\textsc{AHR} against}",
                                      "\\multicolumn{3}{c}{mean $\\log_{10}$ distance} \\\\\n    Base", sc("AIMD"), sc("Extend"), sc("AHR"),
                                      sc("AIMD"), sc("Extend"), sc("AIMD"), sc("Extend"), sc("AHR")], rows,
          "Three rules for $\\lambda$ on the synthetic suite, each at its own tuned step sizes: significant wins / not significant / "
          "significant losses after Holm correction, and mean $\\log_{10}$ distance to the best median of the three rules (0 is best). "
          "\\textsc{Extend} is \\textsc{AHR} without shortening ($\\lambda\\ge0$); \\textsc{AIMD} raises and lowers $\\lambda$ by fixed amounts.")

    # ---- feasibility audit
    def audit(df, name):
        g = df.assign(op=df.method.str.split("-").str[0]).groupby("op")
        a = pd.DataFrame({"runs": g.size(), "evaluations": g.fe.sum(), "infeasible": g.infeasible.sum(),
                          "contact_pct": 100 * g.contact.sum() / g.descent.sum().replace(0, np.nan),
                          "cap_pct": 100 * g.cap.sum() / (g.fe.sum() - g.size()),
                          "max_step": g.max_step.max(), "dip_pct": 100 * g.dip.sum() / (g.fe.sum() - g.size()),
                          "max_dip": g.max_dip.max()})
        a.to_csv(os.path.join(out, "csv", f"audit_{name}.csv"))
        return a
    A = audit(T, "synthetic")
    audit(Bt, "beamforming")
    rows = []
    for o in ("Proj", "Riem", "Chord", "AHR", "RCG", "SLSQP"):
        r = A.loc[o]
        ext = ["--"] * 5 if o == "SLSQP" else [f"{r.contact_pct:.1f}", num(r.cap_pct, 2),
                                             num(100 * max(0.0, r.max_step / 0.2 - 1.0), 2) if r.max_step > 0.2 * (1 + 1e-9) else "0",
                                             f"{r.dip_pct:.1f}", num(r.max_dip, 2)]
        rows.append(" & ".join([sc(o), f"{int(r.infeasible)} / {int(r.evaluations)}"] + ext))
        note(f"audit|{o}", f"infeasible={int(r.infeasible)}" + ("" if o == "SLSQP" else
             f"; contact={r.contact_pct:.1f}%; cap={r.cap_pct:.3g}%; max_step={r.max_step:.6f}; "
             f"dip={r.dip_pct:.1f}%; max_dip={r.max_dip:.2e}"), "synthetic suite, tuned steps")
    table(out, "audit", "lcccccc", ["Operator", "Infeasible / all", "Contact (\\%)", "Above cap (\\%)",
                                    "Excess (\\%)", "Dips (\\%)", "Max. dip"], rows,
          "Feasibility audit on the synthetic suite. Infeasible / all: evaluations outside the shell and all evaluations. Contact: descent steps whose raw proposal leaves the shell, counted "
          "in the same way for all operators. Above cap: steps longer than $s_{\\max}$. Excess: largest relative step length "
          "beyond $s_{\\max}$. Dips: steps whose straight segment passes below $R_{\\mathrm{in}}$ although both end points "
          "are feasible.")

    # ---- beamforming
    rows = []
    for p in BORD:
        g = Bt[Bt.problem == p]
        val = "gap" if g.gap.notna().all() else "f_best"
        m, q = g.groupby("method")[val].median(), g.groupby("method")[val].apply(iqr)
        for i, b in enumerate(B3):
            v = [m[f"{w}-{b}"] for w in W4]
            cells = [(rf"\textbf{{{num(x)}}}" if x <= min(v) + TOL else num(x)) + f" ({num(q[f'{w}-{b}'], 2)})" for w, x in zip(W4, v)]
            lam = g[g.method == f"AHR-{b}"].avg_lam.mean()
            ref = [num(m[r]) for r in ("RCG", "SLSQP")] if i == 0 else [""] * 2
            rows.append(" & ".join([sc(p) if i == 0 else "", b] + cells + [num(lam, 2)] + ref))
        rows.append(r"\midrule")
    table(out, "beam", "llccccccc", ["Problem", "Base"] + [sc(w) for w in W4] + [r"$\bar\lambda$", sc("RCG+Esc"), sc("SLSQP")],
          rows[:-1], "Simulated beamforming: median (IQR) of the objective (\\textsc{Pure}, \\textsc{Sec}) or of the gap to the "
          "exact optimum (\\textsc{Leak}). Lower is better. Bold marks the lowest median among the four operators for one "
          "base optimizer.", side=True, size="scriptsize")
    S = Bt.groupby(["problem", "method"], sort=False)[["min_snr_db", "leak_db"]].median()
    S.to_csv(os.path.join(out, "csv", "beamforming_db.csv"))
    cs = FEAS + ["SLSQP"]
    us = [p for p in BORD if not p.endswith("Leak")]
    lk = [p for p in BORD if not p.endswith("Pure")]
    cd_ = [(p, "min_snr_db", 1) for p in us] + [(p, "leak_db", -1) for p in lk]
    top = {(p, c): max(k * S.loc[(p, m), c] for m in FEAS) for p, c, k in cd_}
    rows = []
    for m in cs:
        v = [(S.loc[(p, m), c], m in FEAS and round(S.loc[(p, m), c], 2) == round(k * top[(p, c)], 2)) for p, c, k in cd_]
        rows.append(" & ".join([sc(m)] + [(rf"\textbf{{{x:.2f}}}" if b else f"{x:.2f}").replace("-", "$-$") for x, b in v]))
        if m in ("AHR-GD", "AHR-Mom", "AHR-Adam", "AHR-BB"):
            rows.append(r"\midrule")
    table(out, "beam_db", "l" + "c" * len(cd_), ["Method"] + [rf"\texttt{{{tag[p]}}}" for p, _, _ in cd_], rows,
          "Simulated beamforming in dB (medians). Columns 1--6: worst-user SNR, higher is better. Columns 7--12: mean "
          "leakage SNR, lower is better. Bold marks the best values among the methods that evaluate feasible points only.",
          side=True, size="scriptsize")
    for b in B3:
        for w in ("AHR", "Chord"):
            for o in ("Proj", "Riem"):
                d = [S.loc[(p, f"{w}-{b}"), "min_snr_db"] - S.loc[(p, f"{o}-{b}"), "min_snr_db"] for p in us]
                note(f"snr_gain|{w}-{b} minus {o}-{b}", f"{min(d):+.2f} to {max(d):+.2f} dB", "range over the six user-SNR problems")
    S3 = Bm.groupby(["problem", "method", "sm"]).min_snr_db.median()
    for lab_, step in (("multiplier 1", {}), ("synthetic multipliers", st), ("beamforming multipliers", se)):
        d = [S3[(p, "AHR-Mom", step.get("AHR-Mom", 1.0))] - S3[(p, "Proj-Mom", step.get("Proj-Mom", 1.0))] for p in us]
        note(f"snr_gain_by_step|AHR-Mom minus Proj-Mom|{lab_}", f"{min(d):+.2f} to {max(d):+.2f} dB", "range over the six user-SNR problems")
    d = [S3[(p, "Proj-Mom", se["Proj-Mom"])] - S3[(p, "Proj-Mom", 1.0)] for p in us]
    note("snr_gain_by_step|Proj-Mom tuned minus Proj-Mom at 1", f"{min(d):+.2f} to {max(d):+.2f} dB", "effect of the step size alone")
    for p in [x for x in BORD if x.endswith("Sec")]:
        note(f"leakage|{p}", f"AHR-Mom {S.loc[(p, 'AHR-Mom'), 'leak_db'] - S.loc[(p, 'Proj-Mom'), 'leak_db']:+.2f} dB; "
             f"Chord-Mom {S.loc[(p, 'Chord-Mom'), 'leak_db'] - S.loc[(p, 'Proj-Mom'), 'leak_db']:+.2f} dB", "change against Proj-Mom")
    rb = Bt[Bt.method.isin(FEAS)].groupby("problem", sort=False).r_best.agg(["min", "median", "max"])
    for p, r in rb.iterrows():
        note(f"radius_of_best_point|{p}", f"{r['min']:.4f} / {r['median']:.4f} / {r['max']:.4f}", "min / median / max; walls at 0.95 and 1.00")

    # ---- PCA: evaluations to the common optimum
    if len(pca):
        H = {}
        for f in sorted(glob.glob(os.path.join(out, "blocks", "pca_*_curves.npz"))):
            z = np.load(f)
            H.update({k: z[k] for k in z.files})
        ref = pca.groupby("problem", sort=False).f_best.min()
        rec = []
        for k, h in H.items():
            p, m, r = k.split("|")
            hit = np.flatnonzero(h <= ref[p] + 1e-4 * abs(ref[p]))
            rec.append((p, m, int(r), hit[0] + 1 if hit.size else np.nan))
        E = pd.DataFrame(rec, columns=["problem", "method", "run", "evals"])
        E.to_csv(os.path.join(out, "csv", "pca_evaluations.csv"), index=False)
        g = E.assign(e=E.evals.fillna(np.inf)).groupby(["problem", "method"], sort=False).e.median().unstack()
        g = g.loc[[p for p in (f"{d}-{l}" for d in C.PCA_SETS for l in ("Welsch", "Cauchy")) if p in g.index]]

        def pn(p):
            d, l = p.split("-")
            return {"BreastCancer": "BC", "Ionosphere": "Ion", "Sonar": "Son", "Digits": "Dig"}[d] + "-" + l[0]
        rows = []
        for m in FEAS + ["SLSQP"]:
            v = [(g.loc[p, m], m in FEAS and g.loc[p, m] <= g.loc[p, FEAS].min()) for p in g.index]
            rows.append(" & ".join([sc(m)] + ["$>$1000" if not np.isfinite(x) else (rf"\textbf{{{x:.0f}}}" if b else f"{x:.0f}") for x, b in v]))
            if m.startswith("AHR"):
                rows.append(r"\midrule")
        table(out, "pca", "l" + "c" * len(g), ["Method"] + [pn(p) for p in g.index], rows,
              "Robust PCA: median number of function evaluations needed to come within a relative distance of $10^{-4}$ of the "
              "best value found by any method. The final values agree in almost all runs, so they cannot rank the methods. "
              "Step multipliers were transferred from the synthetic suite. BC: Breast Cancer, Ion: Ionosphere, Son: Sonar, "
              "Dig: Digits; W: Welsch loss, C: Cauchy loss.")
        sp = pca.groupby("problem").f_best.agg(lambda v: v.max() - v.min()).max()
        note("pca_spread", f"{sp:.2e}", "largest difference between any two final values of one PCA problem")
        miss = E[E.evals.isna()].groupby(["problem", "method"]).size()
        note("pca_missed_target", "; ".join(f"{p} {m}: {n}" for (p, m), n in miss.items()) or "none", f"runs that never reach the target, of {len(E)}")
        note("pca_problems", str(pca.problem.nunique()), "robust PCA problems that were run")

    # ---- sensitivity
    base = sens[(sens.setting == "base")]
    SM = sens.groupby(["setting", "problem", "method"], sort=False).gap.median()
    order = list(dict.fromkeys(sens.setting))
    sp = list(dict.fromkeys(sens.problem))
    lab = {"base": "baseline", "dR=0.05": r"$\Delta R=0.05$", "dR=0.50": r"$\Delta R=0.50$", "smax=0.10": r"$s_{\max}=0.10$",
           "smax=0.35": r"$s_{\max}=0.35$", "Rin=0.80": r"$[0.8,1.0]$", "Rin=0.40": r"$[0.4,0.6]$",
           "curv=1": r"only $\kappa^{(1)}$", "curv=2": r"only $\kappa^{(2)}$", "short=never": "never shorter",
           "short=always": "always free", "ema=0.50": r"$\gamma=0.50$", "ema=0.85": r"$\gamma=0.85$"}
    for b in B3:
        rows = []
        for s in order:
            shell = (s, sp[0], f"Proj-{b}") in SM.index
            for w in (W4 if shell else ["AHR"]):
                c = []
                for p in sp:
                    v = SM[(s, p, f"{w}-{b}")]
                    lo = min(SM[(s, p, f"{x}-{b}")] for x in W4) if shell else -1
                    c.append(rf"\textbf{{{num(v)}}}" if v <= lo + TOL else num(v))
                rows.append(" & ".join([lab[s] if w in ("Proj", "AHR") and (w == "Proj" or not shell) else "", sc(w)] + c))
            if shell:
                rows.append(r"\midrule")
        table(out, f"sens_{b.lower()}", "ll" + "c" * len(sp), ["Setting", "Operator"] + [sc(p) for p in sp], rows,
              f"Sensitivity for {sc(b)} at $D=20$ ({base.run.nunique()} runs, median optimality gap). The baseline is run "
              "once and is the common reference of all sweeps.", size="scriptsize")
        for p in sp:
            v = {s: SM[(s, p, f"AHR-{b}")] for s in ["base"] + [x for x in order if x[:3] in ("ema", "cur", "sho")]}
            r = rankdata(list(v.values()))[0]
            note(f"ahr_gain_sweep|{b}|{p}", f"range {min(v.values()):.4g} to {max(v.values()):.4g}; default {v['base']:.4g}; rank {r:g} of {len(v)}",
                 "effect of the choices inside AHR (rank 1 = lowest gap)")
    cap = {"base": 0.2, "dR=0.05": .2, "dR=0.50": .2, "smax=0.10": .1, "smax=0.35": .35, "Rin=0.80": .2, "Rin=0.40": .2}
    rin = {"base": 3.8, "dR=0.05": 3.95, "dR=0.50": 3.5, "smax=0.10": 3.8, "smax=0.35": 3.8, "Rin=0.80": .8, "Rin=0.40": .4}
    rows = []
    for s, sm in cap.items():
        g = sens[(sens.setting == s) & sens.method.str.startswith("Proj")]
        q = sens[(sens.setting == s) & ~sens.method.str.startswith("Proj")]
        bound = 100 * (2 * rin[s] * math.sin(0.5 * math.asin(sm / rin[s])) / sm - 1)
        obs = 100 * (g.max_step.max() / sm - 1)
        rows.append(" & ".join([lab[s], f"{sm / rin[s]:.3f}", num(bound, 2), num(max(obs, 0), 2), num(100 * g.cap.sum() / (g.fe.sum() - len(g)), 2),
                                f"{int(q.cap.sum())}", num(q.max_dip.max(), 2)]))
        note(f"step_cap|{s}", f"bound {bound:.4f}%; largest Proj excess {obs:.4f}%", "Lemma 1 against the observed excess")
    table(out, "stretch", "lcccccc", ["Setting", r"$s_{\max}/R_{\mathrm{in}}$", "Bound (\\%)", "Observed (\\%)", "Steps above (\\%)",
                                      "Geometric above", "Max. dip"], rows,
          "Step-cap excess of the projection operator against the bound of Lemma~\\ref{lem:stretch}. Steps above: share of the "
          "projected steps longer than $s_{\\max}$. Geometric above: number of such steps of the geometric operators. The excess depends on "
          "$s_{\\max}/R_{\\mathrm{in}}$ and is small when the inner radius is large.", size="scriptsize")

    # ---- escapes, timing
    e = esc.groupby(["problem", "D", "method", "setting"], sort=False).gap.median().unstack(["method", "setting"])
    x = excess(e).mean().unstack("setting")[["none", "sub", "full"]]
    table(out, "escape", "lccc", ["Method", "no escape", "half of the coordinates", "all coordinates"],
          [" & ".join([sc(m)] + [f"{v:.3f}" for v in x.loc[m]]) for m in ("Riem-GD", "Chord-GD", "AHR-GD")],
          f"Escape ablation with {sc('GD')} over {len(e)} synthetic benchmarks ({esc.run.nunique()} runs): mean "
          "$\\log_{10}$ distance to the best median of each benchmark (0 is best).")
    tm = tim.groupby(["D", "method"]).ms.median().unstack()
    rows = []
    for D in tm.index:
        for b in B3:
            r = tm.loc[D]
            o = [100 * (r[f"AHR-{b}"] / r[f"{w}-{b}"] - 1) for w in ("Riem", "Proj")]
            rows.append(" & ".join([str(D), b] + [f"{r[f'{w}-{b}']:.1f}" for w in W4] + [f"${o[0]:+.1f}$", f"${o[1]:+.1f}$"]))
            note(f"overhead|D={D}|{b}", f"{o[0]:+.1f}% vs Riem; {o[1]:+.1f}% vs Proj", "median CPU time with a cheap objective, one thread")
    table(out, "timing", "llcccccc", ["$D$", "Base"] + [f"{sc(w)} (ms)" for w in W4] + [r"\textsc{AHR}/\textsc{Riem} (\%)", r"\textsc{AHR}/\textsc{Proj} (\%)"], rows,
          "Median CPU time for 1000 evaluations of a very cheap quadratic objective, one process and one thread, random run order.")

    # ---- further number checks
    lam = T[T.method.str.startswith("AHR")].groupby(["problem", "method"], sort=False).avg_lam.mean().unstack()
    lam.to_csv(os.path.join(out, "csv", "mean_lambda.csv"))
    ok = [(lam.loc[p, "AHR-GD"] < lam.loc[p, "AHR-Mom"] < lam.loc[p, "AHR-Adam"]) for p in lam.index]
    note("lambda_order_GD<Mom<Adam", f"{sum(ok)} of {len(ok)} functions", "holds for: " + ", ".join(p for p, k in zip(lam.index, ok) if k))
    d = F["synthetic_AHR"]
    g = d[(d.method == "AHR-GD") & (d.opponent == "Chord-GD") & (d.D == dims[-1])]
    note(f"AHR-GD_vs_Chord-GD_D{dims[-1]}", "; ".join(f"{tag[r.problem]}:{r.result}" for r in g.itertuples()), "per function")
    d = F["synthetic_Chord"]
    for b in B3:
        g = d[(d.method == f"Chord-{b}") & (d.opponent == f"Riem-{b}") & d.problem.isin(["Ext-Ellips", "Bnd-Rosenbr", "InB-Rosenbr", "Inn-Ellips"])]
        note(f"wall_active|Chord-{b} vs Riem-{b}", "; ".join(f"{tag[r.problem]}{r.D}:{r.result}" for r in g.itertuples()), "problems with an active wall")
    frames = [tune, test, sens, esc, rd("eng_tune"), beam, pca]
    allr = pd.concat([f[["stage", "method", "fe", "infeasible"]] for f in frames if len(f)])
    geo = allr[~allr.method.str.startswith(("Proj", "SLSQP"))]
    note("runs_total", str(len(allr)), "all stages, timing excluded")
    note("runs_geometric", f"{len(geo)} runs; {int(geo.fe.sum())} evaluations; {int(geo.infeasible.sum())} infeasible", "Riem, Chord, constant lambda, AHR, RCG")
    pr = allr[allr.method.str.startswith("Proj")]
    note("runs_projected", f"{len(pr)} runs; {int(pr.fe.sum())} evaluations; {int(pr.infeasible.sum())} infeasible", "Proj")
    capall = pd.concat([f[["method", "cap"]] for f in frames if len(f)])
    note("cap_all_stages", f"{int(capall[~capall.method.str.startswith(('Proj', 'SLSQP'))].cap.sum())} steps above the cap", "all geometric runs")
    tm_ = tune.groupby(["method", "problem", "D", "sm"]).gap.median().unstack("sm")
    for m in FEAS:
        r = tm_.loc[m].round(9).rank(axis=1).mean()
        note(f"tuning_mean_rank|{m}", "; ".join(f"{k:g}: {v:.2f}" for k, v in r.items()), "mean rank of each multiplier on the tuning benchmarks")
    s = T[T.method == "SLSQP"]
    note("slsqp_infeasible_share", f"{100 * s.infeasible.sum() / s.fe.sum():.1f}%", "synthetic suite")
    note("ahr_vs_best_endpoint", "; ".join(f"{b}: {(10 ** (np.log10(med[f'AHR-{b}'] + TOL) - np.log10(med[[f'Riem-{b}', f'Chord-{b}']].min(axis=1) + TOL)).mean() - 1) * 100:+.1f}%"
                                         for b in B3), "geometric mean of the AHR median against the better of Riem and Chord")
    env = json.load(open(os.path.join(out, "environment.json")))
    for k, v in env.items():
        note(f"environment|{k}", v, "recorded during the run")
    pd.DataFrame(NUM, columns=["key", "value", "meaning"]).to_csv(os.path.join(out, "manuscript_numbers.csv"), index=False)

    figures(out, tune, T, med, lamfig, lam, ranks, cd, cdb, st, dims, steps["grid"])
    print(ranks.round(2).to_string())
    print(f"\n{len(NUM)} numbers written to manuscript_numbers.csv")
    for k, v, _ in NUM:
        if "|all bases vs" in k or k.startswith(("ahr_vs", "slsqp", "overhead", "lambda", "tuned_at")):
            print(f"  {k}: {v}")


# ---------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlelocation": "left", "axes.axisbelow": True})


def save(fig, out, name):
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figures", f"{name}.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figures(out, tune, T, med, lamfig, lam, ranks, cd, cdb, st, dims, grid):
    style()
    # step-size response on the tuning instances
    m = tune.groupby(["problem", "D", "method", "sm"], sort=False).gap.median().unstack(["method", "sm"])
    e = excess(m[[c for c in m.columns if c[0] in MAIN]]).mean()
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for a, b in zip(ax, B3):
        for w in W4:
            y = [e[(f"{w}-{b}", s)] for s in grid]
            a.plot(grid, y, color=COL[w], ls=DSH[w], marker=MRK[w], ms=4, lw=1.5, label=w)
        a.set_xscale("log", base=2)
        a.set_xticks(grid, [f"{g:g}" if i % 2 == 0 else "" for i, g in enumerate(grid)])
        a.set_title(BNAME[b])
        a.set_xlabel("Step multiplier")
        a.grid(axis="y", lw=0.4, alpha=0.4)
    ax[0].set_ylabel("Mean log$_{10}$ distance\nto the best median")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    save(fig, out, "fig_step_size")

    # constant lambda against AHR
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.4), layout="constrained")
    for a, b in zip(ax, B3):
        a.plot([0, .25, .5, .75, 1], lamfig[b][:5], color="#444444", marker="o", ms=4, lw=1.3, label=r"constant $\lambda$")
        a.axhline(lamfig[b][5], color=COL["AHR"], lw=1.8, ls="--", label="AHR (adaptive)")
        a.set_ylim(0, 1.15 * max(lamfig[b]) + 1e-3)
        a.set_xticks([0, .25, .5, .75, 1], ["0\nRiem", "", "0.5", "", "1\nChord"])
        a.set_title(BNAME[b])
        a.set_xlabel(r"$\lambda$")
        a.grid(axis="y", lw=0.4, alpha=0.4)
    ax[0].set_ylabel("Mean log$_{10}$ distance\nto the best median")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save(fig, out, "fig_fixed_lambda")

    # mean lambda per function
    fig, a = plt.subplots(figsize=(7.1, 2.6), layout="constrained")
    g = T[T.method.str.startswith("AHR")].groupby(["problem", "method", "D"], sort=False).avg_lam.mean().sort_index()
    for i, (b, c, k) in enumerate(zip(B3, ["#2F6DB3", "#B07A1E", "#1B8A5A", "#7A4FA3"], "osD^")):
        for j, p in enumerate(PORD):
            v = g[(p, f"AHR-{b}")]
            a.plot([j + 0.19 * (i - 1.5)] * 2, [v.min(), v.max()], color=c, lw=1.2)
            a.plot(j + 0.19 * (i - 1.5), v.mean(), k, color=c, ms=5, label=f"AHR-{b}" if j == 0 else None)
    a.set_xticks(range(len(PORD)), PORD, rotation=20, ha="right")
    a.axhline(0, color="#888888", lw=0.8, ls="--")
    a.set_ylabel(r"Mean $\lambda$ (0 = Riem, 1 = Chord)")
    a.grid(axis="y", lw=0.4, alpha=0.4)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4)
    save(fig, out, "fig_mean_lambda")

    # convergence at the largest dimension
    D = dims[-1]
    z = np.load(os.path.join(out, "blocks", f"test_D{D}_curves.npz"))
    fig, ax = plt.subplots(2, 4, figsize=(7.1, 4.4), sharex=True, sharey="col", layout="constrained")
    ck = np.linspace(0, 1000, 51)
    for r, b in enumerate(("Adam", "BB")):
        for a, p in zip(ax[r], ["Rot-Rastrig", "Rot-Ellips", "Ext-Ellips", "Inn-Ellips"]):
            for m0 in [f"{w}-{b}" for w in W4] + ["RCG"]:
                h = np.array([z[k] for k in z.files if k.startswith(f"{p}|{m0}|{st[m0]}|")])
                w = m0.split("-")[0]
                a.plot(ck, np.maximum(np.median(h, axis=0), 1e-8), color=COL[w], ls=DSH[w], lw=1.5,
                       label=w + ("+Esc" if w == "RCG" else ""))
            a.set_yscale("log")
            a.set_xticks([0, 500, 1000])
            a.grid(lw=0.4, alpha=0.4)
            if p == "Rot-Rastrig":
                a.set_yticks([30, 50, 100, 200, 500], ["30", "50", "100", "200", "500"])
                a.minorticks_off()
            if r == 0:
                a.set_title(p)
            else:
                a.set_xlabel("Function evaluations")
        ax[r, 0].set_ylabel(f"{BNAME[b]}\nmedian optimality gap")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5)
    save(fig, out, "fig_convergence")

    # ranks with critical difference
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.8), layout="constrained")
    for a, c, x, t in zip(ax, ["synthetic", "beamforming"], [cd, cdb], ["Synthetic suite", "Simulated beamforming"]):
        r = ranks[c].sort_values(ascending=False)
        a.axvspan(r.min(), r.min() + x, color="#DDDDDD", alpha=0.6, lw=0, label="within the critical difference of the best")
        for i, (m0, v) in enumerate(r.items()):
            w = m0.split("-")[0]
            a.plot(v, i, MRK[w], color=COL[w], ms=5.5)
        a.set_yticks(range(len(r)), [m0 + ("+Esc" if m0 == "RCG" else "") for m0 in r.index])
        a.set_xlabel("Mean rank (1 = best)")
        a.set_title(t)
        a.grid(axis="x", lw=0.4, alpha=0.4)
        a.margins(y=0.05)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center")
    save(fig, out, "fig_ranks")


if __name__ == "__main__":
    main()
