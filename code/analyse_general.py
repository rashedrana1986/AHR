"""analyse_general.py -- statistics, figures and a plain report of the generalisation study.

    python analyse_general.py --out results_general

Every experiment of the protocol is reported, whatever its outcome.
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
import ahr_core as C
import gen_core as G
import analyse_study as S
import matplotlib.pyplot as plt

B3, W4, FEAS = S.B3, S.W4, S.FEAS
GAIN = [p[0] for p in G.NEW if p[2]]
OPP = ["Proj", "Riem", "Chord"]


def comps(first="AHR", rcg=True):
    return [(f"{first}-{b}", o) for b in B3 for o in [f"{w}-{b}" for w in OPP] + (["RCG"] if rcg else [])]


def wide(df, step, val="gap"):
    """One row per (problem, D, run), one column per method at its multiplier."""
    d = df[np.isclose(df.sm, df.method.map(step).astype(float).fillna(-1.0))]
    d = d.drop_duplicates(["problem", "D", "run", "method"])
    return d.pivot_table(index=["problem", "D", "run"], columns="method", values=val, sort=False)


def wnl(d, opp=None, base=None):
    if opp:
        d = d[d.opponent.str.split("-").str[0] == opp]
    if base:
        d = d[d.method.str.endswith("-" + base)]
    return tuple(int((d.result == x).sum()) for x in ("win", "ns", "loss"))


def txt(t):
    return f"{t[0]} / {t[1]} / {t[2]}"


def ratio(w, base):
    """Geometric mean over the benchmarks of median(AHR) / median(Proj); below 1 is better for AHR."""
    m = w.groupby(level=["problem", "D"], sort=False).median().clip(lower=0) + S.TOL
    return float(10 ** (np.log10(m[f"AHR-{base}"]) - np.log10(m[f"Proj-{base}"])).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_general")
    out = ap.parse_args().out
    for d in ("csv", "figures"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    steps = json.load(open(os.path.join(out, "steps_general.json")))
    frozen = steps["frozen"]

    def rd(name):
        p = os.path.join(out, "blocks", name + ".csv")
        d = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
        if len(d) and name != "real":
            d["gap"] = d.gap.clip(lower=0)
        return d
    L, allrows, fams = [], [], {}
    say = L.append
    say("# Generalisation study of AHR\n")
    say("Entries are significant wins / not significant / significant losses of AHR (paired Wilcoxon tests, Holm "
        "correction within each experiment, level 0.05). `frozen`: step multipliers of the main study, not changed. "
        "`tuned`: multipliers selected on separate instances of the same suite.\n")

    def experiment(key, title, w, first="AHR", rcg=True):
        cs = [c for c in comps(first, rcg) if c[0] in w and c[1] in w]
        d = S.family(w, cs, key)
        d.to_csv(os.path.join(out, "csv", f"paired_{key}.csv"), index=False)
        fams[key] = d
        for o in OPP:
            allrows.append((key, title, first, o, *wnl(d, o)))
        return d

    def block_table(keys):
        say("| Experiment | against | GD | Mom | Adam | BB | all |")
        say("|---|---|---|---|---|---|---|")
        for k, name in keys:
            for o in OPP:
                say(f"| {name if o == 'Proj' else ''} | {o} | " + " | ".join(txt(wnl(fams[k], o, b)) for b in B3) + f" | **{txt(wnl(fams[k], o))}** |")
        say("")

    # ---- 1 and 2: new families, high dimension
    test = rd("gen_test")
    test["suite"] = np.where(test.problem.isin(G.NEW_NAMES), "new", "old")
    keys, W = [], {}
    for suite, name in (("new", "new families"), ("old", "main functions, high dimension")):
        for lab, st in (("tuned", steps[suite]), ("frozen", frozen)):
            k = f"{suite}_{lab}"
            W[k] = wide(test[test.suite == suite], st)
            experiment(k, f"{name}, {lab}", W[k])
            keys.append((k, f"{name}, {lab}"))
    dims = sorted(test.D.unique())
    say(f"## 1. New problem families and higher dimension (D = {', '.join(map(str, dims))})\n")
    block_table(keys)
    say("Geometric mean of the ratio median(AHR) / median(Proj); below 1 means a smaller gap for AHR:\n")
    say("| Suite | GD | Mom | Adam | BB |")
    say("|---|---|---|---|---|")
    for k, name in keys:
        say(f"| {name} | " + " | ".join(f"{ratio(W[k], b):.3g}" for b in B3) + " |")
    d = fams["new_tuned"]
    say("\nThe theory predicts a gain only for solutions on a wall with a non-zero gradient "
        f"({', '.join(GAIN)}). Against Proj, tuned:\n")
    say(f"- predicted families: {txt(wnl(d[d.problem.isin(GAIN)], 'Proj'))}")
    say(f"- other new families: {txt(wnl(d[~d.problem.isin(GAIN)], 'Proj'))}\n")
    say("| Family | " + " | ".join(f"D = {x}" for x in dims) + " |")
    say("|---|" + "---|" * len(dims))
    for p in G.NEW_NAMES + G.OLD_NAMES:
        k = "new_tuned" if p in G.NEW_NAMES else "old_tuned"
        g = fams[k][fams[k].problem == p]
        say(f"| {p} | " + " | ".join(txt(wnl(g[g.D == x], "Proj")) if (g.D == x).any() else "--" for x in dims) + " |")
    say("")
    for suite, name in (("new", "new families"), ("old", "main functions, high dimension")):
        med = W[f"{suite}_tuned"].groupby(level=["problem", "D"], sort=False).median()
        Rk, chi, p, cd = S.friedman(med, FEAS)
        r = Rk.mean().sort_values()
        r.to_csv(os.path.join(out, "csv", f"ranks_{suite}.csv"))
        say(f"Mean ranks, {name}: " + ", ".join(f"{m} {v:.2f}" for m, v in r.head(6).items()) + f" (Friedman p = {p:.1e}, CD = {cd:.2f}).\n")

    # ---- SPG
    say("## 2. AHR-BB against a spectral projected gradient method with line search (SPG)\n")
    say("SPG may reject trial points, which the rules of the paper do not allow; the rejected points count in the budget.\n")
    for suite, name in (("new", "new families"), ("old", "main functions, high dimension")):
        w = W[f"{suite}_frozen"]
        d = S.family(w, [("AHR-BB", "SPG"), ("Proj-BB", "SPG")], "spg")
        d.to_csv(os.path.join(out, "csv", f"paired_spg_{suite}.csv"), index=False)
        say(f"- {name}: AHR-BB against SPG {txt(wnl(d[d.method == 'AHR-BB']))}; Proj-BB against SPG {txt(wnl(d[d.method == 'Proj-BB']))}")
        allrows.append((f"spg_{suite}", f"SPG, {name}", "AHR-BB", "SPG", *wnl(d[d.method == "AHR-BB"])))
    say("")

    # ---- noise
    say("## 3. Noisy gradients (16 functions)\n")
    say("The noise level is the relative root mean square error of the gradient. AHRs averages the curvature estimate.\n")
    levels = sorted(float(os.path.basename(f)[len("noise_test_"):-4]) for f in glob.glob(os.path.join(out, "blocks", "noise_test_*.csv")))
    dist = {}
    for lab in ("tuned", "frozen"):
        ks = []
        for lv in levels:
            t = rd(f"noise_test_{lv:g}")
            w = wide(t, steps[f"noise={lv:g}"] if lab == "tuned" else frozen)
            k = f"noise_{lab}_{lv:g}"
            experiment(k, f"noise {lv:g}, {lab}", w)
            experiment(k + "_smooth", f"noise {lv:g}, {lab}, AHRs", w, first="AHRs", rcg=False)
            ks.append((k, f"{lab}, level {lv:g}"))
            if lab == "tuned":
                e = S.excess(w.groupby(level=["problem", "D"], sort=False).median().drop(columns="SPG", errors="ignore")).mean()
                dist[lv] = e
        block_table(ks)
    say("AHRs against Proj, tuned: " + "; ".join(f"level {lv:g}: {txt(wnl(fams[f'noise_tuned_{lv:g}_smooth'], 'Proj'))}" for lv in levels) + "\n")

    # ---- shells
    say("## 4. Other shells (new families, frozen multipliers)\n")
    t = rd("shells")
    ks = []
    for s in dict.fromkeys(t.setting):
        k = "shell_" + s.strip("[]").replace(",", "_")
        experiment(k, f"shell {s}", wide(t[t.setting == s], frozen))
        ks.append((k, f"shell {s}"))
    block_table(ks)
    g = t[t.method.str.startswith("Proj")].groupby("setting", sort=False).max_step.max()
    say("Largest step of Proj (limit 0.2): " + ", ".join(f"{s}: {v:.6f}" for s, v in g.items()) + "\n")

    # ---- budget
    say("## 5. Evaluation budget (16 functions, frozen multipliers)\n")
    z = np.load(os.path.join(out, "blocks", "budget_curves.npz"))
    import run_general as RG
    rec = [(*k.split("|")[:2], k.split("|")[2], int(k.split("|")[3]), *z[k]) for k in z.files]
    cur = pd.DataFrame(rec, columns=["problem", "D", "method", "run"] + RG.CKPT)
    cur["D"] = cur.D.astype(int)
    ks, bdist = [], {}
    for n in RG.CKPT:
        w = cur.assign(v=cur[n].clip(lower=0)).pivot_table(index=["problem", "D", "run"], columns="method", values="v", sort=False)
        experiment(f"budget_{n}", f"{n} evaluations", w)
        bdist[n] = S.excess(w.groupby(level=["problem", "D"], sort=False).median()).mean()
        ks.append((f"budget_{n}", f"{n} evaluations"))
    block_table(ks)

    # ---- real data
    say("## 6. Real data (norm-limited softmax regression, frozen multipliers)\n")
    t = rd("real")
    ks = []
    for s in dict.fromkeys(t.setting):
        w = wide(t[t.setting == s], frozen, "f_best")
        k = "real_" + s.replace("=", "_")
        experiment(k, f"real data, {s}", w)
        ks.append((k, s))
        m = w.groupby(level=["problem", "D"], sort=False).median()
        m.T.to_csv(os.path.join(out, "csv", f"medians_{k}.csv"))
    block_table(ks)

    # ---- audit
    say("## 7. Feasibility and step limit\n")
    fr = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, "blocks", "*.csv"))], ignore_index=True)
    geo = ~fr.method.str.startswith(("Proj", "SPG"))
    say(f"- all runs: {len(fr)}; evaluations: {int(fr.fe.sum())}")
    say(f"- geometric operators: {int(geo.sum())} runs, {int(fr[geo].infeasible.sum())} infeasible evaluations, {int(fr[geo].cap.sum())} steps above the limit")
    say(f"- Proj: {int(fr[fr.method.str.startswith('Proj')].infeasible.sum())} infeasible evaluations, {int(fr[fr.method.str.startswith('Proj')].cap.sum())} steps above the limit\n")

    A = pd.DataFrame(allrows, columns=["experiment", "title", "method", "opponent", "win", "ns", "loss"])
    A.to_csv(os.path.join(out, "csv", "summary.csv"), index=False)
    say("## Summary against projection\n")
    say("| Experiment | wins / ns / losses | reading |")
    say("|---|---|---|")
    for r in A[(A.opponent == "Proj") & (A.method == "AHR")].itertuples():
        read = ("no significant difference" if r.win == r.loss == 0 else "AHR better" if r.loss == 0 else "AHR mostly better"
                if r.win >= 3 * r.loss else "Proj better" if r.win == 0 else "Proj mostly better" if r.loss >= 3 * r.win else "mixed")
        say(f"| {r.title} | {r.win} / {r.ns} / {r.loss} | {read} |")
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    figures(out, A, dist, bdist, levels)


def figures(out, A, dist, bdist, levels):
    S.style()
    # wins and losses against projection
    a = A[(A.opponent == "Proj") & (A.method == "AHR")].iloc[::-1]
    n = a[["win", "ns", "loss"]].sum(axis=1)
    fig, ax = plt.subplots(figsize=(7.1, 0.24 * len(a) + 0.9), layout="constrained")
    y = np.arange(len(a))
    ax.barh(y, 100 * a.win / n, color="#1B8A5A", label="AHR significantly better")
    ax.barh(y, -100 * a.loss / n, color="#C44E52", hatch="///", edgecolor="white", lw=0, label="projection significantly better")
    for i, r in enumerate(a.itertuples()):
        ax.text(100 * r.win / n.iloc[i] + 1, i, str(r.win), va="center", fontsize=7)
        ax.text(-100 * r.loss / n.iloc[i] - 1, i, str(r.loss), va="center", ha="right", fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, a.title)
    m = max(12.0, 1.15 * max((100 * a.win / n).max(), (100 * a.loss / n).max()))
    ax.set_xlim(-m, m)
    ax.set_xticks([v for v in ax.get_xticks() if abs(v) <= m], [f"{abs(v):g}" for v in ax.get_xticks() if abs(v) <= m])
    ax.set_xlabel("Share of the paired tests (%); the numbers are counts")
    ax.margins(y=0.01)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    S.save(fig, out, "fig_general_wins")

    # noise and budget
    for data, xs, name, lab in ((dist, levels, "fig_general_noise", "Relative gradient noise"),
                                (bdist, sorted(bdist), "fig_general_budget", "Function evaluations")):
        fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.5), sharey=True, layout="constrained")
        for a, b in zip(ax, B3):
            ops = W4 + (["AHRs"] if name.endswith("noise") else [])
            for w in ops:
                pos = range(len(xs)) if name.endswith("noise") else xs
                a.plot(pos, [data[x][f"{w}-{b}"] for x in xs], color=S.COL.get(w, "#8C6D1F"), ls=S.DSH.get(w, (0, (1, 1))),
                       marker=S.MRK.get(w, "P"), ms=4, lw=1.4, label=w)
            if name.endswith("noise"):
                a.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
            else:
                a.set_xscale("log")
                a.set_xticks([100, 1000, 5000], ["100", "1000", "5000"])
                a.minorticks_off()
            a.set_title(S.BNAME[b])
            a.set_xlabel(lab)
            a.grid(axis="y", lw=0.4, alpha=0.4)
        ax[0].set_ylabel("Mean log$_{10}$ distance\nto the best median")
        fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=5)
        S.save(fig, out, name)


if __name__ == "__main__":
    main()
