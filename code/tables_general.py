"""tables_general.py -- the two LaTeX tables and the figure of the additional study in the paper.

    python tables_general.py --out results_general        (after analyse_general.py)

Writes <out>/paper/tab_general.tex, tab_general_functions.tex and fig_general.pdf.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import numpy as np
import pandas as pd
import gen_core as G
import run_general as RG
import analyse_study as S
from analyse_general import wide
import matplotlib.pyplot as plt

B3, W4 = S.B3, S.W4
OPP = ["Proj", "Riem", "Chord", "RCG"]
LEVELS = ["0", "0.01", "0.1", "0.5"]


def count(d):
    return "/".join(str(int((d.result == x).sum())) for x in ("win", "ns", "loss"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_general")
    out = ap.parse_args().out
    dst = os.path.join(out, "paper")
    os.makedirs(dst, exist_ok=True)

    def fam(k):
        d = pd.read_csv(os.path.join(out, "csv", f"paired_{k}.csv"))
        return d.assign(op=d.opponent.str.split("-").str[0], base=d.method.str.split("-").str[1])

    # ---- all experiments
    s = [r"\begin{table}[p]", r"  \centering", r"  \footnotesize", r"  \setlength{\tabcolsep}{5pt}",
         r"  \caption{Additional experiments: significant wins / not significant / significant losses of \textsc{AHR} over all "
         r"four base optimizers, after Holm correction inside each line ($m$ tests). Selected: multipliers chosen on separate "
         r"instances of the same experiment; main: multipliers of Table~\ref{tab:steps}. Some functions occur in several lines, "
         r"so the counts of different lines must not be added.}",
         r"  \label{tab:general}", r"  \begin{tabular}{@{}llccccc@{}}", r"    \toprule",
         r"    Experiment & Multiplier & $m$ & \textsc{Proj} & \textsc{Riem} & \textsc{Chord} & \textsc{RCG+Esc} \\", r"    \midrule"]

    def line(name, mult, k):
        d = fam(k)
        s.append("    " + " & ".join([name, mult, str(len(d))] + [count(d[d.op == o]) for o in OPP]) + r" \\")
    for name, k in ((r"New functions, $D\in\{20,100,200\}$", "new"), (r"Main functions, $D\in\{100,200\}$", "old")):
        line(name, "selected", k + "_tuned")
        line("", "main", k + "_frozen")
    s.append(r"    \midrule")
    for lv, name in zip(LEVELS, ("No gradient noise", r"Gradient noise 1\%", r"Gradient noise 10\%", r"Gradient noise 50\%")):
        line(name, "selected", f"noise_tuned_{lv}")
        line("", "main", f"noise_frozen_{lv}")
    s.append(r"    \midrule")
    for a, b in (("3.8", "4.0"), ("2.0", "4.0"), ("0.8", "1.0"), ("0.4", "0.6")):
        line(f"Shell $[{a}, {b}]$", "main", f"shell_{a}_{b}")
    s.append(r"    \midrule")
    for n in RG.CKPT:
        line(f"{n} evaluations", "main", f"budget_{n}")
    s.append(r"    \midrule")
    line("Real data, full gradient", "main", "real_batch_all")
    line("Real data, batches of 32", "main", "real_batch_32")
    s += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    with open(os.path.join(dst, "tab_general.tex"), "w") as fh:
        fh.write("\n".join(s))

    # ---- by function
    s = [r"\begin{table}[t]", r"  \centering", r"  \footnotesize",
         r"  \caption{\textsc{AHR} against \textsc{Proj} by function in the additional experiments with selected multipliers: "
         r"significant wins / not significant / significant losses over the dimensions of Table~\ref{tab:general_design}.}",
         r"  \label{tab:general_functions}", r"  \begin{tabular}{@{}lccccc@{}}", r"    \toprule",
         r"    Function & \textsc{GD} & \textsc{Mom} & \textsc{Adam} & \textsc{BB} & All \\", r"    \midrule"]
    for k, names in (("new_tuned", G.NEW_NAMES), ("old_tuned", G.OLD_NAMES)):
        d = fam(k)
        d = d[d.op == "Proj"]
        for p in names:
            g = d[d.problem == p]
            s.append("    " + " & ".join([rf"\textsc{{{p}}}"] + [count(g[g.base == b]) for b in B3] + [count(g)]) + r" \\")
        s.append(r"    \midrule" if k == "new_tuned" else r"    \bottomrule")
    s += [r"  \end{tabular}", r"\end{table}", ""]
    with open(os.path.join(dst, "tab_general_functions.tex"), "w") as fh:
        fh.write("\n".join(s))

    # ---- figure: gradient noise and budget
    steps = json.load(open(os.path.join(out, "steps_general.json")))
    main16 = [f"{w}-{b}" for b in B3 for w in W4]

    def dist(w):
        return S.excess(w.groupby(level=["problem", "D"], sort=False).median()[main16]).mean()
    noise = {}
    for lv in LEVELS:
        t = pd.read_csv(os.path.join(out, "blocks", f"noise_test_{lv}.csv"))
        noise[lv] = dist(wide(t.assign(gap=t.gap.clip(lower=0)), steps[f"noise={lv}"]))
    z = np.load(os.path.join(out, "blocks", "budget_curves.npz"))
    cur = pd.DataFrame([(*k.split("|"), *z[k]) for k in z.files], columns=["problem", "D", "method", "run"] + RG.CKPT)
    budget = {n: dist(cur.assign(v=cur[n].clip(lower=0)).pivot_table(index=["problem", "D", "run"], columns="method", values="v",
                                                                    sort=False)) for n in RG.CKPT}
    S.style()
    plt.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, ax = plt.subplots(2, 4, figsize=(7.1, 4.3), sharey="row", layout="constrained")
    for r, (d, xs) in enumerate(((noise, LEVELS), (budget, RG.CKPT))):
        for a, b in zip(ax[r], B3):
            for w in W4:
                a.plot(range(4) if r == 0 else xs, [d[x][f"{w}-{b}"] for x in xs], color=S.COL[w], marker=S.MRK[w], ls=S.DSH[w],
                       ms=4, lw=1.8 if w == "AHR" else 1.3, label=w, zorder=3 if w == "AHR" else 2, clip_on=False)
            if r == 0:
                a.set_xticks(range(4), ["0", "1%", "10%", "50%"])
                a.set_title(S.BNAME[b])
                a.set_xlabel("Gradient noise")
            else:
                a.set_xscale("log")
                a.set_xticks([100, 1000, 5000], ["100", "1000", "5000"])
                a.minorticks_off()
                a.set_xlabel("Evaluations")
            a.grid(axis="y", lw=0.4, alpha=0.4)
            a.set_ylim(-0.1, 3.3 if r == 0 else 4.1)
            a.set_yticks(range(4) if r == 0 else range(5))
        ax[r, 0].set_ylabel("Mean log$_{10}$ distance\nto the best median")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    fig.savefig(os.path.join(dst, "fig_general.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Written:", dst)
    print("AHR-BB, noise:", {k: round(float(v["AHR-BB"]), 2) for k, v in noise.items()})
    print("AHR-BB, budget:", {k: round(float(v["AHR-BB"]), 2) for k, v in budget.items()})


if __name__ == "__main__":
    main()
