# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0.0", "pandas>=2.0.0", "matplotlib>=3.8"]
# ///
"""Summarize run_probes.py output across models.

Writes:
  probe_results/probe_summary.tsv    mean over units, per model/task/rep/layer
  probe_results/probe_headline.tsv   last-4-layer and best-layer numbers per model/task/rep
  docs/probes/probe_selectivity_by_layer.png
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASKS = ["sense", "form", "form|sense"]
TASK_TITLES = {"sense": "rep → sense", "form": "rep → attested form", "form|sense": "rep → form, within one sense"}
REPS = ["orig", "ctx", "masked"]
REP_TITLES = {"orig": "orig (attested target)", "ctx": "ctx = (orig+art)/2", "masked": "masked target"}
TRAINED = {  # fixed categorical order (validated palette slots 1-3)
    "bert-base-uncased": ("BERT", "#2a78d6"),
    "answerdotai_ModernBERT-base": ("ModernBERT", "#eb6834"),
    "kanishka_GlossBERT": ("GlossBERT", "#1baf7a"),
}
BASELINE = ("random_bert-base-uncased", "untrained BERT")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "task", "rep", "layer"])
    out = g.agg(
        n_units=("unit", "size"),
        bal_acc=("bal_acc", "mean"),
        null_mean=("null_mean", "mean"),
        selectivity=("selectivity", "mean"),
        sel_se=("selectivity", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        frac_p05=("p_perm", lambda p: (p <= 0.05).mean()),
        n_layers=("n_layers", "first"),
    ).reset_index()
    return out


def headline(summ: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, task, rep), g in summ.groupby(["model", "task", "rep"]):
        last4 = g[g["layer"] == "last4"].iloc[0]
        numeric = g[g["layer"] != "last4"].copy()
        best = numeric.loc[numeric["selectivity"].idxmax()]
        rows.append({
            "model": model, "task": task, "rep": rep, "n_units": int(last4["n_units"]),
            "last4_bal_acc": last4["bal_acc"], "last4_null": last4["null_mean"],
            "last4_selectivity": last4["selectivity"], "last4_frac_p05": last4["frac_p05"],
            "best_layer": f"{best['layer']}/{int(best['n_layers'])}", "best_selectivity": best["selectivity"],
        })
    out = pd.DataFrame(rows)
    b = base.groupby("model")["bal_acc"].mean().rename("sense_only_to_form_bal_acc").reset_index()
    return out.merge(b, on="model", how="left")


def plot(summ: pd.DataFrame, path: str) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(TASKS), len(REPS), figsize=(11, 8.5), sharex=True, sharey="row")
    num = summ[summ["layer"] != "last4"].copy()
    num["depth"] = num["layer"].astype(int) / num["n_layers"]
    for i, task in enumerate(TASKS):
        for j, rep in enumerate(REPS):
            ax = axes[i, j]
            ax.axhline(0, color="#b5b4ad", lw=1)
            ax.grid(axis="y", color="#ecebe6", lw=0.8)
            sub = num[(num["task"] == task) & (num["rep"] == rep)]
            series = [(m, lab, col, "-") for m, (lab, col) in TRAINED.items()] + [(BASELINE[0], BASELINE[1], "#77766f", "--")]
            for model, label, color, ls in series:
                s = sub[sub["model"] == model].sort_values("depth")
                if s.empty:
                    continue
                ax.fill_between(s["depth"], s["selectivity"] - 1.96 * s["sel_se"], s["selectivity"] + 1.96 * s["sel_se"], color=color, alpha=0.12, lw=0)
                ax.plot(s["depth"], s["selectivity"], color=color, lw=2, ls=ls, label=label)
                if j == len(REPS) - 1 and model == BASELINE[0]:  # trained lines converge; legend names them
                    ax.annotate(label, (1.0, s["selectivity"].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                                va="center", fontsize=8, color="#3d3c37", annotation_clip=False)
            if i == 0:
                ax.set_title(REP_TITLES[rep], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{TASK_TITLES[task]}\nselectivity (bal. acc − null)")
            if i == len(TASKS) - 1:
                ax.set_xlabel("relative layer depth (0 = token embeddings)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Probe selectivity by layer (mean over systems; band = 95% CI)", y=1.03, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Wrote {path}")


def main() -> None:
    df = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob("probe_results/probe_results_*.tsv"))])
    df["layer"] = df["layer"].astype(str)
    base = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob("probe_results/sense_only_baseline_*.tsv"))])
    summ = summarize(df)
    summ.to_csv("probe_results/probe_summary.tsv", sep="\t", index=False)
    head = headline(summ, base)
    head.to_csv("probe_results/probe_headline.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(head.round(3).to_string(index=False))
    plot(summ, "docs/probes/probe_selectivity_by_layer.png")


if __name__ == "__main__":
    main()
