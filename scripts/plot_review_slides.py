# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0.0", "pandas>=2.0.0", "matplotlib>=3.8"]
# ///
"""Per-unit (disaggregated) charts for slides/methods_review_slides.md and METHODS_REVIEW.md.

Reads probe_results/erasure_results_*.tsv (run_erasure.py, with and without
--extra). One row there = one unit (a system, or one sense within a system) x
model x condition. All charts use the form-symmetric context embedding ("ctx"),
last 4 layers, and plot selectivity = balanced accuracy - permutation-null mean,
in percentage points, so 0 = chance for every unit.

Writes to slides/img/:
  units_by_task.png      per-unit selectivity for each label, per model (box + points)
  erasure_units_{form,within_sense}.png  per-unit selectivity under each control/erasure condition
  residue_by_system.png  per-system selectivity before vs. after erasing all four variables
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "slides/img"
MODELS = {  # slug -> (label, color); untrained is gray everywhere, as in docs/probes
    "random_bert-base-uncased": ("Untrained\nBERT", "#77766f"),
    "bert-base-uncased": ("BERT", "#2a78d6"),
    "answerdotai_ModernBERT-base": ("ModernBERT", "#eb6834"),
    "kanishka_GlossBERT": ("GlossBERT", "#1baf7a"),
}
TRAINED, UNTRAINED = "#2a78d6", "#77766f"
INK = "#333333"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def load() -> pd.DataFrame:
    d = pd.concat(pd.read_csv(p, sep="\t") for p in glob.glob("probe_results/erasure_results_*.tsv"))
    d = d[d["rep"] == "ctx"].copy()
    d["sel"] = 100 * d["selectivity"]
    return d


def _box(ax, data, positions, color, width=0.6, points=True, seed=0):
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 2}, whiskerprops={"color": color, "lw": 1.5},
                    capprops={"color": color, "lw": 1.5}, boxprops={"lw": 0})
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.28)
    if points:
        rng = np.random.default_rng(seed)
        for x, vals in zip(positions, data):
            ax.scatter(x + rng.uniform(-width / 3, width / 3, len(vals)), vals, s=9, color=color,
                       alpha=0.75, linewidths=0, zorder=3)


def _zero(ax, ticks):
    ax.axhline(0, color=INK, lw=1, ls="--", zorder=1)
    ax.set_yticks(ticks, ["chance" if v == 0 else f"{v:+d}".replace("-", "\u2212") for v in ticks])


def chart_units_by_task(d):
    tasks = [("sense", "Sense tag"), ("form", "Attested form"), ("form|sense", "Attested form within one sense")]
    base = d[d["condition"] == "base"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True)
    for ax, (task, title) in zip(axes, tasks):
        sub = base[base["task"] == task]
        n_units = sub["unit"].nunique()
        for i, (slug, (label, color)) in enumerate(MODELS.items()):
            vals = sub.loc[sub["model"] == slug, "sel"].to_numpy()
            _box(ax, [vals], [i], color, seed=i)
            ax.text(i, 80, f"mean {vals.mean():+.0f}", ha="center", va="bottom", fontsize=10.5, color=INK)
        _zero(ax, [-20, 0, 20, 40, 60])
        ax.set_xticks(range(len(MODELS)), [lab for lab, _ in MODELS.values()], fontsize=10.5)
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{title}\n({n_units} units)", fontsize=12.5)
    axes[0].set_ylabel("Balanced accuracy minus chance\n(percentage points, one dot per unit)")
    axes[0].set_ylim(-30, 86)
    fig.suptitle("Per-unit classifier accuracy above chance (form-symmetric context embedding, last 4 layers)",
                 x=0.01, ha="left", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "units_by_task.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


CONDITIONS = [("base", "Standard\nCV"), ("group", "Source-\ngrouped CV"), ("-position", "Erase\nposition"),
              ("-transitive", "Erase\ntransitivity"), ("-genre", "Erase\ngenre proxy"),
              ("-meaning", "Erase sense\n+ metaphor"), ("-all", "Erase all\nfour"),
              ("-all~shuffled", "Control:\nerase shuffled\ncopy of all four")]


ERASURE_TASKS = {"form": ("Attested form (76 systems)", "erasure_units_form.png"),
                 "form|sense": ("Attested form within one sense (125 units)", "erasure_units_within_sense.png")}


def chart_erasure(d, task):
    title, fname = ERASURE_TASKS[task]
    fig, ax = plt.subplots(figsize=(14, 5.6))
    sub = d[d["task"] == task]
    trained = sub[~sub["model"].str.startswith("random")].groupby(["condition", "unit"])["sel"].mean()
    untrained = sub[sub["model"].str.startswith("random")].set_index(["condition", "unit"])["sel"]
    for i, (cond, _) in enumerate(CONDITIONS):
        t, u = trained.loc[cond].to_numpy(), untrained.loc[cond].to_numpy()
        _box(ax, [t], [i - 0.2], TRAINED, width=0.36, seed=i)
        _box(ax, [u], [i + 0.2], UNTRAINED, width=0.36, seed=100 + i)
        ax.text(i - 0.2, 60, f"{t.mean():+.0f}", ha="center", fontsize=12, color=TRAINED, fontweight="bold")
        ax.text(i + 0.2, 60, f"{u.mean():+.0f}", ha="center", fontsize=12, color=UNTRAINED, fontweight="bold")
    ax.axvline(len(CONDITIONS) - 1.5, color="#bbbbbb", lw=1)
    _zero(ax, [-20, 0, 20, 40])
    ax.set_ylim(-30, 68)
    ax.set_ylabel("Points above chance\n(one dot per unit)")
    ax.set_xticks(range(len(CONDITIONS)), [lab for _, lab in CONDITIONS], fontsize=12)
    ax.tick_params(axis="x", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRAINED, alpha=0.5), plt.Rectangle((0, 0), 1, 1, color=UNTRAINED, alpha=0.5)]
    ax.legend(handles, ["Trained models (per-unit mean of BERT, ModernBERT, GlossBERT)", "Untrained BERT"],
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=12)
    ax.set_title(f"{title}: per-unit accuracy above chance under each control (numbers = means)",
                 loc="left", fontsize=13.5, pad=34)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=160, bbox_inches="tight")
    plt.close(fig)


LABEL_OFFSET = {"strive__ppt": (-6, 2), "show__ppt": (-6, -4), "tear__ppt": (6, -14)}  # avoid overlapping labels


def chart_residue(d, label_top=8):
    sub = d[(d["task"] == "form") & ~d["model"].str.startswith("random")]
    w = sub.groupby(["unit", "condition"])["sel"].mean().unstack()
    x, y = w["group"], w["-all"]
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    lim = (-22, 62)
    ax.plot(lim, lim, color="#bbbbbb", lw=1, zorder=1)
    ax.text(50, 52.5, "no change", color="#888888", fontsize=10, rotation=35, ha="center")
    _zero(ax, [-20, 0, 20, 40, 60])
    ax.axvline(0, color=INK, lw=1, ls="--", zorder=1)
    ax.set_xticks([-20, 0, 20, 40, 60], ["\u221220", "chance", "+20", "+40", "+60"])
    ax.scatter(x, y, s=28, color=TRAINED, alpha=0.8, linewidths=0, zorder=3)
    forms = pd.read_csv("flexemes.tsv", sep="\t").groupby(["lexeme", "mps"])["form"].unique()
    for unit in y.sort_values(ascending=False).index[:label_top]:
        lemma, cell = unit.split("__")
        dx, dy = LABEL_OFFSET.get(unit, (6, 2))
        ax.annotate("/".join(sorted(forms[(lemma, cell)])) + f" ({cell})", (x[unit], y[unit]),
                    xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", fontsize=10.5, color=INK)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Before erasure: source-grouped CV (points above chance)")
    ax.set_ylabel("After erasing all four variables (points above chance)")
    ax.set_title(f"Attested form, per system: what survives erasure\n"
                 f"(trained-model mean; median after erasure {y.median():+.0f}; "
                 f"{(y > 10).sum()} of {len(y)} systems above +10)", loc="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "residue_by_system.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    chart_units_by_task(d)
    for task in ERASURE_TASKS:
        chart_erasure(d, task)
    chart_residue(d)
    print(f"Wrote charts to {OUT}/")


if __name__ == "__main__":
    main()
