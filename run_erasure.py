"""Artifact controls for the probe results: source-grouped CV + LEACE erasure.

Question: when a form-blind context representation predicts which form a speaker
used, how much of that is (a) source-specific habits, (b) annotated meaning,
(c) annotated non-meaning factors, and how much is left over?

Uses the embeddings cached by run_probes.py (probe_cache/<slug>/), averaged over
the last 4 layers by default. Every probe is the same z-score -> PCA -> logistic
regression as run_probes.py, with a permutation null. Erasers are fit on the
training fold only.

Conditions (each adds to the one before, except the last three alternatives):
    base          stratified 5-fold CV (as in run_probes.py)
    group         folds never split a corpus `source` (blog, magazine, show...)
    -meaning      group + LEACE-erase the manual sense tag and metaphor flag
    -nonmeaning   group + erase genre proxy (web domain vs. other), transitivity,
                  and the target's character position
    -all          group + erase all of the above
    -form         (sense task only) group + erase the attested-form label

With --extra (all source-grouped):
    -genre, -transitive, -position   each non-meaning variable alone
    -X~shuffled   erase a row-shuffled copy of X: same dimensionality, no
                  content. Measures the accuracy cost of erasure itself.

Tasks/representations follow run_probes.py: rep in {ctx, masked};
task in {form, form|sense, sense}.

Usage:
    uv run run_erasure.py --model bert-base-uncased
    uv run run_erasure.py --summarize        # combine all models' results
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import overabundance_common as common
from run_probes import _probe, build_units

REPS = ["ctx", "masked"]
CONDITIONS = {
    "form": ["base", "group", "-meaning", "-nonmeaning", "-all"],
    "form|sense": ["base", "group", "-meaning", "-nonmeaning", "-all"],
    "sense": ["base", "group", "-form"],
}
# --extra: decompose the non-meaning bundle, and control for the accuracy cost of
# erasing ANY variables of the same size (row-shuffled copies, "~shuffled").
EXTRA_CONDITIONS = {
    "form": ["-genre", "-transitive", "-position", "-meaning~shuffled", "-nonmeaning~shuffled", "-all~shuffled"],
    "form|sense": ["-genre", "-transitive", "-position", "-nonmeaning~shuffled", "-all~shuffled"],
    "sense": ["-form~shuffled"],
}
SINGLE = {"genre": 0, "transitive": 1, "position": 2}
WEB_RE = r"\.(?:com|org|net|edu|gov|cc|uk|au|ca|us|info|co)\b|^\.\.\."


def covariates(records, df: pd.DataFrame) -> dict:
    """Token-level nuisance matrices, aligned with `records`."""
    rows = [int(r["cache_key"].split(":")[1]) for r in records]
    d = df.loc[rows].reset_index(drop=True)
    sense = pd.get_dummies(d["meaning_index"].astype(str)).to_numpy(float)
    metaphor = d["metaphor"].astype(str).str.strip().map({"1": 1.0, "?": 0.5}).fillna(0.0).to_numpy()
    web = d["source"].astype(str).str.contains(WEB_RE, regex=True).to_numpy(float)
    transitive = d["transitive"].fillna(0).to_numpy(float)
    position = np.array([r["target_start"] for r in records], dtype=float)
    meaning = np.c_[sense, metaphor]
    nonmeaning = np.c_[web, transitive, position]
    return {
        "meaning": meaning,
        "nonmeaning": nonmeaning,
        "all": np.c_[meaning, nonmeaning],
        "source": d["source"].astype(str).to_numpy(),
    }


def _erase_matrix(cond, rows, cov, form, rng):
    key = cond[1:].removesuffix("~shuffled")
    if key == "form":
        m = pd.get_dummies(form[rows]).to_numpy(float)
    elif key in SINGLE:
        m = cov["nonmeaning"][rows][:, [SINGLE[key]]]
    else:
        m = cov[key][rows]
    return m[rng.permutation(len(m))] if cond.endswith("~shuffled") else m


def _run_unit(task, unit_id, rows, y, reps, cov, form, n_perm, seed, conditions=CONDITIONS):
    rng = np.random.default_rng(seed)
    out = []
    for rep, X in reps.items():
        for cond in conditions[task]:
            groups = None if cond == "base" else cov["source"][rows]
            erase = _erase_matrix(cond, rows, cov, form, rng) if cond.startswith("-") else None
            real, null = _probe(X, y, n_perm, rng, groups=groups, erase=erase)
            out.append({
                "task": task, "unit": unit_id, "rep": rep, "condition": cond, "n": len(y),
                "bal_acc": real, "null_mean": null.mean(), "selectivity": real - null.mean(),
                "p_perm": (1 + (null >= real).sum()) / (1 + len(null)),
            })
    return out


def run_model(model: str, n_perm: int, n_layers_avg: int, n_jobs: int, extra: bool = False) -> None:
    slug = common.model_slug(model.replace("random:", "random_"))
    cache_dir = os.path.join("probe_cache", slug)
    records = common.load_records()
    df = common.load_flexemes_tsv()
    E = {n: np.load(os.path.join(cache_dir, f"{n}.npy"), mmap_mode="r") for n in ["orig", "art", "masked"]}
    assert len(E["orig"]) == len(records), "probe cache does not match flexemes.tsv; re-run run_probes.py"

    def last_k(name, rows):
        return np.asarray(E[name][rows][:, -n_layers_avg:], dtype=np.float32).mean(axis=1)

    meta = pd.DataFrame({
        "lexeme": [r["lexeme"] for r in records], "mps": [r["mps"] for r in records],
        "form": [r["original_form"] for r in records], "sense": [str(r["meaning_index"]) for r in records],
    })
    cov = covariates(records, df)
    form = meta["form"].to_numpy()

    def reps_for(rows):
        return {"ctx": (last_k("orig", rows) + last_k("art", rows)) / 2, "masked": last_k("masked", rows)}

    units = build_units(meta)
    print(f"{slug}: {len(units)} units, last {n_layers_avg} layers averaged")
    results = Parallel(n_jobs=n_jobs, verbose=2)(
        delayed(_run_unit)(task, uid, rows, y, reps_for(rows), cov, form, n_perm, seed,
                           EXTRA_CONDITIONS if extra else CONDITIONS)
        for seed, (task, uid, rows, y) in enumerate(units)
    )
    out = pd.DataFrame([row for unit in results for row in unit])
    out.insert(0, "model", slug)
    os.makedirs("probe_results", exist_ok=True)
    path = os.path.join("probe_results", f"erasure_results_{'extra_' if extra else ''}{slug}.tsv")
    out.to_csv(path, sep="\t", index=False)
    print(out.groupby(["task", "rep", "condition"], sort=False)["selectivity"].mean().round(3).to_string())
    print(f"Wrote {path}")


def summarize() -> None:
    df = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(glob.glob("probe_results/erasure_results_*.tsv"))])
    order = {c: i for i, c in enumerate(dict.fromkeys(CONDITIONS["form"] + EXTRA_CONDITIONS["form"] + CONDITIONS["sense"] + EXTRA_CONDITIONS["sense"]))}
    df = df.sort_values(["task", "rep", "condition"], key=lambda s: s.map(order) if s.name == "condition" else s)
    g = df.groupby(["task", "rep", "condition", "model"], sort=False)
    summ = g.agg(n_units=("unit", "size"), bal_acc=("bal_acc", "mean"), selectivity=("selectivity", "mean"),
                 frac_p05=("p_perm", lambda p: (p <= 0.05).mean())).reset_index()
    summ.to_csv("probe_results/erasure_summary.tsv", sep="\t", index=False)
    wide = summ.pivot_table(index=["task", "rep", "condition"], columns="model", values="selectivity", sort=False)
    trained = [c for c in wide.columns if not c.startswith("random_")]
    rand = [c for c in wide.columns if c.startswith("random_")]
    if rand:
        wide["trained_mean - untrained"] = wide[trained].mean(axis=1) - wide[rand[0]]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(wide.round(3).to_string())
    wide.round(4).to_csv("probe_results/erasure_headline.tsv", sep="\t")
    print("Wrote probe_results/erasure_summary.tsv and probe_results/erasure_headline.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Model id used with run_probes.py (or random:<id>).")
    ap.add_argument("--summarize", action="store_true", help="Combine existing erasure results.")
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--last-layers", type=int, default=4, help="Average this many final layers.")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--extra", action="store_true", help="Run the decomposition / shuffled-control conditions.")
    args = ap.parse_args()
    if args.summarize:
        summarize()
    else:
        run_model(args.model, args.n_perm, args.last_layers, args.n_jobs, extra=args.extra)


if __name__ == "__main__":
    main()
