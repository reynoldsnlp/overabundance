"""Classifier (probe) analysis: replaces clustering/silhouette as the main test.

For each model this script

1. extracts, at EVERY layer, three vectors per corpus token:
     orig    target word in the attested sentence
     art     target word after swapping in the competing form
     masked  the target replaced by the tokenizer's mask token (context only)
   (cached as .npy under probe_cache/<slug>/)
2. trains cross-validated logistic-regression probes, separately within each
   system (lexeme + morphosyntactic cell), and compares each one with a
   permutation null (the same probe trained on shuffled labels).

Representations probed:
     orig    the attested target
     ctx     (orig + art) / 2. This is symmetric in the two forms, so it cannot
             encode WHICH form was written; it can only reflect context.
     masked  context only; the target form is hidden from the model

Tasks:
     sense        rep -> manual sense tag (senses with >= MIN_COUNT tokens)
     form         rep -> attested form
     form|sense   rep -> attested form, within one sense of one system
     (plus a no-embedding baseline: sense tag alone -> attested form)

Selectivity = balanced accuracy - mean balanced accuracy on shuffled labels
(Hewitt & Liang 2019). Features are z-scored per dimension inside each CV fold
(Timkey & van Schijndel 2021), then reduced with PCA, all fit on the training
fold only.

Usage:
    uv run run_probes.py --model bert-base-uncased
    uv run run_probes.py --model answerdotai/ModernBERT-base
    uv run run_probes.py --model random:bert-base-uncased   # untrained baseline
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

import overabundance_common as common

MIN_COUNT = 10  # minimum tokens per class for a label to be probed
REPS = ["orig", "ctx", "masked"]


# ---------------------------------------------------------------- extraction


def _load_model(model_arg: str):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    random_init = model_arg.startswith("random:")
    name = model_arg.removeprefix("random:")
    tokenizer = AutoTokenizer.from_pretrained(name)
    if random_init:
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(name))
    else:
        model = AutoModel.from_pretrained(name)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return tokenizer, model.to(device).eval(), device


def _embed_batch(tokenizer, model, device, sentences, words, starts):
    """Return array (batch, n_layers, hidden): mean over target subwords per layer."""
    import torch

    enc = tokenizer(sentences, return_tensors="pt", padding=True, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping").tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        hidden = torch.stack(model(**enc, output_hidden_states=True).hidden_states, dim=1)
    out = []
    for i, (word, start) in enumerate(zip(words, starts)):
        end = start + len(word)
        idx = [j for j, (a, b) in enumerate(offsets[i]) if b > a and a < end and b > start]
        if not idx:
            raise ValueError(f"target not found: {word!r} in {sentences[i]!r}")
        out.append(hidden[i, :, idx].mean(dim=1).float().cpu().numpy())
    return np.stack(out)


def extract(model_arg: str, records, cache_dir: str, batch_size: int = 32) -> None:
    from tqdm import tqdm

    tokenizer, model, device = _load_model(model_arg)
    mask = tokenizer.mask_token
    jobs = {
        "orig": ([r["orig_sentence"] for r in records], [r["original_form"] for r in records]),
        "art": ([r["artificial_sentence"] for r in records], [r["partner_form"] for r in records]),
        "masked": (
            [r["orig_sentence"][: r["target_start"]] + mask + r["orig_sentence"][r["target_start"] + len(r["original_form"]) :] for r in records],
            [mask] * len(records),
        ),
    }
    starts = [r["target_start"] for r in records]
    os.makedirs(cache_dir, exist_ok=True)
    for name, (sentences, words) in jobs.items():
        chunks = []
        for i in tqdm(range(0, len(records), batch_size), desc=f"{model_arg} {name}"):
            sl = slice(i, i + batch_size)
            chunks.append(_embed_batch(tokenizer, model, device, sentences[sl], words[sl], starts[sl]).astype(np.float16))
        np.save(os.path.join(cache_dir, f"{name}.npy"), np.concatenate(chunks))


# ------------------------------------------------------------------- probing


def leace_fit(X: np.ndarray, Z: np.ndarray):
    """Closed-form LEACE eraser (Belrose et al. 2023), fit on (X, Z).

    Returns f(x) = x - W⁺ P W (x - mu): the least-squares change to x that makes
    Cov(f(X), Z) = 0, so no linear classifier can recover Z better than a
    constant. W whitens X; P projects onto the span of W Σ_XZ.
    """
    mu = X.mean(axis=0)
    Xc, Zc = X - mu, Z - Z.mean(axis=0)
    n = len(X)
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / n)
    keep = evals > evals.max() * 1e-10
    V, lam = evecs[:, keep], evals[keep]
    W = V @ np.diag(lam**-0.5) @ V.T
    W_inv = V @ np.diag(lam**0.5) @ V.T
    U, s, _ = np.linalg.svd(W @ (Xc.T @ Zc / n), full_matrices=False)
    U = U[:, s > s.max() * 1e-10] if s.size and s.max() > 0 else U[:, :0]
    M = W_inv @ U @ U.T @ W
    return lambda x: x - (x - mu) @ M.T


def _probe(X: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator,
           groups: np.ndarray | None = None, erase: np.ndarray | None = None):
    """CV balanced accuracy for the true labels and for n_perm shuffles.

    Scaler and PCA are unsupervised, so they are fit once per training fold and
    shared by the real and permuted-label classifiers.

    groups: if given, folds never split a group (e.g. corpus source) across
        train and test (StratifiedGroupKFold).
    erase: optional (n, k) matrix of nuisance variables. A LEACE eraser is fit on
        the training fold (after scaling and PCA, i.e. in the space the probe
        sees) and applied to both train and test.
    """
    n_splits = min(5, np.unique(y, return_counts=True)[1].min())
    if groups is None:
        folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=0).split(X, y))
    else:
        folds = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=0).split(X, y, groups))
    perms = [rng.permutation(len(y)) for _ in range(n_perm)]
    label_sets = [y] + [y[p] for p in perms]
    preds = [np.empty(len(y), dtype=y.dtype) for _ in label_sets]
    for train, test in folds:
        scaler = StandardScaler().fit(X[train])
        n_comp = min(50, len(train) - 1)
        pca = PCA(n_comp, random_state=0).fit(scaler.transform(X[train]))
        Ztr, Zte = pca.transform(scaler.transform(X[train])), pca.transform(scaler.transform(X[test]))
        if erase is not None:
            eraser = leace_fit(Ztr, erase[train])
            Ztr, Zte = eraser(Ztr), eraser(Zte)
        for labels, pred in zip(label_sets, preds):
            if len(np.unique(labels[train])) < 2:
                pred[test] = labels[train][0]
                continue
            clf = LogisticRegression(C=0.1, max_iter=2000).fit(Ztr, labels[train])
            pred[test] = clf.predict(Zte)
    scores = [balanced_accuracy_score(labels, pred) for labels, pred in zip(label_sets, preds)]
    return scores[0], np.array(scores[1:])


def _keep_frequent(y: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(y, return_counts=True)
    return np.isin(y, vals[counts >= MIN_COUNT])


def build_units(meta: pd.DataFrame):
    """Yield (task, unit_id, row_indices, labels) for every probe to run."""
    units = []
    for (lexeme, mps), g in meta.groupby(["lexeme", "mps"]):
        sys_id = f"{lexeme}__{mps}"
        rows, sense, form = g.index.to_numpy(), g["sense"].to_numpy(), g["form"].to_numpy()

        keep = _keep_frequent(sense)
        if len(np.unique(sense[keep])) >= 2:
            units.append(("sense", sys_id, rows[keep], sense[keep]))
        if _keep_frequent(form).all() and len(np.unique(form)) == 2:
            units.append(("form", sys_id, rows, form))
        for s in np.unique(sense):
            m = sense == s
            if len(np.unique(form[m])) == 2 and _keep_frequent(form[m]).all():
                units.append(("form|sense", f"{sys_id}::{s}", rows[m], form[m]))
    return units


def _run_unit(task, unit_id, rows, y, layer_stack, n_perm, seed, add_last4=True):
    """layer_stack: dict rep -> array (n_rows, n_layers, hidden) for these rows."""
    rng = np.random.default_rng(seed)
    out = []
    for rep, arr in layer_stack.items():
        n_layers = arr.shape[1]
        layers = list(range(n_layers)) + (["last4"] if add_last4 else [])
        for layer in layers:
            X = arr[:, -4:].mean(axis=1) if layer == "last4" else arr[:, layer]
            real, null = _probe(X.astype(np.float32), y, n_perm, rng)
            out.append({
                "task": task, "unit": unit_id, "rep": rep, "layer": layer, "n_layers": n_layers - 1,
                "n": len(y), "n_classes": len(np.unique(y)),
                "bal_acc": real, "null_mean": null.mean(), "null_p95": np.quantile(null, 0.95),
                "selectivity": real - null.mean(), "p_perm": (1 + (null >= real).sum()) / (1 + len(null)),
            })
    return out


def _sense_only_baseline(meta: pd.DataFrame) -> pd.DataFrame:
    """No-embedding baseline: predict the attested form from the sense tag alone."""
    rows = []
    for (lexeme, mps), g in meta.groupby(["lexeme", "mps"]):
        form, sense = g["form"].to_numpy(), g["sense"].to_numpy()
        if not (_keep_frequent(form).all() and len(np.unique(form)) == 2):
            continue
        n_splits = min(5, np.unique(form, return_counts=True)[1].min())
        pred = np.empty(len(form), dtype=form.dtype)
        for train, test in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(form, form):
            # majority form per sense in the training fold; unseen sense -> overall majority
            tr = pd.Series(form[train]).groupby(sense[train]).agg(lambda s: s.value_counts().index[0])
            overall = pd.Series(form[train]).value_counts().index[0]
            pred[test] = [tr.get(s, overall) for s in sense[test]]
        rows.append({"unit": f"{lexeme}__{mps}", "bal_acc": balanced_accuracy_score(form, pred)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id, or random:<id> for an untrained baseline.")
    ap.add_argument("--n-perm", type=int, default=20, help="Permutations per probe for the null.")
    ap.add_argument("--layers", default="", help="Comma-separated layer indices to probe (default: all + last4).")
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    common.setup_environment()
    slug = common.model_slug(args.model.replace("random:", "random_"))
    cache_dir = os.path.join("probe_cache", slug)
    records = common.load_records(max_records=args.max_records)

    if not all(os.path.exists(os.path.join(cache_dir, f"{n}.npy")) for n in ["orig", "art", "masked"]):
        extract(args.model, records, cache_dir)
    E = {n: np.load(os.path.join(cache_dir, f"{n}.npy"), mmap_mode="r") for n in ["orig", "art", "masked"]}
    assert len(E["orig"]) == len(records), "probe cache does not match flexemes.tsv; delete it and re-run"

    meta = pd.DataFrame({
        "lexeme": [r["lexeme"] for r in records],
        "mps": [r["mps"] for r in records],
        "form": [r["original_form"] for r in records],
        "sense": [str(r["meaning_index"]) for r in records],
    })

    layer_sel = [int(x) for x in args.layers.split(",")] if args.layers else None

    def stack_for(rows):
        orig = np.asarray(E["orig"][rows], dtype=np.float32)
        art = np.asarray(E["art"][rows], dtype=np.float32)
        reps = {"orig": orig, "ctx": (orig + art) / 2, "masked": np.asarray(E["masked"][rows], dtype=np.float32)}
        if layer_sel is not None:
            reps = {k: v[:, layer_sel] for k, v in reps.items()}
        return reps

    units = build_units(meta)
    counts = defaultdict(int)
    for u in units:
        counts[u[0]] += 1
    print(f"{slug}: {dict(counts)} probe units; layers per rep = {E['orig'].shape[1]} (+last4)")

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_run_unit)(task, uid, rows, y, stack_for(rows), args.n_perm, seed, add_last4=layer_sel is None)
        for seed, (task, uid, rows, y) in enumerate(units)
    )
    df = pd.DataFrame([row for unit in results for row in unit])
    df.insert(0, "model", slug)
    os.makedirs("probe_results", exist_ok=True)
    out_path = os.path.join("probe_results", f"probe_results_{slug}.tsv")
    df.to_csv(out_path, sep="\t", index=False)

    base = _sense_only_baseline(meta)
    base.insert(0, "model", slug)
    base.to_csv(os.path.join("probe_results", f"sense_only_baseline_{slug}.tsv"), sep="\t", index=False)

    last = df[df["layer"] == ("last4" if layer_sel is None else df["layer"].max())]
    print(last.groupby(["task", "rep"])[["bal_acc", "null_mean", "selectivity"]].mean().round(3))
    print(f"sense-only -> form baseline: mean bal_acc = {base['bal_acc'].mean():.3f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
