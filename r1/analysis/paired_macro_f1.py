#!/usr/bin/env python3
"""Paired Macro-F1 inference for the JEV-as-an-Annotator R1 revision.

Leader-vs-all comparisons are performed within each dataset on common successful
items. The same resampled item indices are used for both models.

Outputs:
  paired_macro_f1.csv
  metadata.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs
from evaluate_decision_models import load_latest_records


def macro_f1(y_true, y_pred, labels):
    return float(f1_score(
        y_true, y_pred, labels=list(labels), average="macro", zero_division=0
    ))


def holm_adjust(pvals):
    """Holm step-down adjusted p-values, preserving original order."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * pvals[idx])
        running = max(running, value)
        adjusted_sorted[rank] = running
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted


def stratified_index_groups(y_true, labels):
    return [np.flatnonzero(y_true == label) for label in labels if np.any(y_true == label)]


def paired_bootstrap_delta(y_true, pred_a, pred_b, labels, samples, rng):
    groups = stratified_index_groups(y_true, labels)
    values = np.empty(samples, dtype=float)
    for i in range(samples):
        idx = np.concatenate([
            rng.choice(g, size=len(g), replace=True) for g in groups
        ])
        values[i] = (
            macro_f1(y_true[idx], pred_a[idx], labels)
            - macro_f1(y_true[idx], pred_b[idx], labels)
        )
    return (
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )


def paired_permutation_p(y_true, pred_a, pred_b, labels, samples, rng):
    observed = abs(
        macro_f1(y_true, pred_a, labels)
        - macro_f1(y_true, pred_b, labels)
    )
    extreme = 0
    n = len(y_true)
    for _ in range(samples):
        swap = rng.random(n) < 0.5
        perm_a = pred_a.copy()
        perm_b = pred_b.copy()
        perm_a[swap], perm_b[swap] = pred_b[swap], pred_a[swap]
        delta = abs(
            macro_f1(y_true, perm_a, labels)
            - macro_f1(y_true, perm_b, labels)
        )
        if delta >= observed - 1e-15:
            extreme += 1
    return float((extreme + 1) / (samples + 1))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bootstrap-samples", type=int, default=10000)
    p.add_argument("--permutation-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--datasets", nargs="*", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    latest = load_latest_records(args.predictions)
    rows = [
        r for r in latest.values()
        if r.get("status") == "ok" and r.get("predicted_label") is not None
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No successful predictions found.")

    specs = get_specs()
    datasets = args.datasets or sorted(frame["dataset"].unique())
    all_results = []

    for ds_i, dataset in enumerate(datasets):
        if dataset not in specs:
            print(f"Skipping unknown dataset {dataset}")
            continue
        ds = frame[frame["dataset"] == dataset].copy()
        models = sorted(ds["model"].unique())
        labels = specs[dataset].labels

        observed = {}
        for model in models:
            g = ds[ds["model"] == model]
            observed[model] = macro_f1(
                g["gold_label"].astype(str).to_numpy(),
                g["predicted_label"].astype(str).to_numpy(),
                labels,
            )
        leader = max(observed, key=observed.get)

        family_rows = []
        for pair_i, competitor in enumerate(models):
            if competitor == leader:
                continue
            left = ds[ds["model"] == leader][
                ["id", "gold_label", "predicted_label"]
            ].rename(columns={"predicted_label": "pred_a"})
            right = ds[ds["model"] == competitor][
                ["id", "gold_label", "predicted_label"]
            ].rename(columns={"predicted_label": "pred_b"})
            paired = left.merge(
                right, on=["id", "gold_label"], how="inner", validate="one_to_one"
            ).sort_values("id")

            y = paired["gold_label"].astype(str).to_numpy()
            a = paired["pred_a"].astype(str).to_numpy()
            b = paired["pred_b"].astype(str).to_numpy()

            fa = macro_f1(y, a, labels)
            fb = macro_f1(y, b, labels)
            delta = fa - fb

            rng_boot = np.random.default_rng(args.seed + ds_i * 1000 + pair_i)
            lo, hi = paired_bootstrap_delta(
                y, a, b, labels, args.bootstrap_samples, rng_boot
            )
            rng_perm = np.random.default_rng(args.seed + 100000 + ds_i * 1000 + pair_i)
            pval = paired_permutation_p(
                y, a, b, labels, args.permutation_samples, rng_perm
            )

            family_rows.append({
                "dataset": dataset,
                "leader_model": leader,
                "competitor_model": competitor,
                "n_paired": len(paired),
                "leader_macro_f1": fa,
                "competitor_macro_f1": fb,
                "delta_macro_f1": delta,
                "ci_low": lo,
                "ci_high": hi,
                "permutation_p": pval,
            })

        adjusted = holm_adjust([r["permutation_p"] for r in family_rows])
        for row, hp in zip(family_rows, adjusted):
            row["holm_p"] = float(hp)
            row["significant_0_05"] = bool(
                hp < 0.05 and (row["ci_low"] > 0 or row["ci_high"] < 0)
            )
        all_results.extend(family_rows)

    out = pd.DataFrame(all_results)
    out.to_csv(args.output_dir / "paired_macro_f1.csv", index=False)
    metadata = {
        "predictions": str(args.predictions),
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples,
        "seed": args.seed,
        "comparison_family": "leader-vs-all within each dataset",
        "holm_scope": "within dataset",
        "ci": "paired stratified percentile bootstrap, 95%",
        "permutation": "paired item-wise swap, two-sided",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(out.to_string(index=False))
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
