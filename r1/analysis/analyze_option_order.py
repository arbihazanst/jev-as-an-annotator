#!/usr/bin/env python3
"""Compare reversed option-order predictions with frozen original predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs
from evaluate_decision_models import load_latest_records


def js_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--original", nargs="+", type=Path, required=True)
    p.add_argument("--reversed", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    specs = get_specs()
    orig = {}
    for path in args.original:
        orig.update(load_latest_records(path))
    rev = load_latest_records(args.reversed)

    rows = []
    flips = []
    for (model, dataset, rid), rr in rev.items():
        if rr.get("status") != "ok":
            continue
        oo = orig.get((model, dataset, rid))
        if not oo or oo.get("status") != "ok":
            continue
        rows.append({
            "model": model,
            "dataset": dataset,
            "id": rid,
            "gold": rr["gold_label"],
            "original": oo["predicted_label"],
            "reversed": rr["predicted_label"],
            "p_original": oo.get("probabilities"),
            "p_reversed": rr.get("probabilities"),
        })

    frame = pd.DataFrame(rows)

    if frame.empty:
        rev_models = sorted({
            key[0] for key, r in rev.items()
            if r.get("status") == "ok"
        })
        rev_datasets = sorted({
            key[1] for key, r in rev.items()
            if r.get("status") == "ok"
        })
        orig_models = sorted({
            key[0] for key, r in orig.items()
            if r.get("status") == "ok"
        })
        orig_datasets = sorted({
            key[1] for key, r in orig.items()
            if r.get("status") == "ok"
        })

        raise RuntimeError(
            "No matched original/reversed prediction pairs were found.\n"
            f"Original models: {orig_models}\n"
            f"Original datasets: {orig_datasets}\n"
            f"Reversed models: {rev_models}\n"
            f"Reversed datasets: {rev_datasets}"
        )

    out_rows = []
    for (model, dataset), g in frame.groupby(["model", "dataset"]):
        labels = list(specs[dataset].labels)
        y = g["gold"].astype(str).to_numpy()
        a = g["original"].astype(str).to_numpy()
        b = g["reversed"].astype(str).to_numpy()
        js = []
        for _, r in g.iterrows():
            pa, pb = r["p_original"], r["p_reversed"]
            if isinstance(pa, dict) and isinstance(pb, dict):
                try:
                    va = [float(pa[l]) for l in labels]
                    vb = [float(pb[l]) for l in labels]
                    if sum(va) > 0 and sum(vb) > 0:
                        js.append(js_divergence(va, vb))
                except Exception:
                    pass

        out_rows.append({
            "model": model,
            "dataset": dataset,
            "n_paired": len(g),
            "original_accuracy": float(accuracy_score(y, a)),
            "reversed_accuracy": float(accuracy_score(y, b)),
            "delta_accuracy": float(accuracy_score(y, b) - accuracy_score(y, a)),
            "original_macro_f1": float(f1_score(y, a, labels=labels, average="macro", zero_division=0)),
            "reversed_macro_f1": float(f1_score(y, b, labels=labels, average="macro", zero_division=0)),
            "delta_macro_f1": float(
                f1_score(y, b, labels=labels, average="macro", zero_division=0)
                - f1_score(y, a, labels=labels, average="macro", zero_division=0)
            ),
            "prediction_flip_count": int((a != b).sum()),
            "prediction_flip_rate": float((a != b).mean()),
            "mean_js_divergence": float(np.mean(js)) if js else np.nan,
            "median_js_divergence": float(np.median(js)) if js else np.nan,
            "n_probability_pairs": len(js),
        })

        changed = g[g["original"] != g["reversed"]][
            ["model", "dataset", "id", "gold", "original", "reversed"]
        ]
        flips.append(changed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(out_rows)
    summary.to_csv(args.output_dir / "option_order_summary.csv", index=False)
    if flips:
        pd.concat(flips, ignore_index=True).to_csv(
            args.output_dir / "option_order_flips.csv", index=False
        )
    print(summary.to_string(index=False))
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
