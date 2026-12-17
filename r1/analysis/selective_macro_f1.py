#!/usr/bin/env python3
"""Selective prediction analysis with Macro-F1 at fixed retained coverages."""
from __future__ import annotations

import argparse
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--coverages", nargs="+", type=float,
        default=[1.0, 0.95, 0.90, 0.80, 0.70, 0.50]
    )
    return p.parse_args()


def main():
    args = parse_args()
    specs = get_specs()
    latest = load_latest_records(args.predictions)
    frame = pd.DataFrame([
        r for r in latest.values()
        if r.get("status") == "ok" and isinstance(r.get("probabilities"), dict)
    ])
    rows = []

    for (model, dataset), g in frame.groupby(["model", "dataset"]):
        if dataset not in specs:
            continue
        labels = list(specs[dataset].labels)
        valid = []
        for _, r in g.iterrows():
            p = r["probabilities"]
            try:
                v = np.asarray([float(p[l]) for l in labels], dtype=float)
            except Exception:
                continue
            if not np.isfinite(v).all() or np.any(v < 0) or v.sum() <= 0:
                continue
            v = v / v.sum()
            valid.append((str(r["gold_label"]), str(r["predicted_label"]), v))

        if not valid:
            continue

        y = np.asarray([x[0] for x in valid], dtype=object)
        pred = np.asarray([x[1] for x in valid], dtype=object)
        probs = np.vstack([x[2] for x in valid])
        confidence = probs.max(axis=1)
        order = np.argsort(-confidence)

        for coverage in args.coverages:
            n = max(1, int(np.ceil(len(order) * coverage)))
            idx = order[:n]
            rows.append({
                "model": model,
                "dataset": dataset,
                "target_coverage": coverage,
                "n": n,
                "accuracy": float(accuracy_score(y[idx], pred[idx])),
                "macro_f1": float(f1_score(
                    y[idx], pred[idx], labels=labels,
                    average="macro", zero_division=0
                )),
                "minimum_confidence": float(confidence[idx].min()),
            })

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
