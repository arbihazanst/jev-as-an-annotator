#!/usr/bin/env python3
"""Compare a sampled generative run to a frozen decision-model run on exactly the same IDs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs
from evaluate_decision_models import load_latest_records


def summarize(rows, dataset, model, labels):
    total = len(rows)
    ok = [r for r in rows if r and r.get("status") == "ok" and r.get("predicted_label") is not None]
    result = {
        "model": model,
        "dataset": dataset,
        "n_requested": total,
        "n_valid": len(ok),
        "coverage": len(ok) / total if total else np.nan,
        "invalid_or_error_count": total - len(ok),
        "invalid_or_error_rate": (total - len(ok)) / total if total else np.nan,
    }
    if ok:
        y = np.asarray([str(r["gold_label"]) for r in ok])
        p = np.asarray([str(r["predicted_label"]) for r in ok])
        result.update({
            "accuracy": float(accuracy_score(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=list(labels), average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, p, labels=list(labels), average="weighted", zero_division=0)),
            "latency_mean_ms": float(np.mean([float(r["latency_ms"]) for r in ok if r.get("latency_ms") is not None])),
            "latency_p50_ms": float(np.median([float(r["latency_ms"]) for r in ok if r.get("latency_ms") is not None])),
            "latency_p95_ms": float(np.percentile([float(r["latency_ms"]) for r in ok if r.get("latency_ms") is not None], 95)),
        })
    return result


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--generative", type=Path, required=True)
    p.add_argument("--decision", nargs="+", type=Path, required=True)
    p.add_argument("--decision-model", required=True)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    specs = get_specs()
    gen = load_latest_records(args.generative)
    dec = {}
    for path in args.decision:
        dec.update(load_latest_records(path))

    # Determine the generative model and its sampled IDs from all attempted rows.
    gen_rows = list(gen.values())
    if not gen_rows:
        raise RuntimeError("No generative predictions found.")
    gen_model = sorted({r["model"] for r in gen_rows})[0]

    out = []
    for dataset in sorted({r["dataset"] for r in gen_rows}):
        sampled = [r for r in gen_rows if r["dataset"] == dataset]
        ids = [str(r["id"]) for r in sampled]
        gen_map = {str(r["id"]): r for r in sampled}

        # Include a placeholder error row if the decision record is missing.
        decision_rows = []
        for rid in ids:
            r = dec.get((args.decision_model, dataset, rid))
            if r is None:
                decision_rows.append({
                    "model": args.decision_model,
                    "dataset": dataset,
                    "id": rid,
                    "status": "error",
                    "predicted_label": None,
                    "gold_label": gen_map[rid]["gold_label"],
                })
            else:
                decision_rows.append(r)

        out.append(summarize(
            [gen_map[rid] for rid in ids], dataset, gen_model, specs[dataset].labels
        ))
        out.append(summarize(
            decision_rows, dataset, args.decision_model, specs[dataset].labels
        ))

    df = pd.DataFrame(out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
