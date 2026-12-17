#!/usr/bin/env python3
"""Calibration and selective-prediction analysis for R1.

Outputs:
  probability_audit.csv
  calibration_summary.csv
  calibration_bins.csv
  selective_prediction.csv

No inference is performed. All metrics use stored native class probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs


DEFAULT_COVERAGES = [1.00, 0.95, 0.90, 0.80, 0.70, 0.50]


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_no}"
                ) from exc


def probability_vector(probabilities, labels):
    if not isinstance(probabilities, dict):
        return None

    try:
        p = np.asarray(
            [float(probabilities[label]) for label in labels],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError):
        return None

    if (
        len(p) != len(labels)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or p.sum() <= 0
    ):
        return None

    return p / p.sum()


def calibration_bins(
    confidence,
    correct,
    bins=10,
):
    assignments = np.minimum(
        (confidence * bins).astype(int),
        bins - 1,
    )

    rows = []
    ece = 0.0
    mce = 0.0

    n = len(confidence)

    for b in range(bins):

        mask = assignments == b
        count = int(mask.sum())

        lower = b / bins
        upper = (b + 1) / bins

        if count:
            mean_conf = float(
                confidence[mask].mean()
            )
            accuracy = float(
                correct[mask].mean()
            )

            signed_gap = mean_conf - accuracy
            abs_gap = abs(signed_gap)

            ece += (count / n) * abs_gap
            mce = max(mce, abs_gap)

        else:
            mean_conf = np.nan
            accuracy = np.nan
            signed_gap = np.nan
            abs_gap = np.nan

        rows.append({
            "bin": b + 1,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_confidence": mean_conf,
            "accuracy": accuracy,
            "signed_gap_conf_minus_accuracy":
                signed_gap,
            "absolute_gap": abs_gap,
        })

    return float(ece), float(mce), rows


def aurc(correct, confidence):
    """Area under empirical selective risk-coverage curve.

    Lower is better. At each retained prefix, risk = 1 - accuracy.
    """
    order = np.argsort(
        -confidence,
        kind="mergesort",
    )

    c = correct[order].astype(float)

    cumulative_correct = np.cumsum(c)
    k = np.arange(1, len(c) + 1)

    risks = 1.0 - cumulative_correct / k

    return float(risks.mean())


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    ap.add_argument(
        "--bins",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--coverages",
        nargs="+",
        type=float,
        default=DEFAULT_COVERAGES,
    )

    args = ap.parse_args()
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    specs = get_specs()

    records = [
        r for r in read_jsonl(args.predictions)
        if r.get("status") == "ok"
        and r.get("predicted_label") is not None
    ]

    frame = pd.DataFrame(records)

    print(
        f"Loaded {len(frame)} successful predictions",
        flush=True,
    )

    audit_rows = []
    summary_rows = []
    bin_rows = []
    selective_rows = []

    grouped = frame.groupby(
        ["model", "dataset"],
        sort=True,
    )

    for (model, dataset), group in grouped:

        if dataset not in specs:
            continue

        labels = list(specs[dataset].labels)

        total = len(group)

        valid = []

        for _, row in group.iterrows():

            p = probability_vector(
                row.get("probabilities"),
                labels,
            )

            if p is None:
                continue

            gold = str(row["gold_label"])
            pred = str(row["predicted_label"])

            if gold not in labels:
                continue
            if pred not in labels:
                continue

            valid.append({
                "id": str(row["id"]),
                "gold": gold,
                "pred": pred,
                "p": p,
            })

        n_prob = len(valid)

        audit_rows.append({
            "model": model,
            "dataset": dataset,
            "n_predictions": total,
            "n_complete_probability": n_prob,
            "probability_coverage":
                n_prob / total if total else np.nan,
        })

        print(
            f"{model:42s} {dataset:15s} "
            f"prob={n_prob}/{total}",
            flush=True,
        )

        if not valid:
            continue

        gold = np.asarray(
            [x["gold"] for x in valid],
            dtype=object,
        )

        pred = np.asarray(
            [x["pred"] for x in valid],
            dtype=object,
        )

        probs = np.vstack(
            [x["p"] for x in valid]
        )

        label_index = {
            label: i
            for i, label in enumerate(labels)
        }

        gold_idx = np.asarray(
            [label_index[x] for x in gold],
            dtype=int,
        )

        pred_idx = np.asarray(
            [label_index[x] for x in pred],
            dtype=int,
        )

        # Confidence in the ACTUAL returned decision.
        confidence = probs[
            np.arange(len(probs)),
            pred_idx,
        ]

        argmax_idx = probs.argmax(axis=1)

        argmax_mismatch = int(
            np.sum(argmax_idx != pred_idx)
        )

        correct = (
            gold == pred
        ).astype(int)

        full_accuracy = float(
            accuracy_score(gold, pred)
        )

        full_macro_f1 = float(
            f1_score(
                gold,
                pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

        # Proper scoring rules.
        p_true = probs[
            np.arange(len(probs)),
            gold_idx,
        ]

        eps = np.finfo(float).eps

        logloss = float(
            -np.mean(
                np.log(
                    np.clip(
                        p_true,
                        eps,
                        1.0,
                    )
                )
            )
        )

        one_hot = np.zeros_like(probs)
        one_hot[
            np.arange(len(probs)),
            gold_idx,
        ] = 1.0

        brier = float(
            np.mean(
                np.sum(
                    (probs - one_hot) ** 2,
                    axis=1,
                )
            )
        )

        ece, mce, bins = calibration_bins(
            confidence,
            correct,
            bins=args.bins,
        )

        mean_conf = float(
            confidence.mean()
        )

        signed_calibration_gap = (
            mean_conf - full_accuracy
        )

        # Can confidence discriminate correct from incorrect?
        if (
            len(np.unique(correct)) == 2
        ):
            confidence_auroc = float(
                roc_auc_score(
                    correct,
                    confidence,
                )
            )
        else:
            confidence_auroc = np.nan

        risk_coverage_auc = aurc(
            correct,
            confidence,
        )

        total_errors = int(
            (correct == 0).sum()
        )

        summary_rows.append({
            "model": model,
            "dataset": dataset,
            "n": len(valid),
            "accuracy": full_accuracy,
            "macro_f1": full_macro_f1,
            "mean_confidence": mean_conf,
            "signed_calibration_gap":
                signed_calibration_gap,
            "ece": ece,
            "mce": mce,
            "log_loss": logloss,
            "multiclass_brier": brier,
            "confidence_correctness_auroc":
                confidence_auroc,
            "aurc": risk_coverage_auc,
            "argmax_choice_mismatches":
                argmax_mismatch,
        })

        for row in bins:
            bin_rows.append({
                "model": model,
                "dataset": dataset,
                **row,
            })

        # Stable deterministic confidence ranking.
        order = np.argsort(
            -confidence,
            kind="mergesort",
        )

        for target_coverage in args.coverages:

            count = max(
                1,
                int(
                    np.ceil(
                        len(order)
                        * target_coverage
                    )
                ),
            )

            retained = order[:count]
            rejected = order[count:]

            retained_gold = gold[retained]
            retained_pred = pred[retained]
            retained_correct = correct[retained]

            retained_accuracy = float(
                retained_correct.mean()
            )

            retained_macro_f1 = float(
                f1_score(
                    retained_gold,
                    retained_pred,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            )

            retained_errors = int(
                (retained_correct == 0).sum()
            )

            rejected_n = len(rejected)

            if rejected_n:
                rejected_correct = correct[rejected]

                rejected_accuracy = float(
                    rejected_correct.mean()
                )

                rejected_error_rate = float(
                    1.0
                    - rejected_accuracy
                )

                rejected_errors = int(
                    (rejected_correct == 0).sum()
                )

            else:
                rejected_accuracy = np.nan
                rejected_error_rate = np.nan
                rejected_errors = 0

            if total_errors:
                error_capture_rate = (
                    rejected_errors
                    / total_errors
                )
            else:
                error_capture_rate = np.nan

            selective_rows.append({
                "model": model,
                "dataset": dataset,
                "target_coverage":
                    target_coverage,
                "actual_coverage":
                    count / len(order),
                "n_total":
                    len(order),
                "n_retained":
                    count,
                "n_rejected":
                    rejected_n,
                "confidence_threshold":
                    float(
                        confidence[retained].min()
                    ),
                "mean_retained_confidence":
                    float(
                        confidence[retained].mean()
                    ),
                "full_accuracy":
                    full_accuracy,
                "retained_accuracy":
                    retained_accuracy,
                "accuracy_gain":
                    retained_accuracy
                    - full_accuracy,
                "full_macro_f1":
                    full_macro_f1,
                "retained_macro_f1":
                    retained_macro_f1,
                "macro_f1_gain":
                    retained_macro_f1
                    - full_macro_f1,
                "selective_risk":
                    1.0
                    - retained_accuracy,
                "total_errors":
                    total_errors,
                "retained_errors":
                    retained_errors,
                "rejected_errors":
                    rejected_errors,
                "error_capture_rate":
                    error_capture_rate,
                "rejected_accuracy":
                    rejected_accuracy,
                "rejected_error_rate":
                    rejected_error_rate,
            })

    audit = pd.DataFrame(audit_rows)
    summary = pd.DataFrame(summary_rows)
    bins = pd.DataFrame(bin_rows)
    selective = pd.DataFrame(selective_rows)

    audit.to_csv(
        args.output_dir
        / "probability_audit.csv",
        index=False,
    )

    summary.to_csv(
        args.output_dir
        / "calibration_summary.csv",
        index=False,
    )

    bins.to_csv(
        args.output_dir
        / "calibration_bins.csv",
        index=False,
    )

    selective.to_csv(
        args.output_dir
        / "selective_prediction.csv",
        index=False,
    )

    print("\n===== PROBABILITY AUDIT =====")
    print(audit.to_string(index=False))

    print("\n===== CALIBRATION SUMMARY =====")
    print(summary.to_string(index=False))

    print(
        f"\nSaved to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
