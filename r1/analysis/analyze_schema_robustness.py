#!/usr/bin/env python3
"""Paired robustness analysis for prompt/schema wording perturbations."""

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
        return float(
            np.sum(
                a[mask]
                * np.log2(
                    a[mask] / b[mask]
                )
            )
        )

    return (
        0.5 * kl(p, m)
        + 0.5 * kl(q, m)
    )


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--original",
        nargs="+",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--perturbed",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--variant",
        required=True,
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    return p.parse_args()


def main():
    args = parse_args()

    specs = get_specs()

    original = {}

    for path in args.original:
        original.update(
            load_latest_records(path)
        )

    perturbed = load_latest_records(
        args.perturbed
    )

    rows = []
    excluded = []

    for key, rr in perturbed.items():

        model, dataset, rid = key

        if rr.get("status") != "ok":
            continue

        oo = original.get(key)

        if (
            oo is None
            or oo.get("status") != "ok"
        ):
            excluded.append({
                "model": model,
                "dataset": dataset,
                "id": rid,
                "reason":
                    "missing_original_success",
            })
            continue

        if (
            str(oo.get("gold_label"))
            != str(rr.get("gold_label"))
        ):
            raise RuntimeError(
                f"Gold-label mismatch: "
                f"{model}/{dataset}/{rid}"
            )

        sha_original = oo.get(
            "text_sha256"
        )
        sha_perturbed = rr.get(
            "text_sha256"
        )

        if (
            sha_original
            and sha_perturbed
            and sha_original
            != sha_perturbed
        ):
            raise RuntimeError(
                f"Text SHA mismatch: "
                f"{model}/{dataset}/{rid}"
            )

        rows.append({
            "model": model,
            "dataset": dataset,
            "id": rid,
            "gold": str(
                rr["gold_label"]
            ),
            "original": str(
                oo["predicted_label"]
            ),
            "perturbed": str(
                rr["predicted_label"]
            ),
            "p_original":
                oo.get("probabilities"),
            "p_perturbed":
                rr.get("probabilities"),
        })

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise RuntimeError(
            "No matched prediction pairs."
        )

    summary_rows = []
    flip_frames = []

    for (
        model,
        dataset,
    ), g in frame.groupby(
        ["model", "dataset"],
        sort=True,
    ):

        labels = list(
            specs[dataset].labels
        )

        y = g["gold"].to_numpy()
        original_pred = (
            g["original"].to_numpy()
        )
        perturbed_pred = (
            g["perturbed"].to_numpy()
        )

        original_acc = float(
            accuracy_score(
                y,
                original_pred,
            )
        )

        perturbed_acc = float(
            accuracy_score(
                y,
                perturbed_pred,
            )
        )

        original_f1 = float(
            f1_score(
                y,
                original_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

        perturbed_f1 = float(
            f1_score(
                y,
                perturbed_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

        flipped = (
            original_pred
            != perturbed_pred
        )

        js_values = []

        for _, r in g.iterrows():

            pa = r["p_original"]
            pb = r["p_perturbed"]

            if not (
                isinstance(pa, dict)
                and isinstance(pb, dict)
            ):
                continue

            try:
                va = np.asarray(
                    [
                        float(pa[label])
                        for label in labels
                    ],
                    dtype=float,
                )

                vb = np.asarray(
                    [
                        float(pb[label])
                        for label in labels
                    ],
                    dtype=float,
                )

                if (
                    np.isfinite(va).all()
                    and np.isfinite(vb).all()
                    and va.sum() > 0
                    and vb.sum() > 0
                ):
                    js_values.append(
                        js_divergence(
                            va,
                            vb,
                        )
                    )

            except Exception:
                continue

        delta_f1 = (
            perturbed_f1
            - original_f1
        )

        flip_rate = float(
            flipped.mean()
        )

        sensitive = bool(
            flip_rate > 0.05
            or abs(delta_f1) > 0.02
        )

        summary_rows.append({
            "model": model,
            "dataset": dataset,
            "variant": args.variant,
            "n_paired": len(g),
            "original_accuracy":
                original_acc,
            "perturbed_accuracy":
                perturbed_acc,
            "delta_accuracy":
                perturbed_acc
                - original_acc,
            "original_macro_f1":
                original_f1,
            "perturbed_macro_f1":
                perturbed_f1,
            "delta_macro_f1":
                delta_f1,
            "prediction_flip_count":
                int(flipped.sum()),
            "prediction_flip_rate":
                flip_rate,
            "mean_js_divergence":
                float(np.mean(js_values))
                if js_values
                else np.nan,
            "median_js_divergence":
                float(np.median(js_values))
                if js_values
                else np.nan,
            "n_probability_pairs":
                len(js_values),
            "sensitivity_threshold":
                sensitive,
        })

        changed = g.loc[
            flipped,
            [
                "model",
                "dataset",
                "id",
                "gold",
                "original",
                "perturbed",
            ],
        ].copy()

        changed["variant"] = (
            args.variant
        )

        flip_frames.append(
            changed
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        args.output_dir
        / "schema_robustness_summary.csv",
        index=False,
    )

    if flip_frames:
        pd.concat(
            flip_frames,
            ignore_index=True,
        ).to_csv(
            args.output_dir
            / "schema_robustness_flips.csv",
            index=False,
        )

    pd.DataFrame(
        excluded
    ).to_csv(
        args.output_dir
        / "excluded_pairs.csv",
        index=False,
    )

    print(
        "\n===== PAIRED ROBUSTNESS ====="
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        f"\nSaved to "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()
