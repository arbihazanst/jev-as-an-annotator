#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs
from evaluate_decision_models import load_latest_records


def macro_f1(y, pred, k):
    cm = np.bincount(
        y * k + pred,
        minlength=k * k
    ).reshape(k, k).astype(float)

    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    denom = actual + predicted

    f1 = np.divide(
        2 * tp,
        denom,
        out=np.zeros_like(tp),
        where=denom != 0,
    )
    return float(f1.mean())


def batch_macro_f1(y_batch, p_batch, k):
    b, n = p_batch.shape

    if y_batch.ndim == 1:
        y_batch = np.broadcast_to(y_batch, (b, n))

    offsets = (
        np.arange(b, dtype=np.int64)[:, None] * (k * k)
    )

    codes = (
        y_batch.astype(np.int64) * k
        + p_batch.astype(np.int64)
        + offsets
    )

    cm = np.bincount(
        codes.ravel(),
        minlength=b * k * k
    ).reshape(b, k, k).astype(float)

    tp = np.diagonal(cm, axis1=1, axis2=2)
    actual = cm.sum(axis=2)
    predicted = cm.sum(axis=1)

    denom = actual + predicted

    f1 = np.divide(
        2 * tp,
        denom,
        out=np.zeros_like(tp),
        where=denom != 0,
    )

    return f1.mean(axis=1)


def bootstrap(
    y, a, b, k, samples, chunk_size, rng, label
):
    groups = [
        np.flatnonzero(y == c)
        for c in range(k)
    ]

    vals = np.empty(samples, dtype=float)
    done = 0
    started = time.time()

    while done < samples:
        size = min(chunk_size, samples - done)

        sampled_parts = []

        for g in groups:
            pos = rng.integers(
                0, len(g),
                size=(size, len(g))
            )
            sampled_parts.append(g[pos])

        idx = np.concatenate(sampled_parts, axis=1)

        yy = y[idx]
        aa = a[idx]
        bb = b[idx]

        vals[done:done + size] = (
            batch_macro_f1(yy, aa, k)
            - batch_macro_f1(yy, bb, k)
        )

        done += size

        if done % 1000 == 0 or done == samples:
            elapsed = time.time() - started
            print(
                f"  {label} bootstrap "
                f"{done}/{samples} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    return (
        float(np.percentile(vals, 2.5)),
        float(np.percentile(vals, 97.5)),
        float(vals.mean()),
    )


def permutation(
    y, a, b, k, samples, chunk_size, rng,
    observed, label
):
    n = len(y)
    extreme = 0
    done = 0
    started = time.time()

    abs_obs = abs(observed)

    while done < samples:
        size = min(chunk_size, samples - done)

        swap = rng.random((size, n)) < 0.5

        aa = np.where(swap, b, a)
        bb = np.where(swap, a, b)

        fa = batch_macro_f1(y, aa, k)
        fb = batch_macro_f1(y, bb, k)

        delta = np.abs(fa - fb)

        extreme += int(
            np.sum(delta >= abs_obs - 1e-15)
        )

        done += size

        if done % 1000 == 0 or done == samples:
            elapsed = time.time() - started
            print(
                f"  {label} permutation "
                f"{done}/{samples} "
                f"extreme={extreme} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    p = (extreme + 1) / (samples + 1)

    return float(p), int(extreme)


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)

    order = np.argsort(p)
    out = np.empty(m)

    running = 0.0

    for rank, idx in enumerate(order):
        val = min(
            1.0,
            (m - rank) * p[idx]
        )
        running = max(running, val)
        out[idx] = running

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--predictions",
        type=Path,
        required=True
    )

    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True
    )

    ap.add_argument(
        "--datasets",
        nargs="+",
        required=True
    )

    ap.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10000
    )

    ap.add_argument(
        "--permutation-samples",
        type=int,
        default=10000
    )

    ap.add_argument(
        "--chunk-size",
        type=int,
        default=200
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = ap.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    latest = load_latest_records(
        args.predictions
    )

    rows = [
        r for r in latest.values()
        if r.get("status") == "ok"
        and r.get("predicted_label") is not None
    ]

    frame = pd.DataFrame(rows)

    specs = get_specs()

    all_results = []

    print(
        f"Loaded {len(frame)} successful predictions",
        flush=True
    )

    for ds_i, dataset in enumerate(args.datasets):

        print(
            f"\n===== {dataset} =====",
            flush=True
        )

        ds = frame[
            frame["dataset"] == dataset
        ].copy()

        models = sorted(
            ds["model"].unique()
        )

        labels = list(
            specs[dataset].labels
        )

        label_to_int = {
            x: i for i, x in enumerate(labels)
        }

        k = len(labels)

        by_model = {}

        for model in models:

            g = (
                ds[ds["model"] == model]
                .sort_values("id")
            )

            by_model[model] = {
                str(r.id): r
                for r in g.itertuples()
            }

        common = set.intersection(
            *[
                set(x.keys())
                for x in by_model.values()
            ]
        )

        print(
            f"Models={len(models)} "
            f"common_items={len(common)}",
            flush=True
        )

        ids = sorted(common)

        gold = []

        predictions = {}

        for model in models:
            predictions[model] = []

        for rid in ids:

            records = [
                by_model[m][rid]
                for m in models
            ]

            golds = {
                str(x.gold_label)
                for x in records
            }

            shas = {
                str(x.text_sha256)
                for x in records
            }

            if len(golds) != 1:
                raise RuntimeError(
                    f"Gold mismatch {dataset}/{rid}"
                )

            if len(shas) != 1:
                raise RuntimeError(
                    f"Text SHA mismatch {dataset}/{rid}"
                )

            g = next(iter(golds))

            gold.append(label_to_int[g])

            for model, record in zip(
                models, records
            ):
                predictions[model].append(
                    label_to_int[
                        str(record.predicted_label)
                    ]
                )

        y = np.asarray(
            gold,
            dtype=np.int64
        )

        encoded = {
            m: np.asarray(
                predictions[m],
                dtype=np.int64
            )
            for m in models
        }

        observed = {
            m: macro_f1(
                y,
                encoded[m],
                k
            )
            for m in models
        }

        print("Observed Macro-F1:")

        for m in sorted(
            observed,
            key=observed.get,
            reverse=True
        ):
            print(
                f"  {m}: {observed[m]:.6f}"
            )

        leader = max(
            observed,
            key=observed.get
        )

        print(
            f"Leader: {leader}",
            flush=True
        )

        family = []

        competitors = [
            m for m in models
            if m != leader
        ]

        for pair_i, competitor in enumerate(
            competitors
        ):

            a = encoded[leader]
            b = encoded[competitor]

            fa = macro_f1(y, a, k)
            fb = macro_f1(y, b, k)

            delta = fa - fb

            label = (
                f"{leader} vs {competitor}"
            )

            print(
                f"\n{label} "
                f"Δ={delta:+.6f}",
                flush=True
            )

            rng_boot = np.random.default_rng(
                args.seed
                + ds_i * 1000
                + pair_i
            )

            lo, hi, boot_mean = bootstrap(
                y, a, b, k,
                args.bootstrap_samples,
                args.chunk_size,
                rng_boot,
                label,
            )

            rng_perm = np.random.default_rng(
                args.seed
                + 100000
                + ds_i * 1000
                + pair_i
            )

            pval, extreme = permutation(
                y, a, b, k,
                args.permutation_samples,
                args.chunk_size,
                rng_perm,
                delta,
                label,
            )

            family.append({
                "dataset": dataset,
                "leader_model": leader,
                "competitor_model": competitor,
                "n_paired": len(y),
                "leader_macro_f1": fa,
                "competitor_macro_f1": fb,
                "delta_macro_f1": delta,
                "ci_low": lo,
                "ci_high": hi,
                "bootstrap_mean_delta": boot_mean,
                "permutation_p": pval,
                "permutation_extreme_count":
                    extreme,
            })

        adjusted = holm_adjust(
            [
                r["permutation_p"]
                for r in family
            ]
        )

        for r, hp in zip(
            family,
            adjusted
        ):
            r["holm_p"] = float(hp)

            r["significant_0_05"] = bool(
                hp < 0.05
                and (
                    r["ci_low"] > 0
                    or r["ci_high"] < 0
                )
            )

        all_results.extend(family)

        pd.DataFrame(
            all_results
        ).to_csv(
            args.output_dir
            / "partial_results.csv",
            index=False
        )

    out = pd.DataFrame(all_results)

    out.to_csv(
        args.output_dir
        / "paired_macro_f1.csv",
        index=False
    )

    metadata = {
        "bootstrap_samples":
            args.bootstrap_samples,
        "permutation_samples":
            args.permutation_samples,
        "chunk_size":
            args.chunk_size,
        "seed":
            args.seed,
        "comparison":
            "leader-vs-all within dataset",
        "holm_scope":
            "within dataset",
        "ci":
            "paired stratified percentile bootstrap 95%",
        "permutation":
            "paired item-wise prediction swap, two-sided",
    }

    (
        args.output_dir
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2
        )
    )

    print(
        "\n===== FINAL RESULTS ====="
    )

    print(
        out.to_string(index=False)
    )

    print(
        f"\nSaved to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
