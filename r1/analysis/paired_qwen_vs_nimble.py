#!/usr/bin/env python3
"""Resumable paired Macro-F1 test: Nimble-9B vs Qwen3.5-9B.

Contrast is always:
    Macro-F1(Nimble-9B) - Macro-F1(Qwen3.5-9B)

The script:
- pairs predictions by dataset + record ID
- verifies gold labels and text SHA-256
- uses a paired stratified bootstrap for 95% CIs
- uses a paired item-wise permutation test
- applies Holm correction across the five planned tasks
- checkpoints bootstrap/permutation state after every chunk
- resumes exactly with --resume
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs
from evaluate_decision_models import load_latest_records

QWEN_MODEL = "qwen3.5:9b"
NIMBLE_MODEL = "nimble:9b"


def fmt_seconds(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "?"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def macro_f1_encoded(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """Fast sklearn-equivalent macro-F1 for labels encoded 0..k-1."""
    cm = np.bincount(
        y_true * k + y_pred,
        minlength=k * k,
    ).reshape(k, k).astype(np.float64, copy=False)

    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    denom = actual + predicted
    per_class_f1 = np.divide(
        2.0 * tp,
        denom,
        out=np.zeros_like(tp, dtype=np.float64),
        where=denom != 0,
    )
    return float(per_class_f1.mean())


def holm_adjust(pvalues: list[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def atomic_save_npz(path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)


def save_checkpoint(
    path: Path,
    *,
    bootstrap_deltas: np.ndarray,
    bootstrap_done: int,
    permutation_done: int,
    permutation_extreme: int,
    bootstrap_rng: np.random.Generator,
    permutation_rng: np.random.Generator,
    bootstrap_total: int,
    permutation_total: int,
    seed: int,
    n_paired: int,
) -> None:
    atomic_save_npz(
        path,
        bootstrap_deltas=bootstrap_deltas,
        bootstrap_done=np.asarray(bootstrap_done, dtype=np.int64),
        permutation_done=np.asarray(permutation_done, dtype=np.int64),
        permutation_extreme=np.asarray(permutation_extreme, dtype=np.int64),
        bootstrap_rng_state=np.asarray(
            json.dumps(bootstrap_rng.bit_generator.state)
        ),
        permutation_rng_state=np.asarray(
            json.dumps(permutation_rng.bit_generator.state)
        ),
        bootstrap_total=np.asarray(bootstrap_total, dtype=np.int64),
        permutation_total=np.asarray(permutation_total, dtype=np.int64),
        seed=np.asarray(seed, dtype=np.int64),
        n_paired=np.asarray(n_paired, dtype=np.int64),
    )


def load_checkpoint(
    path: Path,
    *,
    bootstrap_total: int,
    permutation_total: int,
    seed: int,
    n_paired: int,
    bootstrap_rng: np.random.Generator,
    permutation_rng: np.random.Generator,
):
    data = np.load(path, allow_pickle=False)

    checks = {
        "bootstrap_total": bootstrap_total,
        "permutation_total": permutation_total,
        "seed": seed,
        "n_paired": n_paired,
    }
    for key, expected in checks.items():
        actual = int(data[key].item())
        if actual != expected:
            raise RuntimeError(
                f"Checkpoint mismatch for {key}: "
                f"checkpoint={actual}, requested={expected}. "
                "Use a new output directory or delete the incompatible checkpoint."
            )

    deltas = np.asarray(data["bootstrap_deltas"], dtype=np.float64)
    if len(deltas) != bootstrap_total:
        raise RuntimeError("Checkpoint bootstrap array has unexpected length.")

    bootstrap_done = int(data["bootstrap_done"].item())
    permutation_done = int(data["permutation_done"].item())
    permutation_extreme = int(data["permutation_extreme"].item())

    bootstrap_rng.bit_generator.state = json.loads(
        str(data["bootstrap_rng_state"].item())
    )
    permutation_rng.bit_generator.state = json.loads(
        str(data["permutation_rng_state"].item())
    )

    return deltas, bootstrap_done, permutation_done, permutation_extreme


def progress_line(
    phase: str,
    done: int,
    total: int,
    *,
    resumed_from: int,
    phase_started: float,
) -> None:
    session_done = done - resumed_from
    elapsed = time.perf_counter() - phase_started

    if session_done > 0 and elapsed > 0:
        rate = session_done / elapsed
        eta = (total - done) / rate if rate > 0 else float("inf")
        rate_text = f"{rate:,.1f} resamples/s"
        eta_text = fmt_seconds(eta)
    else:
        rate_text = "-"
        eta_text = "?"

    percent = 100.0 * done / total if total else 100.0
    print(
        f"  {phase}: {done:,}/{total:,} "
        f"({percent:5.1f}%) | {rate_text} | ETA {eta_text}",
        flush=True,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--nimble", nargs="+", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bootstrap-samples", type=int, default=10000)
    p.add_argument("--permutation-samples", type=int, default=10000)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from per-dataset checkpoints in output-dir.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.bootstrap_samples <= 0:
        raise SystemExit("--bootstrap-samples must be positive")
    if args.permutation_samples <= 0:
        raise SystemExit("--permutation-samples must be positive")
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    specs = get_specs()
    qwen_records = load_latest_records(args.qwen)

    nimble_records = {}
    for path in args.nimble:
        nimble_records.update(load_latest_records(path))

    qwen_rows = [
        record
        for (model, _dataset, _rid), record in qwen_records.items()
        if model == QWEN_MODEL and record.get("status") == "ok"
    ]
    if not qwen_rows:
        raise RuntimeError("No successful Qwen predictions found.")

    datasets = sorted({str(row["dataset"]) for row in qwen_rows})
    print(
        f"Planned paired analysis: {len(datasets)} datasets | "
        f"{args.bootstrap_samples:,} bootstrap + "
        f"{args.permutation_samples:,} permutation resamples each",
        flush=True,
    )

    results = []
    overall_started = time.perf_counter()

    for dataset_index, dataset in enumerate(datasets):
        dataset_started = time.perf_counter()
        print(
            f"\n[{dataset_index + 1}/{len(datasets)}] {dataset}",
            flush=True,
        )

        labels = tuple(specs[dataset].labels)
        label_to_idx = {label: i for i, label in enumerate(labels)}
        k = len(labels)

        dataset_qwen = {
            str(row["id"]): row
            for row in qwen_rows
            if row["dataset"] == dataset
        }

        paired_rows = []
        for rid, qwen_row in dataset_qwen.items():
            key = (NIMBLE_MODEL, dataset, rid)
            nimble_row = nimble_records.get(key)

            if nimble_row is None:
                raise RuntimeError(f"Missing Nimble prediction: {dataset}/{rid}")
            if nimble_row.get("status") != "ok":
                raise RuntimeError(
                    f"Nimble prediction not successful: {dataset}/{rid}"
                )
            if str(qwen_row["gold_label"]) != str(nimble_row["gold_label"]):
                raise RuntimeError(f"Gold-label mismatch: {dataset}/{rid}")
            if (
                qwen_row.get("text_sha256")
                and nimble_row.get("text_sha256")
                and qwen_row["text_sha256"] != nimble_row["text_sha256"]
            ):
                raise RuntimeError(f"Text SHA mismatch: {dataset}/{rid}")

            paired_rows.append(
                (
                    rid,
                    str(qwen_row["gold_label"]),
                    str(qwen_row["predicted_label"]),
                    str(nimble_row["predicted_label"]),
                )
            )

        paired_rows.sort(key=lambda row: row[0])
        n = len(paired_rows)
        if not n:
            raise RuntimeError(f"No paired records for {dataset}")

        try:
            y = np.fromiter(
                (label_to_idx[row[1]] for row in paired_rows),
                dtype=np.int16,
                count=n,
            )
            qwen = np.fromiter(
                (label_to_idx[row[2]] for row in paired_rows),
                dtype=np.int16,
                count=n,
            )
            nimble = np.fromiter(
                (label_to_idx[row[3]] for row in paired_rows),
                dtype=np.int16,
                count=n,
            )
        except KeyError as exc:
            raise RuntimeError(
                f"Unexpected label in {dataset}: {exc.args[0]!r}"
            ) from exc

        qwen_f1 = macro_f1_encoded(y, qwen, k)
        nimble_f1 = macro_f1_encoded(y, nimble, k)
        observed_delta = nimble_f1 - qwen_f1

        print(
            f"  Paired records: {n:,} | "
            f"Qwen={qwen_f1:.6f} | "
            f"Nimble={nimble_f1:.6f} | "
            f"Δ(Nimble-Qwen)={observed_delta:+.6f}",
            flush=True,
        )

        groups = [np.flatnonzero(y == cls) for cls in range(k)]

        bootstrap_rng = np.random.default_rng(
            args.seed + dataset_index * 1000
        )
        permutation_rng = np.random.default_rng(
            args.seed + 100000 + dataset_index * 1000
        )

        checkpoint = checkpoint_dir / f"{dataset}.npz"
        bootstrap_deltas = np.full(
            args.bootstrap_samples,
            np.nan,
            dtype=np.float64,
        )
        bootstrap_done = 0
        permutation_done = 0
        permutation_extreme = 0

        if args.resume and checkpoint.exists():
            (
                bootstrap_deltas,
                bootstrap_done,
                permutation_done,
                permutation_extreme,
            ) = load_checkpoint(
                checkpoint,
                bootstrap_total=args.bootstrap_samples,
                permutation_total=args.permutation_samples,
                seed=args.seed,
                n_paired=n,
                bootstrap_rng=bootstrap_rng,
                permutation_rng=permutation_rng,
            )
            print(
                f"  Resuming checkpoint: bootstrap={bootstrap_done:,}, "
                f"permutation={permutation_done:,}",
                flush=True,
            )
        elif checkpoint.exists() and not args.resume:
            raise RuntimeError(
                f"Checkpoint already exists: {checkpoint}. "
                "Use --resume or a new output directory."
            )

        # ---- Paired stratified bootstrap ----
        bootstrap_resume_from = bootstrap_done
        bootstrap_started = time.perf_counter()
        progress_line(
            "Bootstrap",
            bootstrap_done,
            args.bootstrap_samples,
            resumed_from=bootstrap_resume_from,
            phase_started=bootstrap_started,
        )

        while bootstrap_done < args.bootstrap_samples:
            stop = min(
                bootstrap_done + args.chunk_size,
                args.bootstrap_samples,
            )

            for i in range(bootstrap_done, stop):
                idx = np.concatenate(
                    [
                        bootstrap_rng.choice(
                            group,
                            size=len(group),
                            replace=True,
                        )
                        for group in groups
                    ]
                )
                bootstrap_deltas[i] = (
                    macro_f1_encoded(y[idx], nimble[idx], k)
                    - macro_f1_encoded(y[idx], qwen[idx], k)
                )

            bootstrap_done = stop

            save_checkpoint(
                checkpoint,
                bootstrap_deltas=bootstrap_deltas,
                bootstrap_done=bootstrap_done,
                permutation_done=permutation_done,
                permutation_extreme=permutation_extreme,
                bootstrap_rng=bootstrap_rng,
                permutation_rng=permutation_rng,
                bootstrap_total=args.bootstrap_samples,
                permutation_total=args.permutation_samples,
                seed=args.seed,
                n_paired=n,
            )

            progress_line(
                "Bootstrap",
                bootstrap_done,
                args.bootstrap_samples,
                resumed_from=bootstrap_resume_from,
                phase_started=bootstrap_started,
            )

        # ---- Paired item-wise permutation ----
        permutation_resume_from = permutation_done
        permutation_started = time.perf_counter()
        progress_line(
            "Permutation",
            permutation_done,
            args.permutation_samples,
            resumed_from=permutation_resume_from,
            phase_started=permutation_started,
        )

        observed_abs = abs(observed_delta)

        while permutation_done < args.permutation_samples:
            stop = min(
                permutation_done + args.chunk_size,
                args.permutation_samples,
            )

            for _ in range(permutation_done, stop):
                swap = permutation_rng.random(n) < 0.5
                perm_qwen = np.where(swap, nimble, qwen)
                perm_nimble = np.where(swap, qwen, nimble)

                perm_delta = (
                    macro_f1_encoded(y, perm_nimble, k)
                    - macro_f1_encoded(y, perm_qwen, k)
                )
                if abs(perm_delta) >= observed_abs - 1e-15:
                    permutation_extreme += 1

            permutation_done = stop

            save_checkpoint(
                checkpoint,
                bootstrap_deltas=bootstrap_deltas,
                bootstrap_done=bootstrap_done,
                permutation_done=permutation_done,
                permutation_extreme=permutation_extreme,
                bootstrap_rng=bootstrap_rng,
                permutation_rng=permutation_rng,
                bootstrap_total=args.bootstrap_samples,
                permutation_total=args.permutation_samples,
                seed=args.seed,
                n_paired=n,
            )

            progress_line(
                "Permutation",
                permutation_done,
                args.permutation_samples,
                resumed_from=permutation_resume_from,
                phase_started=permutation_started,
            )

        valid_deltas = bootstrap_deltas[:bootstrap_done]
        ci_low = float(np.percentile(valid_deltas, 2.5))
        ci_high = float(np.percentile(valid_deltas, 97.5))
        permutation_p = float(
            (permutation_extreme + 1)
            / (args.permutation_samples + 1)
        )

        results.append(
            {
                "dataset": dataset,
                "n_paired": n,
                "qwen_macro_f1": qwen_f1,
                "nimble_macro_f1": nimble_f1,
                "delta_nimble_minus_qwen": observed_delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "bootstrap_mean_delta": float(valid_deltas.mean()),
                "bootstrap_p_nimble_gt_qwen": float(
                    np.mean(valid_deltas > 0)
                ),
                "bootstrap_p_qwen_gt_nimble": float(
                    np.mean(valid_deltas < 0)
                ),
                "permutation_p": permutation_p,
                "permutation_extreme_count": permutation_extreme,
            }
        )

        # Write partial results after every completed dataset.
        pd.DataFrame(results).to_csv(
            args.output_dir / "partial_results.csv",
            index=False,
        )

        print(
            f"  Dataset complete in "
            f"{fmt_seconds(time.perf_counter() - dataset_started)} | "
            f"95% CI [{ci_low:+.6f}, {ci_high:+.6f}] | "
            f"p={permutation_p:.8f}",
            flush=True,
        )

    adjusted = holm_adjust(
        [float(row["permutation_p"]) for row in results]
    )

    for row, holm_p in zip(results, adjusted):
        row["holm_p"] = float(holm_p)
        ci_excludes_zero = row["ci_low"] > 0 or row["ci_high"] < 0
        row["significant_0_05"] = bool(
            holm_p < 0.05 and ci_excludes_zero
        )
        delta = row["delta_nimble_minus_qwen"]
        row["numerical_winner"] = (
            NIMBLE_MODEL if delta > 0
            else QWEN_MODEL if delta < 0
            else "tie"
        )

    output = pd.DataFrame(results)
    output_path = (
        args.output_dir
        / "qwen_vs_nimble_paired_macro_f1.csv"
    )
    output.to_csv(output_path, index=False)

    metadata = {
        "contrast": "Macro-F1(Nimble-9B) - Macro-F1(Qwen3.5-9B)",
        "pairing": "same dataset and record ID",
        "integrity_checks": [
            "gold_label equality",
            "text_sha256 equality",
            "successful prediction status",
        ],
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "method": "paired stratified percentile bootstrap",
            "confidence_level": 0.95,
        },
        "permutation": {
            "samples": args.permutation_samples,
            "method": "paired item-wise prediction swap",
            "alternative": "two-sided",
            "p_value_correction": "(extreme + 1) / (samples + 1)",
        },
        "multiplicity": {
            "method": "Holm step-down correction",
            "family": "five Qwen-vs-Nimble task comparisons",
        },
        "seed": args.seed,
        "chunk_size": args.chunk_size,
        "resumable": True,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL RESULTS", flush=True)
    print(output.to_string(index=False), flush=True)
    print(
        f"\nSaved: {output_path}\n"
        f"Total elapsed: "
        f"{fmt_seconds(time.perf_counter() - overall_started)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
