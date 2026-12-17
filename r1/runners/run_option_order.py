#!/usr/bin/env python3
"""R1 option-order robustness runner.

Runs ONLY a schema perturbation condition (normally reversed). Original-order
predictions should be taken from the frozen benchmark rather than rerun.

Supports:
- local Ollama/System-One models
- OpenRouter Decisions models
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import get_specs, question_for
from evaluate_decision_models import (
    EvalItem, append_jsonl, load_dataset, summarize_predictions,
    load_latest_records
)
from si_lab_decision_client import SiLabOllamaDecisionClient
from openrouter_only.openrouter_common import (
    call_openrouter, validate_openrouter_response, get_api_key
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def schema_for(dataset: str, variant: str):
    q = question_for(dataset)
    out = {}
    for name, spec in q.items():
        spec2 = dict(spec)
        criteria = spec2.get("criteria")

        if spec2.get("type") == "choice" and isinstance(criteria, dict):
            items = list(criteria.items())

            if variant == "reversed":
                items = list(reversed(items))

            elif variant == "cyclic" and len(items) > 1:
                # Deterministic one-position left rotation:
                # [A, B, C, D] -> [B, C, D, A]
                items = items[1:] + items[:1]

            spec2["criteria"] = dict(items)

        out[name] = spec2
    return out


def schema_sha256(schema):
    payload = json.dumps(schema, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def base_record(model, item, variant, latency_ms, attempts):
    schema = schema_for(item.dataset, variant)
    return {
        "timestamp": utc_now(),
        "model": model,
        "dataset": item.dataset,
        "id": item.record_id,
        "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
        "gold_label": item.gold_label,
        "schema_variant": variant,
        "schema_sha256": schema_sha256(schema),
        "latency_ms": round(latency_ms, 3),
        "attempts": attempts,
    }


async def eval_ollama(client, model, item, spec, variant, retries, retry_base):
    started = time.perf_counter()
    last = None
    for attempt in range(1, retries + 2):
        try:
            answers = await client.adecide(item.text, schema_for(item.dataset, variant))
            ans = answers[spec.answer_name]
            if ans.choice not in spec.labels:
                raise RuntimeError(f"invalid label {ans.choice!r}")
            r = base_record(model, item, variant, (time.perf_counter()-started)*1000, attempt)
            r.update({
                "status": "ok",
                "predicted_label": ans.choice,
                "probabilities": ans.probabilities,
                "systemone_confidence": ans.confidence,
                "transport": ans.transport,
                "usage": ans.usage,
                "error": None,
            })
            return r
        except Exception as exc:
            last = exc
            if attempt > retries:
                break
            await asyncio.sleep(retry_base * (2 ** (attempt - 1)) + random.random() * 0.25)
    r = base_record(model, item, variant, (time.perf_counter()-started)*1000, retries+1)
    r.update({
        "status": "error", "predicted_label": None, "probabilities": None,
        "systemone_confidence": None, "transport": "systemone",
        "usage": None, "error": f"{type(last).__name__}: {last}",
    })
    return r


async def eval_openrouter(client, model, item, spec, variant, retries, retry_base):
    started = time.perf_counter()
    last = None
    for attempt in range(1, retries + 2):
        try:
            data = await call_openrouter(
                client, model, item.text, schema_for(item.dataset, variant)
            )
            choice, probabilities, confidence, usage = validate_openrouter_response(data, spec)
            r = base_record(model, item, variant, (time.perf_counter()-started)*1000, attempt)
            r.update({
                "status": "ok",
                "predicted_label": choice,
                "probabilities": probabilities,
                "systemone_confidence": confidence,
                "transport": "openrouter_decisions",
                "usage": usage,
                "error": None,
            })
            return r
        except httpx.HTTPStatusError as exc:
            last = exc
            status = exc.response.status_code

            # Permanent client errors should fail immediately.
            # Retry only transient HTTP failures.
            if (
                400 <= status < 500
                and status not in {408, 409, 425, 429}
            ):
                break

            if attempt > retries:
                break

            await asyncio.sleep(
                retry_base * (2 ** (attempt - 1))
                + random.random() * 0.25
            )

        except Exception as exc:
            last = exc

            if attempt > retries:
                break

            await asyncio.sleep(
                retry_base * (2 ** (attempt - 1))
                + random.random() * 0.25
            )

    r = base_record(
        model,
        item,
        variant,
        (time.perf_counter()-started)*1000,
        attempt,
    )
    r.update({
        "status": "error", "predicted_label": None, "probabilities": None,
        "systemone_confidence": None, "transport": "openrouter_decisions",
        "usage": None, "error": f"{type(last).__name__}: {last}",
    })
    return r


async def main_async(args):
    specs = get_specs(args.datasets)
    items = []
    quality = {}
    for dataset in args.datasets:
        ds_items, q = load_dataset(
            specs[dataset],
            samples_per_class=args.samples_per_class,
            seed=args.seed,
        )
        items.extend(ds_items)
        quality[dataset] = q

    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.jsonl"
    err_path = args.output / "errors.jsonl"

    config = {
        "created_at": utc_now(),
        "purpose": "IEEE Access R1 option-order robustness",
        "backend": args.backend,
        "model": args.model,
        "datasets": args.datasets,
        "schema_variant": args.option_order,
        "samples_per_class": args.samples_per_class,
        "seed": args.seed,
        "concurrency": args.concurrency,
        "timeout": args.timeout,
        "retries": args.retries,
        "dataset_sha256": {k: v["sha256"] for k, v in quality.items()},
        "selected_rows": {d: sum(i.dataset == d for i in items) for d in args.datasets},
    }
    (args.output / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output / "data_quality.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    successful = set()

    if args.resume and pred_path.exists():
        latest = load_latest_records(pred_path)
        successful = {
            (model, dataset, rid)
            for (model, dataset, rid), record in latest.items()
            if model == args.model and record.get("status") == "ok"
        }

    pending_items = [
        item
        for item in items
        if (args.model, item.dataset, item.record_id) not in successful
    ]

    print(
        f"selected={len(items)} "
        f"resumed={len(items) - len(pending_items)} "
        f"pending={len(pending_items)}",
        flush=True,
    )

    queue = asyncio.Queue()
    for item in pending_items:
        await queue.put(item)
    for _ in range(args.concurrency):
        await queue.put(None)

    write_lock = asyncio.Lock()
    counts = {"done": 0, "errors": 0}
    total_pending = len(pending_items)

    if args.backend == "ollama":
        api_key = os.getenv("SI_LAB_API_KEY")
        clients = [
            SiLabOllamaDecisionClient(
                base_url=args.base_url,
                model=args.model,
                api_key=api_key or None,
                system_one_url=f"{args.ollama_base_url.rstrip('/')}/v1/systemone",
                transport="systemone",
                timeout=args.timeout,
            )
            for _ in range(args.concurrency)
        ]

        async def worker(idx):
            client = clients[idx]
            while True:
                item = await queue.get()
                if item is None:
                    queue.task_done()
                    break
                rec = await eval_ollama(
                    client, args.model, item, specs[item.dataset],
                    args.option_order, args.retries, args.retry_base_seconds
                )
                async with write_lock:
                    append_jsonl(pred_path, rec)
                    if rec["status"] == "error":
                        append_jsonl(err_path, rec)
                    counts["done"] += 1
                    counts["errors"] += int(rec["status"] == "error")
                    if counts["done"] % args.progress_every == 0 or counts["done"] == total_pending:
                        print(
                            f"{counts['done']}/{total_pending} "
                            f"errors={counts['errors']}",
                            flush=True,
                        )
                queue.task_done()

        await asyncio.gather(*(worker(i) for i in range(args.concurrency)))
        await asyncio.gather(*(c.aclose() for c in clients), return_exceptions=True)

    else:
        key = get_api_key(None)
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as client:
            async def worker():
                while True:
                    item = await queue.get()
                    if item is None:
                        queue.task_done()
                        break
                    rec = await eval_openrouter(
                        client, args.model, item, specs[item.dataset],
                        args.option_order, args.retries, args.retry_base_seconds
                    )
                    async with write_lock:
                        append_jsonl(pred_path, rec)
                        if rec["status"] == "error":
                            append_jsonl(err_path, rec)
                        counts["done"] += 1
                        counts["errors"] += int(rec["status"] == "error")
                        if counts["done"] % args.progress_every == 0 or counts["done"] == len(items):
                            print(f"{counts['done']}/{len(items)} errors={counts['errors']}", flush=True)
                    queue.task_done()
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))

    summarize_predictions(
        pred_path, args.output, specs,
        models=[args.model], datasets=args.datasets,
        calibration_bins=10, bootstrap_samples=1000, seed=args.seed
    )
    return 2 if counts["errors"] else 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["ollama", "openrouter"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--option-order", choices=["reversed", "cyclic"], default="reversed")
    p.add_argument("--samples-per-class", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-base-seconds", type=float, default=1.0)
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip successful model/dataset/ID records already in predictions.jsonl.",
    )
    p.add_argument("--base-url", default="http://127.0.0.1:11435")
    p.add_argument("--ollama-base-url", default="http://127.0.0.1:11435")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
