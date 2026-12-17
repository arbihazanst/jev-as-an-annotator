#!/usr/bin/env python3

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


TARGET_DATASETS = {
    "sentiment_id",
    "emotion_id",
    "sentiment_tr",
    "emotion_tr",
    "sentiment_hau",
}

ORIGINAL_MODELS = [
    "typesafe/jev-1.13",
    "openai/gpt-6-luna-decisions",
    "perplexity/pplx-decider-v1.1-27b",
    "microsoft/microsoft-decision-1",
    "nimble:9b",
    "tev1:0.8b",
    "tev1:4b",
    "clef-flash:9b",
    "clef:27b",
]

EXTRA_MODELS = {
    "qwen3.5:9b":
        Path("results/r1/generative_qwen35_9b/predictions.jsonl"),

    "nace-ai/drex-max-v2":
        Path("results/r1/frontier_drex_max_v2/predictions.jsonl"),

    "liquid/d1.3-ultra":
        Path("results/r1/frontier_liquid_d13_ultra/predictions.jsonl"),
}

ALL_MODELS = ORIGINAL_MODELS + list(EXTRA_MODELS)

OUTDIR = Path("results/r1/matched_12model")
OUTDIR.mkdir(parents=True, exist_ok=True)


MALFORMED_LINES = []


def read_jsonl(path, tolerate_invalid=False):
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                if tolerate_invalid:
                    MALFORMED_LINES.append({
                        "path": str(path),
                        "line": line_no,
                        "error": str(exc),
                    })
                    print(
                        f"WARNING: malformed JSON skipped: "
                        f"{path}:{line_no}",
                        flush=True,
                    )
                    continue

                raise RuntimeError(
                    f"Invalid JSON {path}:{line_no}"
                ) from exc


def usable(r):
    return (
        r.get("status") == "ok"
        and r.get("predicted_label") is not None
        and r.get("dataset") in TARGET_DATASETS
    )


def key_for(r):
    return str(r["dataset"]), str(r["id"])


# =========================================================
# Reference = Drex matched 5,500 subset
# =========================================================

reference = {}

for r in read_jsonl(
    EXTRA_MODELS["nace-ai/drex-max-v2"]
):
    if (
        usable(r)
        and r.get("model") == "nace-ai/drex-max-v2"
    ):
        reference[key_for(r)] = r

reference_keys = set(reference)

print("Reference items:", len(reference_keys))

if len(reference_keys) != 5500:
    raise RuntimeError(
        f"Expected 5500 reference items, got {len(reference_keys)}"
    )


# =========================================================
# Store valid compatible predictions
# =========================================================

records = {
    model: {}
    for model in ALL_MODELS
}

issues = defaultdict(list)


def consider(model, r, source):
    if not usable(r):
        return

    if r.get("model") != model:
        return

    key = key_for(r)

    if key not in reference_keys:
        return

    ref = reference[key]

    if r.get("gold_label") != ref.get("gold_label"):
        issues[key].append({
            "model": model,
            "reason": "gold_mismatch",
            "source": str(source),
        })
        return

    if r.get("text_sha256") != ref.get("text_sha256"):
        issues[key].append({
            "model": model,
            "reason": "text_sha_mismatch",
            "source": str(source),
        })
        return

    old = records[model].get(key)

    if old is not None:

        if (
            old.get("predicted_label")
            != r.get("predicted_label")
        ):
            raise RuntimeError(
                "\nCONFLICTING FROZEN PREDICTIONS\n"
                f"model={model}\n"
                f"key={key}\n"
                f"old={old.get('predicted_label')}\n"
                f"new={r.get('predicted_label')}\n"
                f"new_source={source}\n"
            )

        return

    records[model][key] = r


# =========================================================
# New R1 models from explicit paths
# =========================================================

for model, path in EXTRA_MODELS.items():

    for r in read_jsonl(path):
        consider(model, r, path)

    print(
        f"{model}: {len(records[model])}/5500"
    )


# =========================================================
# Frozen original models only: exclude results/r1
# =========================================================

candidate_files = []

for path in Path("results").rglob("*.jsonl"):

    rel = path.relative_to("results")

    if rel.parts and rel.parts[0] == "r1":
        continue

    if path.name == "errors.jsonl":
        continue

    candidate_files.append(path)


print(
    f"\nScanning {len(candidate_files)} frozen JSONL files..."
)

for i, path in enumerate(candidate_files, 1):

    for r in read_jsonl(path, tolerate_invalid=True):

        model = str(r.get("model", ""))

        if model not in ORIGINAL_MODELS:
            continue

        consider(model, r, path)

    if i % 10 == 0:
        print(
            f"  scanned {i}/{len(candidate_files)}"
        )


# =========================================================
# Missing records are also incompatibilities
# =========================================================

for model in ORIGINAL_MODELS:

    present = set(records[model])

    for key in reference_keys - present:

        # If already recorded as SHA/gold mismatch, retain that
        # precise reason and don't add generic missing.
        model_has_issue = any(
            x["model"] == model
            for x in issues.get(key, [])
        )

        if not model_has_issue:
            issues[key].append({
                "model": model,
                "reason": "missing_successful_prediction",
                "source": "",
            })


# =========================================================
# Exact common 12-model intersection
# =========================================================

common = set.intersection(
    *[
        set(records[model])
        for model in ALL_MODELS
    ]
)

excluded = reference_keys - common

print("\n===== EXACT 12-MODEL COMMON PANEL =====")
print("Reference:", len(reference_keys))
print("Common:", len(common))
print("Excluded:", len(excluded))

counts = Counter(
    dataset
    for dataset, _ in common
)

ref_counts = Counter(
    dataset
    for dataset, _ in reference_keys
)

for ds in sorted(TARGET_DATASETS):
    print(
        f"{ds:15s} "
        f"{counts[ds]}/{ref_counts[ds]} "
        f"(excluded={ref_counts[ds]-counts[ds]})"
    )


# =========================================================
# Print and save exclusions
# =========================================================

print("\n===== EXCLUSIONS =====")

exclusion_rows = []

for key in sorted(excluded):

    dataset, rid = key

    key_issues = issues.get(key, [])

    print(
        f"{dataset}/{rid}"
    )

    for issue in key_issues:
        print(
            f"  {issue['model']}: "
            f"{issue['reason']}"
        )

        exclusion_rows.append({
            "dataset": dataset,
            "id": rid,
            "model": issue["model"],
            "reason": issue["reason"],
            "source": issue["source"],
        })


with (
    OUTDIR / "excluded_items.csv"
).open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset",
            "id",
            "model",
            "reason",
            "source",
        ],
    )

    writer.writeheader()
    writer.writerows(exclusion_rows)


# =========================================================
# Coverage table before intersection
# =========================================================

coverage_rows = []

for model in ALL_MODELS:

    present = set(records[model])

    row = {
        "model": model,
        "n_compatible": len(present),
        "n_reference": len(reference_keys),
    }

    for ds in sorted(TARGET_DATASETS):
        row[ds] = sum(
            1
            for k in present
            if k[0] == ds
        )

    coverage_rows.append(row)


with (
    OUTDIR / "coverage_report.csv"
).open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            coverage_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(coverage_rows)


# =========================================================
# Save malformed historical-line audit
# =========================================================

malformed_path = OUTDIR / "malformed_jsonl_lines.csv"

with malformed_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "path",
            "line",
            "error",
        ],
    )

    writer.writeheader()
    writer.writerows(MALFORMED_LINES)

print(
    f"Malformed historical JSONL lines skipped: "
    f"{len(MALFORMED_LINES)}"
)

if MALFORMED_LINES:
    print(
        f"Malformed-line report: {malformed_path}"
    )


# =========================================================
# Write exact matched 12-model panel
# =========================================================

out = (
    OUTDIR
    / "combined_predictions_5496.jsonl"
)

with out.open(
    "w",
    encoding="utf-8",
) as f:

    for model in ALL_MODELS:

        for key in sorted(common):

            f.write(
                json.dumps(
                    records[model][key],
                    ensure_ascii=False,
                )
                + "\n"
            )


expected = len(common) * len(ALL_MODELS)

print("\n===== OUTPUT =====")
print("Models:", len(ALL_MODELS))
print("Items/model:", len(common))
print("Total records:", expected)
print("Saved:", out)

if len(common) != 5496:
    print(
        "\nWARNING: expected 5496 based on diagnostics, "
        f"but obtained {len(common)}."
    )
