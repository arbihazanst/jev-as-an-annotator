# JEV-as-an-Annotator — Reproducibility Repository

This repository contains the frozen predictions, evaluation code, statistical
analyses, and robustness experiments used in our comparative study of
System-One decision models for multilingual NLP annotation and classification.

The benchmark covers sentiment and emotion tasks in Indonesian, Turkish, and
Hausa, together with reviewer-requested experiments on generative LLM
baselines, paired statistical significance, calibration, selective prediction,
option ordering, and decision-schema wording robustness.

## Reproducibility scope

The primary goal of this repository is **computational reproducibility of the
reported analyses from frozen model outputs**.

The repository intentionally excludes:

- live API keys or credentials;
- SSH credentials or passwords;
- private server addresses;
- SSH tunnel configuration;
- private deployment configuration;
- private model-server inventories.

Hosted models may change or become unavailable over time. Therefore, frozen
prediction artifacts are the authoritative basis for reproducing the
statistical analyses reported in the paper.

See `REPRODUCIBILITY.md` for details.

## Final benchmark panel

The final reviewer-revision analysis contains **12 models**:

| Model | Role |
|---|---|
| `typesafe/jev-1.13` | Original decision model |
| `openai/gpt-6-luna-decisions` | Original decision model |
| `perplexity/pplx-decider-v1.1-27b` | Original decision model |
| `microsoft/microsoft-decision-1` | Original decision model |
| `nimble:9b` | Original decision model |
| `tev1:0.8b` | Original decision model |
| `tev1:4b` | Original decision model |
| `clef-flash:9b` | Original decision model |
| `clef:27b` | Original decision model |
| `qwen3.5:9b` | Generative LLM baseline |
| `nace-ai/drex-max-v2` | Contemporary decision validation |
| `liquid/d1.3-ultra` | Contemporary decision validation |

## Task settings

| Dataset | Task | Language |
|---|---|---|
| `sentiment_id` | Sentiment | Indonesian |
| `emotion_id` | Emotion | Indonesian |
| `sentiment_tr` | Sentiment | Turkish |
| `emotion_tr` | Emotion | Turkish |
| `sentiment_hau` | Sentiment | Hausa |

## Canonical matched panel

The final paired statistical analyses use the strict intersection of successful
and content-compatible predictions across all 12 models.

- Nominal evaluation records: **5,500 per model**
- Strict matched records: **5,496 per model**
- Number of models: **12**
- Total model-record predictions: **65,952**

Per-model matched counts:

| Dataset | Matched records |
|---|---:|
| `sentiment_id` | 749 |
| `emotion_id` | 1,249 |
| `sentiment_tr` | 750 |
| `emotion_tr` | 1,998 |
| `sentiment_hau` | 750 |
| **Total** | **5,496** |

Four records were excluded from the strict common intersection:

1. `emotion_id / 264`: historical text-version mismatch;
2. `emotion_tr / 14899`: no successful frozen GPT-6 Luna prediction;
3. `emotion_tr / 32563`: no successful frozen GPT-6 Luna prediction;
4. `sentiment_id / 3535`: no successful frozen GPT-6 Luna prediction.

Canonical prediction file:

    results/r1/matched_12model/combined_predictions_5496.jsonl

Historical missing predictions were not replaced using newer model revisions.

## Reviewer-revision experiments

### Generative baseline

The conventional generative baseline is:

    qwen3.5:9b

Results:

    results/r1/generative_qwen35_9b/

### Contemporary validation models

Two additional contemporary decision models were evaluated:

    nace-ai/drex-max-v2
    liquid/d1.3-ultra

Their frozen predictions are included in the final 12-model panel.

### Paired Macro-F1 analysis

The revision uses paired Macro-F1 analysis based on identical records,
including:

- 10,000 stratified paired bootstrap samples;
- 10,000 paired permutation samples;
- Holm multiplicity correction within each dataset;
- leader-versus-competitor comparisons.

The results support the central conclusion that **no single model is
universally best across all tasks and languages**.

### Calibration and selective prediction

For models with native probability vectors, the revision evaluates:

- expected calibration error;
- maximum calibration error;
- signed calibration gap;
- multiclass Brier score;
- log loss;
- confidence-correctness AUROC;
- area under the risk-coverage curve;
- selective performance at multiple coverage levels.

The generative Qwen baseline is excluded from probability-based analyses
because it does not provide comparable native decision probability vectors.

Confidence is interpreted as a **model- and task-specific triage signal** rather
than a universally calibrated probability for unconditional automation.

### Option-order robustness

Representative models were evaluated after semantically irrelevant
reordering of decision options.

Results:

    results/r1/option_order/

### Schema-wording robustness

Representative models were evaluated under semantically equivalent changes to:

- task instruction wording;
- label-description wording.

Results:

    results/r1/schema_robustness/

A condition is treated as sensitive when:

    flip rate > 5% OR |Delta Macro-F1| > 0.02

This is a prespecified sensitivity criterion, not a statistical significance
test.

## Repository structure

    .
    ├── data/
    ├── r1/
    │   ├── analysis/
    │   └── runners/
    ├── results/
    │   ├── r1/
    │   └── ...
    ├── reproducibility/
    │   ├── artifact_manifest.csv
    │   ├── dataset_manifest.csv
    │   ├── model_manifest.csv
    │   ├── environment.txt
    │   ├── requirements-lock.txt
    │   ├── build_artifact_manifest.py
    │   └── security_audit.py
    ├── REPRODUCIBILITY.md
    ├── SECURITY.md
    └── README.md

Historical result directories are retained for provenance and auditability.
Paper-facing paired analyses should use the canonical R1 matched panel instead
of reconstructing results from arbitrary historical folders.

## Artifact integrity

Dataset hashes:

    reproducibility/dataset_manifest.csv

Model manifest:

    reproducibility/model_manifest.csv

Paper-facing artifact hashes:

    reproducibility/artifact_manifest.csv

## Security

Credentials are read at runtime from local environment variables and are never
required to reproduce the frozen statistical analyses.

Run the repository security gate with:

    python reproducibility/security_audit.py

See `SECURITY.md` for the public/private infrastructure boundary.

## Environment

The sanitized environment metadata is stored in:

    reproducibility/environment.txt
    reproducibility/requirements-lock.txt

Hostnames, SSH details, server addresses, tunnel configuration, and
credentials are intentionally excluded.

## Historical provider drift

Some provider-managed models and endpoints used by the historical benchmark
may have changed or been retired.

We therefore distinguish:

**Analysis reproducibility:** reported metrics and statistical analyses can be
reproduced from the frozen predictions in this repository.

**Inference replicability:** exact re-execution may not be possible when a
provider changes a model revision, endpoint, serialization, or serving stack.

Historical frozen predictions are never silently substituted with output from
a newer revision.

## Release

The manuscript should cite an immutable release/tag rather than the moving
development branch.

Planned release tag:

    ieee-access-r1-repro-v1.0

The release tag will be created only after final artifact validation, testing,
security auditing, and manifest generation.
