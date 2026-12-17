# R1 Reviewer-Revision Results

This directory contains the canonical paper-facing artifacts for the IEEE Access
revision.

Historical benchmark outputs remain elsewhere under `results/` for provenance,
but the final paired analyses should use the canonical matched panel documented
here.

## Canonical 12-model panel

Primary file:

    matched_12model/combined_predictions_5496.jsonl

Expected properties:

- 12 models
- 5 task settings
- 5,496 matched records per model
- 65,952 total prediction records

Matched records per model:

| Dataset | N |
|---|---:|
| emotion_id | 1,249 |
| emotion_tr | 1,998 |
| sentiment_hau | 750 |
| sentiment_id | 749 |
| sentiment_tr | 750 |
| Total | 5,496 |

Four nominal records are excluded from the strict common intersection:

- `emotion_id / 264`: historical text-version mismatch
- `emotion_tr / 14899`: no successful frozen GPT-6 Luna prediction
- `emotion_tr / 32563`: no successful frozen GPT-6 Luna prediction
- `sentiment_id / 3535`: no successful frozen GPT-6 Luna prediction

No historical missing prediction was filled by rerunning a newer model revision.

## Historical malformed JSONL audit

Malformed lines encountered while reading historical source artifacts were
skipped and logged rather than silently repaired.

Audit file:

    matched_12model/malformed_jsonl_lines.csv

The canonical matched panel itself is valid JSONL.

## Generative baseline

The conventional generative baseline is:

    qwen3.5:9b

Artifacts:

    generative_qwen35_9b/

## Contemporary validation models

The reviewer revision also includes:

    nace-ai/drex-max-v2
    liquid/d1.3-ultra

Their frozen predictions are included in the canonical 12-model panel.

## Paired Macro-F1 statistics

The revision uses paired analyses on identical records, including:

- 10,000 stratified paired bootstrap samples
- 10,000 paired permutation samples
- Holm multiplicity correction within each dataset
- leader-versus-competitor comparisons

These analyses complement the original accuracy-based McNemar comparisons.

## Calibration and selective prediction

Probability-based analyses include:

- ECE
- MCE
- signed calibration gap
- multiclass Brier score
- log loss
- confidence-correctness AUROC
- AURC
- retained performance at multiple coverage levels

The generative Qwen baseline is excluded from probability-based analyses because
it does not provide a comparable native decision probability vector.

## Option-order robustness

Artifacts:

    option_order/

Representative models:

- Jev-1.13
- GPT-6 Luna Decisions
- Tev1-4B

Perturbations include reversed option order and, where triggered, cyclic option
order.

Prespecified sensitivity criterion:

    flip rate > 5% OR |Delta Macro-F1| > 0.02

This criterion is not a statistical significance test.

## Schema-wording robustness

Artifacts:

    schema_robustness/

Perturbations include:

- task-instruction paraphrasing
- label-description paraphrasing

The same prespecified sensitivity criterion is used.

## Frozen-results policy

Original benchmark models are not selectively rerun to repair historical gaps
because provider-managed models, endpoints, and serving stacks may change over
time.

The final reviewer-revision analyses therefore preserve frozen outputs and use
the strict common intersection for paired comparisons.
