# Reproducibility Guide

## Scope

This repository primarily supports computational reproduction of the reported
analyses from frozen prediction outputs.

Exact historical inference may not always be reproducible because some hosted
models, endpoints, provider serialization formats, and model revisions can
change over time.

## Security boundary

The public repository intentionally excludes:

- API credentials
- passwords
- SSH credentials
- private keys
- private server addresses
- SSH tunnel configuration
- private deployment configuration
- private model-server inventories

Access to the authors' private inference infrastructure is not required to
reproduce the statistical analyses.

## Canonical matched panel

Use:

    results/r1/matched_12model/combined_predictions_5496.jsonl

Expected invariants:

    models = 12
    records per model = 5,496
    total predictions = 65,952
    datasets = 5

Expected records per dataset per model:

    emotion_id       1,249
    emotion_tr       1,998
    sentiment_hau      750
    sentiment_id       749
    sentiment_tr       750

## Dataset integrity

Dataset hashes are stored in:

    reproducibility/dataset_manifest.csv

## Model metadata

Final model roles and execution categories are stored in:

    reproducibility/model_manifest.csv

## Artifact integrity

Paper-facing artifact hashes are stored in:

    reproducibility/artifact_manifest.csv

Regenerate them with:

    python reproducibility/build_artifact_manifest.py

## Paired Macro-F1 analysis

The final reviewer-revision statistical design uses:

- 10,000 stratified paired bootstrap samples
- 10,000 paired permutation samples
- fixed random seed
- Holm correction within each dataset
- leader-versus-competitor comparisons

All paired analyses use the strict common matched panel.

## Calibration and selective prediction

For models with complete native class-probability vectors, analyses include:

- ECE
- MCE
- signed calibration gap
- multiclass Brier score
- log loss
- confidence-correctness AUROC
- AURC
- selective coverage

Coverage levels include:

    1.00
    0.95
    0.90
    0.80
    0.70
    0.50

The generative Qwen baseline is excluded from probability-based analyses.

## Robustness experiments

Option-order and schema-wording experiments use representative models on the
Turkish sentiment and emotion tasks.

Sampling uses:

    250 examples per class
    seed = 42

Sensitivity criterion:

    flip rate > 0.05 OR |Delta Macro-F1| > 0.02

Original benchmark predictions remain frozen. Only perturbed conditions are
newly inferred.

## Historical provider drift

Frozen historical predictions are retained because exact historical model
re-execution may be impossible when providers:

- retire model revisions
- update endpoints
- change serialization
- change serving infrastructure
- modify models behind stable identifiers

A newer revision is never silently substituted for a historical model output.

## Environment

Install project dependencies with:

    python -m pip install -r requirements.txt

The final environment snapshot is stored in:

    reproducibility/requirements-lock.txt
    reproducibility/environment.txt

The environment file intentionally excludes hostnames, usernames, SSH routes,
server addresses, and credentials.

## Validation

Compile the paper-facing Python code:

    python -m compileall -q dataset_registry.py evaluate_decision_models.py compare_all_models.py si_lab_decision_client.py openrouter_only r1 reproducibility

Run tests:

    python -m unittest discover -s tests -v

Run the security gate:

    python reproducibility/security_audit.py

Expected result:

    SECURITY AUDIT PASSED

## Release

The manuscript should cite an immutable release or tag rather than a moving
branch.

Planned tag:

    ieee-access-r1-repro-v1.0
