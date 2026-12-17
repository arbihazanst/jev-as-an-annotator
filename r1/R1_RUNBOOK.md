# IEEE Access R1 Experiment Runbook

This bundle is designed to be copied into the root of:

`arbihazanst/jev-as-an-annotator`

Recommended placement:

```text
jev-as-an-annotator/
├── r1/
│   ├── analysis/
│   └── runners/
└── results/r1/
```

The scripts intentionally do **not** overwrite the original benchmark.

---

## 0. Prepare

```bash
cd jev-as-an-annotator
git checkout -b r1-experiments
mkdir -p results/r1
```

Copy this bundle's `analysis/` and `runners/` under `r1/`.

Run existing tests:

```bash
python -m unittest discover -s tests -v
```

---

## 1. Generative baseline first: smoke test Qwen3.5-9B

The current repo already supports a normal generative chat path via `--transport chat`.

```bash
python evaluate_decision_models.py \
  --models qwen3.5:9b \
  --datasets sentiment_tr \
  --samples-per-class 2 \
  --seed 42 \
  --transport chat \
  --concurrency 2 \
  --output results/r1/generative_qwen35_9b_smoke
```

Inspect:

```bash
cat results/r1/generative_qwen35_9b_smoke/summary.csv
cat results/r1/generative_qwen35_9b_smoke/errors.jsonl 2>/dev/null || true
```

If clean, run the five-setting subset:

```bash
python evaluate_decision_models.py \
  --models qwen3.5:9b \
  --datasets sentiment_id emotion_id sentiment_tr emotion_tr sentiment_hau \
  --samples-per-class 250 \
  --seed 42 \
  --transport chat \
  --concurrency 2 \
  --output results/r1/generative_qwen35_9b
```

This is approximately 5,500 local generative decisions.

### Compare against existing Nimble-9B on the exact same sampled IDs

```bash
python r1/analysis/compare_generative_subset.py \
  --generative results/r1/generative_qwen35_9b/predictions.jsonl \
  --decision \
    results/full_w_jev_indonesian/predictions_indonesian_all_models.jsonl \
    results/si_lab_turkiye/predictions_turkiye_all_models.jsonl \
    results/si_lab_hausa/predictions.jsonl \
  --decision-model nimble:9b \
  --output results/r1/generative_qwen35_9b/comparison_with_nimble.csv
```

---

## 2. Reversed option-order robustness

Use three representative models only:

- Jev
- PPLX Decider
- Tev1-4B

Datasets:

- Turkish sentiment
- Turkish emotion

Subset:

- 250 examples/class
- seed 42

### Jev

```bash
python r1/runners/run_option_order.py \
  --backend openrouter \
  --model typesafe/jev-1.13 \
  --datasets sentiment_tr emotion_tr \
  --option-order reversed \
  --samples-per-class 250 \
  --seed 42 \
  --concurrency 5 \
  --output results/r1/option_order/jev_reversed
```

### PPLX Decider

```bash
python r1/runners/run_option_order.py \
  --backend openrouter \
  --model perplexity/pplx-decider-v1.1-27b \
  --datasets sentiment_tr emotion_tr \
  --option-order reversed \
  --samples-per-class 250 \
  --seed 42 \
  --concurrency 5 \
  --output results/r1/option_order/pplx_reversed
```

### Tev1-4B

```bash
python r1/runners/run_option_order.py \
  --backend ollama \
  --model tev1:4b \
  --datasets sentiment_tr emotion_tr \
  --option-order reversed \
  --samples-per-class 250 \
  --seed 42 \
  --concurrency 2 \
  --output results/r1/option_order/tev1_4b_reversed
```

### Analyze each reversed run against frozen original predictions

Jev:

```bash
python r1/analysis/analyze_option_order.py \
  --original results/jev_full_turkiye/predictions.jsonl \
  --reversed results/r1/option_order/jev_reversed/predictions.jsonl \
  --output-dir results/r1/option_order/analysis_jev
```

PPLX:

```bash
python r1/analysis/analyze_option_order.py \
  --original results/perplexity_full_id_tr_hau/predictions.jsonl \
  --reversed results/r1/option_order/pplx_reversed/predictions.jsonl \
  --output-dir results/r1/option_order/analysis_pplx
```

Tev1-4B:

```bash
python r1/analysis/analyze_option_order.py \
  --original results/si_lab_turkiye/predictions_turkiye_all_models.jsonl \
  --reversed results/r1/option_order/tev1_4b_reversed/predictions.jsonl \
  --output-dir results/r1/option_order/analysis_tev1_4b
```

### Escalate only if needed

Do not run full datasets automatically.

Expand the robustness experiment only if any of these occur:

- prediction flip rate > 5%
- absolute Macro-F1 change > 0.02
- model ranking changes

---

## 3. Paired Macro-F1 inference

This needs a final combined prediction file. Use your final frozen 9-model bundle when available.

Example:

```bash
python r1/analysis/paired_macro_f1.py \
  --predictions results/r1/final_9models/combined_predictions.jsonl \
  --output-dir results/r1/paired_macro_f1 \
  --bootstrap-samples 10000 \
  --permutation-samples 5000 \
  --seed 42
```

The script compares the observed Macro-F1 leader against every other model within each dataset and applies Holm correction within that dataset.

No model/API inference occurs.

---

## 4. Selective-prediction Macro-F1

The original evaluator already produced Brier, ECE, log loss, and calibration bins.

This script adds Macro-F1 at retained coverages:

```bash
python r1/analysis/selective_macro_f1.py \
  --predictions results/r1/final_9models/combined_predictions.jsonl \
  --output results/r1/calibration/selective_macro_f1.csv \
  --coverages 1.0 0.95 0.90 0.80 0.70 0.50
```

No model/API inference occurs.

---

## 5. What NOT to rerun

Do not rerun the entire 9-model benchmark.

Do not rerun:

- original PPLX full benchmark
- original Microsoft full benchmark
- original Jev full benchmark
- original local System-One benchmark
- calibration probabilities
- per-class metrics
- confusion matrices
- p50/p95 latency

Only the two R1 inference additions are new:

1. Qwen3.5-9B generative subset
2. reversed option-order subset

---

## 6. Outputs to keep for the response letter

```text
results/r1/
├── generative_qwen35_9b/
│   ├── predictions.jsonl
│   ├── summary.csv
│   └── comparison_with_nimble.csv
├── option_order/
│   ├── jev_reversed/
│   ├── pplx_reversed/
│   ├── tev1_4b_reversed/
│   └── analysis_*/
├── paired_macro_f1/
│   ├── paired_macro_f1.csv
│   └── metadata.json
└── calibration/
    └── selective_macro_f1.csv
```

Commit these together with an R1 experiment manifest after validating the results.
