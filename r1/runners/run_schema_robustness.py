#!/usr/bin/env python3
"""R1 prompt/label-description robustness runner.

Perturbs exactly one schema component while keeping:
- dataset instances fixed
- label names fixed
- label order fixed
- all other schema fields fixed

Variants:
  instruction_paraphrase
  criteria_paraphrase

The underlying execution path is reused from run_option_order.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_registry import question_for
import r1.runners.run_option_order as oo


INSTRUCTION_PARAPHRASES = {
    "sentiment_tr":
        "Bu metnin genel duygu tonu hangisidir?",

    "emotion_tr":
        "Bu metinde en belirgin şekilde ifade edilen tek duygu hangisidir?",
}


CRITERIA_PARAPHRASES = {
    "sentiment_tr": {
        "positive":
            "Metnin genel tonu olumludur; destek, memnuniyet veya hoş bir değerlendirme içerir.",

        "negative":
            "Metnin genel tonu olumsuzdur; eleştiri, hayal kırıklığı, öfke veya üzüntü içerir.",

        "neutral":
            "Metin ağırlıklı olarak bilgi verir ve açık biçimde olumlu ya da olumsuz bir tutum göstermez.",
    },

    "emotion_tr": {
        "iğrenme":
            "Tiksinme, iğrenme, yoğun hoşnutsuzluk veya uzak durma isteği ifade eder.",

        "korku":
            "Korkma, kaygı, endişe veya tehdit algısı ifade eder.",

        "minnet":
            "Şükran, teşekkür etme, minnettarlık veya takdir ifade eder.",

        "pişmanlık":
            "Yapılan ya da yapılmayan bir şey için pişmanlık, suçluluk veya keşke duygusu ifade eder.",

        "mutluluk":
            "Neşe, sevinç, mutluluk veya memnuniyet ifade eder.",

        "öfke":
            "Kızgınlık, öfke, sinirlilik veya hiddet ifade eder.",

        "şaşkınlık":
            "Beklenmedik bir duruma karşı şaşırma, hayret veya sürpriz ifade eder.",

        "üzüntü":
            "Üzüntü, keder, hayal kırıklığı veya umutsuzluk ifade eder.",
    },
}


def schema_for(dataset: str, variant: str):

    original = question_for(dataset)

    if dataset not in {
        "sentiment_tr",
        "emotion_tr",
    }:
        raise ValueError(
            f"This R1 robustness experiment is defined only "
            f"for sentiment_tr/emotion_tr; got {dataset}"
        )

    output = {}

    for answer_name, specification in original.items():

        spec = dict(specification)

        # Preserve original criteria insertion order.
        original_criteria = spec.get("criteria")

        if variant == "instruction_paraphrase":

            spec["instructions"] = (
                INSTRUCTION_PARAPHRASES[dataset]
            )

        elif variant == "criteria_paraphrase":

            if not isinstance(
                original_criteria,
                dict,
            ):
                raise ValueError(
                    f"No criteria dictionary for {dataset}"
                )

            replacements = (
                CRITERIA_PARAPHRASES[dataset]
            )

            if set(original_criteria) != set(replacements):
                raise ValueError(
                    f"Label mismatch in paraphrase definition "
                    f"for {dataset}"
                )

            # IMPORTANT:
            # preserve label names AND their original ordering.
            spec["criteria"] = {
                label: replacements[label]
                for label in original_criteria
            }

        else:
            raise ValueError(
                f"Unknown schema variant: {variant}"
            )

        output[answer_name] = spec

    return output


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--backend",
        choices=["ollama", "openrouter"],
        required=True,
    )

    p.add_argument(
        "--model",
        required=True,
    )

    p.add_argument(
        "--datasets",
        nargs="+",
        required=True,
    )

    p.add_argument(
        "--schema-variant",
        choices=[
            "instruction_paraphrase",
            "criteria_paraphrase",
        ],
        required=True,
    )

    p.add_argument(
        "--samples-per-class",
        type=int,
        default=250,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--concurrency",
        type=int,
        default=2,
    )

    p.add_argument(
        "--timeout",
        type=float,
        default=120.0,
    )

    p.add_argument(
        "--retries",
        type=int,
        default=3,
    )

    p.add_argument(
        "--retry-base-seconds",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--progress-every",
        type=int,
        default=100,
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:11435",
    )

    p.add_argument(
        "--ollama-base-url",
        default="http://127.0.0.1:11435",
    )

    p.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return p.parse_args()


async def run():

    args = parse_args()

    # run_option_order expects this argument name.
    args.option_order = args.schema_variant

    # Replace the schema transformer in the reused runner.
    oo.schema_for = schema_for

    rc = await oo.main_async(args)

    # Correct/generalize run metadata after completion.
    config_path = args.output / "run_config.json"

    if config_path.exists():

        config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        config["purpose"] = (
            "IEEE Access R1 prompt and label-description robustness"
        )

        config["robustness_dimension"] = (
            "instruction_wording"
            if args.schema_variant
            == "instruction_paraphrase"
            else "label_description_wording"
        )

        config["schema_variant"] = (
            args.schema_variant
        )

        config["label_order_changed"] = False
        config["label_names_changed"] = False

        config_path.write_text(
            json.dumps(
                config,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return rc


if __name__ == "__main__":
    raise SystemExit(
        asyncio.run(run())
    )
