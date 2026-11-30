"""
Gemini zero-shot repeated-run stability check.

Reads the fixed stability_sample_500.xlsx, uses Gemini main-evaluation
predictions as Run 1, and performs Runs 2 and 3 with the same prompt, model
parameters, and structured output logic as the Gemini main-evaluation script.
"""

from __future__ import annotations

import os
import sys

from stability_common import (
    OUTPUT_DIR,
    load_stability_sample,
    run_stability,
    validate_sample_against_main,
    validate_stability_coverage,
)


ZERO_SHOT_DIR = OUTPUT_DIR.parent.parent
if str(ZERO_SHOT_DIR) not in sys.path:
    sys.path.insert(0, str(ZERO_SHOT_DIR))

import run_gemini_zero_shot_main_evaluation_gemini as base


RESULTS_FILE = OUTPUT_DIR / "gemini_zero_shot_stability_results.xlsx"


def main() -> None:
    main_df = base.read_main_set()
    labels = base.validate_main_set(main_df)
    sampled_df = load_stability_sample(base)
    validate_sample_against_main(sampled_df, main_df, base)

    model = os.environ.get("GEMINI_MODEL", base.DEFAULT_GEMINI_MODEL)
    client = base.genai.Client(api_key=base.read_gemini_api_key())
    predictions = run_stability(
        base=base,
        model_label="Gemini",
        model=model,
        client=client,
        sampled_df=sampled_df,
        labels=labels,
        results_file=RESULTS_FILE,
    )
    validate_stability_coverage(predictions, sample_n=len(sampled_df))
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
