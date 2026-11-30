"""
Gemini fixed 5-shot repeated-run stability check.

Run 1 is read from the Gemini few-shot main evaluation results. Runs 2 and 3
call Gemini again on the fixed 500-item stability sample.
"""

from __future__ import annotations

import os
import sys

from stability_common import (
    OUTPUT_DIR,
    load_stability_sample,
    prepare_few_shot_base,
    run_stability,
    validate_sample_against_main,
    validate_stability_coverage,
)


FEW_SHOT_DIR = OUTPUT_DIR.parent.parent
if str(FEW_SHOT_DIR) not in sys.path:
    sys.path.insert(0, str(FEW_SHOT_DIR))

import run_gemini_few_shot_main_evaluation_gemini as few_base


RESULTS_FILE = OUTPUT_DIR / "gemini_few_shot_stability_results.xlsx"


def main() -> None:
    """运行 Gemini few-shot 稳定性检验。"""
    base, main_df, labels, _ = prepare_few_shot_base(few_base)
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
