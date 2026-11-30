"""
Prepare the fixed 500-item stratified stability sample.

The sample is drawn once from the full 4,574-item main evaluation set using
gold-category stratification and seed=42. Existing sample files are never
overwritten unless explicitly removed by the researcher.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from stability_common import OUTPUT_DIR, SAMPLE_FILE, STABILITY_SAMPLE_N, STABILITY_SAMPLE_SEED


ZERO_SHOT_DIR = OUTPUT_DIR.parent.parent
if str(ZERO_SHOT_DIR) not in sys.path:
    sys.path.insert(0, str(ZERO_SHOT_DIR))

import run_gpt_zero_shot_main_evaluation_gpt as base


def allocate_stratified_counts(df: pd.DataFrame, target_n: int) -> dict[str, int]:
    counts = df[base.GOLD_COL].value_counts().sort_index()
    if target_n < len(counts):
        raise RuntimeError(f"target_n={target_n} is smaller than the number of categories={len(counts)}.")

    raw = counts / counts.sum() * target_n
    allocated = np.floor(raw).astype(int).clip(lower=1)
    allocated = pd.concat([allocated, counts], axis=1).min(axis=1).astype(int)

    while allocated.sum() > target_n:
        candidates = allocated[allocated > 1]
        if candidates.empty:
            raise RuntimeError("Cannot reduce allocation while keeping at least one item per category.")
        label = (allocated[candidates.index] - raw[candidates.index]).sort_values(ascending=False).index[0]
        allocated[label] -= 1

    while allocated.sum() < target_n:
        candidates = allocated[allocated < counts]
        if candidates.empty:
            raise RuntimeError("Cannot reach target_n because all categories are fully allocated.")
        label = (raw[candidates.index] - allocated[candidates.index]).sort_values(ascending=False).index[0]
        allocated[label] += 1

    if (allocated < 1).any():
        raise RuntimeError("Allocation failed: each category must receive at least one item.")

    return allocated.astype(int).to_dict()


def make_sampling_distribution(main_df: pd.DataFrame, sampled_df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    main_counts = main_df[base.GOLD_COL].value_counts()
    sample_counts = sampled_df[base.GOLD_COL].value_counts()
    rows = []
    for label in labels:
        main_n = int(main_counts.get(label, 0))
        sample_n = int(sample_counts.get(label, 0))
        rows.append(
            {
                "category": label,
                "main_n": main_n,
                "main_ratio": main_n / len(main_df),
                "sample_n": sample_n,
                "sample_ratio": sample_n / len(sampled_df),
            }
        )
    rows.append(
        {
            "category": "TOTAL",
            "main_n": int(len(main_df)),
            "main_ratio": 1.0,
            "sample_n": int(len(sampled_df)),
            "sample_ratio": 1.0,
        }
    )
    return pd.DataFrame(rows)


def print_distribution(distribution: pd.DataFrame) -> None:
    print("\nStability sample category distribution:")
    print("category | main_n | main_ratio | sample_n | sample_ratio")
    print("-" * 72)
    for _, row in distribution.iterrows():
        print(
            f"{row['category']} | "
            f"{int(row['main_n'])} | "
            f"{row['main_ratio']:.4f} | "
            f"{int(row['sample_n'])} | "
            f"{row['sample_ratio']:.4f}"
        )


def main() -> None:
    if SAMPLE_FILE.exists():
        print(f"Existing sample file found; not overwriting: {SAMPLE_FILE}")
        sampled_df = pd.read_excel(SAMPLE_FILE, sheet_name="sampled_items")
        distribution = pd.read_excel(SAMPLE_FILE, sheet_name="sampling_distribution")
        print_distribution(distribution)
        return

    main_df = base.read_main_set()
    labels = base.validate_main_set(main_df)
    allocation = allocate_stratified_counts(main_df, STABILITY_SAMPLE_N)

    rng = np.random.default_rng(STABILITY_SAMPLE_SEED)
    sampled_parts = []
    for label, n in allocation.items():
        category_df = main_df[main_df[base.GOLD_COL] == label]
        random_state = int(rng.integers(0, 2**31 - 1))
        sampled_parts.append(category_df.sample(n=n, random_state=random_state))

    sampled_df = pd.concat(sampled_parts, ignore_index=True)
    sampled_df = sampled_df.sort_values(base.ROW_ID_COL).reset_index(drop=True)
    sampled_df = sampled_df[[base.ROW_ID_COL, base.MENU_NAME_COL, base.GOLD_COL]].copy()

    if len(sampled_df) != STABILITY_SAMPLE_N:
        raise RuntimeError(f"Expected {STABILITY_SAMPLE_N} sampled rows, found {len(sampled_df)}.")
    if sampled_df[base.ROW_ID_COL].duplicated().any():
        raise RuntimeError("Sampled rows contain duplicate sample_row_id values.")

    distribution = make_sampling_distribution(main_df, sampled_df, labels)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(SAMPLE_FILE, engine="openpyxl") as writer:
        sampled_df.to_excel(writer, index=False, sheet_name="sampled_items")
        distribution.to_excel(writer, index=False, sheet_name="sampling_distribution")

    print_distribution(distribution)
    print(f"\nStability sample saved to: {SAMPLE_FILE}")


if __name__ == "__main__":
    main()
