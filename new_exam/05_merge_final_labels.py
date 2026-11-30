"""Merge final disagreement labels back into the full 300 and 4700 sheets."""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent / "goldset_5000_split"
COMPLETED_DIR = BASE_DIR / "Completed form"

TASKS = [
    {
        "name": "fixed300",
        "main_file": BASE_DIR / "fixed_test_300_annotation_sheet_storecap.xlsx",
        "disagreement_file": COMPLETED_DIR / "fixed300_disagreements.xlsx",
        "output_file": COMPLETED_DIR / "fixed300_final_labels.xlsx",
        "annotator_1": "gold_main_category_01",
        "annotator_2": "gold_main_category_02",
        "final_column": "gold_main_category_final",
    },
    {
        "name": "remaining4700",
        "main_file": BASE_DIR / "remaining_4700_annotation_sheet_storecap.xlsx",
        "disagreement_file": COMPLETED_DIR / "remaining4700_disagreements.xlsx",
        "output_file": COMPLETED_DIR / "remaining4700_final_labels.xlsx",
        "annotator_1": "gold_main_category-v1",
        "annotator_2": "gold_main_category-v2",
        "final_column": "final_main_category",
    },
]

SAMPLE_ID_COLUMN = "sample_row_id"


def clean_label(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def merge_final_labels(task):
    main_df = pd.read_excel(task["main_file"])
    disagreement_df = pd.read_excel(task["disagreement_file"])

    for column in [SAMPLE_ID_COLUMN, task["annotator_1"], task["annotator_2"]]:
        if column not in main_df.columns:
            raise ValueError(f"{task['main_file']} missing column: {column}")
    for column in [SAMPLE_ID_COLUMN, task["final_column"]]:
        if column not in disagreement_df.columns:
            raise ValueError(f"{task['disagreement_file']} missing column: {column}")

    if main_df[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError(f"{task['name']} main file has duplicated sample_row_id.")
    if disagreement_df[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError(f"{task['name']} disagreement file has duplicated sample_row_id.")

    label1 = main_df[task["annotator_1"]].map(clean_label)
    label2 = main_df[task["annotator_2"]].map(clean_label)
    disagreement_mask = label1.ne(label2)
    disagreement_ids = set(main_df.loc[disagreement_mask, SAMPLE_ID_COLUMN].astype(int))

    final_labels = disagreement_df[task["final_column"]].map(clean_label)
    if final_labels.eq("").any():
        blank_n = int(final_labels.eq("").sum())
        raise ValueError(f"{task['name']} has {blank_n:,} blank final labels.")

    final_map = dict(
        zip(
            disagreement_df[SAMPLE_ID_COLUMN].astype(int),
            final_labels,
            strict=True,
        )
    )

    missing_ids = sorted(disagreement_ids - set(final_map))
    extra_ids = sorted(set(final_map) - disagreement_ids)
    if missing_ids:
        raise ValueError(f"{task['name']} missing disagreement IDs: {missing_ids[:10]}")
    if extra_ids:
        raise ValueError(f"{task['name']} has extra disagreement IDs: {extra_ids[:10]}")

    result = main_df.copy()
    result[task["final_column"]] = label1
    result.loc[disagreement_mask, task["final_column"]] = (
        result.loc[disagreement_mask, SAMPLE_ID_COLUMN].astype(int).map(final_map)
    )

    task["output_file"].parent.mkdir(parents=True, exist_ok=True)
    result.to_excel(task["output_file"], index=False)

    print(task["name"])
    print(f"  rows: {len(result):,}")
    print(f"  agreement rows filled from annotator 1: {int((~disagreement_mask).sum()):,}")
    print(f"  disagreement rows filled from final labels: {int(disagreement_mask.sum()):,}")
    print(f"  blank final labels: {int(result[task['final_column']].map(clean_label).eq('').sum()):,}")
    print(f"  saved: {task['output_file']}")


def main():
    for task in TASKS:
        merge_final_labels(task)


if __name__ == "__main__":
    main()
