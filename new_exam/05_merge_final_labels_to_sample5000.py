"""Merge final gold labels back into the 5,000-row sampled dataset."""

from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
COMPLETED_DIR = SCRIPT_DIR / "goldset_5000_split" / "Completed form"

SAMPLE_FILE = SCRIPT_DIR / "sample_industry_quarter_5000.csv"
FIXED300_FILE = COMPLETED_DIR / "fixed300_final_labels.xlsx"
REMAINING4700_FILE = COMPLETED_DIR / "remaining4700_final_labels.xlsx"
OUTPUT_FILE = COMPLETED_DIR / "sample_industry_quarter_5000_with_final_labels.xlsx"

SAMPLE_ID_COLUMN = "sample_row_id"
FINAL_LABEL_COLUMN = "gold_main_category_final"


def clean_label(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_label_file(path, final_column):
    df = pd.read_excel(path)
    for column in [SAMPLE_ID_COLUMN, final_column]:
        if column not in df.columns:
            raise ValueError(f"{path} missing column: {column}")
    if df[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError(f"{path} has duplicated sample_row_id values.")

    labels = df[[SAMPLE_ID_COLUMN, final_column]].copy()
    labels[FINAL_LABEL_COLUMN] = labels[final_column].map(clean_label)
    labels = labels[[SAMPLE_ID_COLUMN, FINAL_LABEL_COLUMN]]
    if labels[FINAL_LABEL_COLUMN].eq("").any():
        blank_n = int(labels[FINAL_LABEL_COLUMN].eq("").sum())
        raise ValueError(f"{path} has {blank_n:,} blank final labels.")
    return labels


def main():
    sample = pd.read_csv(SAMPLE_FILE, encoding="utf-8-sig", low_memory=False)
    fixed300 = read_label_file(FIXED300_FILE, "gold_main_category_final")
    remaining4700 = read_label_file(REMAINING4700_FILE, "final_main_category")
    labels = pd.concat([fixed300, remaining4700], ignore_index=True)

    if sample[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError("Sample file has duplicated sample_row_id values.")
    if labels[SAMPLE_ID_COLUMN].duplicated().any():
        raise ValueError("Final label files have duplicated sample_row_id values.")

    sample_ids = set(sample[SAMPLE_ID_COLUMN].astype(int))
    label_ids = set(labels[SAMPLE_ID_COLUMN].astype(int))
    missing_ids = sorted(sample_ids - label_ids)
    extra_ids = sorted(label_ids - sample_ids)
    if missing_ids:
        raise ValueError(f"Missing final labels for sample_row_id: {missing_ids[:10]}")
    if extra_ids:
        raise ValueError(f"Final label files have extra sample_row_id: {extra_ids[:10]}")

    if FINAL_LABEL_COLUMN in sample.columns:
        sample = sample.drop(columns=[FINAL_LABEL_COLUMN])

    result = sample.merge(labels, on=SAMPLE_ID_COLUMN, how="left", validate="one_to_one")
    if result[FINAL_LABEL_COLUMN].map(clean_label).eq("").any():
        raise ValueError("Merged output still has blank final labels.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_excel(OUTPUT_FILE, index=False)

    print(f"Sample rows: {len(sample):,}")
    print(f"Final label rows: {len(labels):,}")
    print(f"Merged rows: {len(result):,}")
    print(f"Blank final labels: 0")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
