"""Output rows where the two annotators gave different labels."""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent / "goldset_5000_split"
OUTPUT_DIR = BASE_DIR / "Completed form"

FILES = [
    {
        "name": "fixed300",
        "input": BASE_DIR / "fixed_test_300_annotation_sheet_storecap.xlsx",
        "output": OUTPUT_DIR / "fixed300_disagreements.xlsx",
        "annotator_1_options": ["gold_main_category_01"],
        "annotator_2_options": ["gold_main_category_02", "gold_main_category_01.1"],
        "output_column_1": "gold_main_category-v1",
        "output_column_2": "gold_main_category-v2",
    },
    {
        "name": "remaining4700",
        "input": BASE_DIR / "remaining_4700_annotation_sheet_storecap.xlsx",
        "output": OUTPUT_DIR / "remaining4700_disagreements.xlsx",
        "annotator_1_options": ["gold_main_category-v1"],
        "annotator_2_options": ["gold_main_category-v2"],
        "output_column_1": "gold_main_category-v1",
        "output_column_2": "gold_main_category-v2",
    },
]


def clean_label(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def find_column(df, options):
    for column in options:
        if column in df.columns:
            return column
    raise ValueError(f"Missing column. Tried: {options}")


def calculate_cohens_kappa(label1, label2):
    observed_agreement = (label1 == label2).mean()
    expected_agreement = 0

    for category in sorted(set(label1) | set(label2)):
        expected_agreement += (label1 == category).mean() * (label2 == category).mean()

    if expected_agreement == 1:
        return 1 if observed_agreement == 1 else float("nan")
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)


def save_disagreements(config):
    df = pd.read_excel(config["input"])
    col1 = find_column(df, config["annotator_1_options"])
    col2 = find_column(df, config["annotator_2_options"])

    label1 = df[col1].map(clean_label)
    label2 = df[col2].map(clean_label)
    checked = label1.ne("") | label2.ne("")
    completed = label1.ne("") & label2.ne("")
    disagreements = df.loc[checked & label1.ne(label2)].copy()
    disagreements = disagreements.rename(
        columns={
            col1: config["output_column_1"],
            col2: config["output_column_2"],
        }
    )

    config["output"].parent.mkdir(parents=True, exist_ok=True)
    disagreements.to_excel(config["output"], index=False)

    kappa = calculate_cohens_kappa(label1[completed], label2[completed])

    print(config["name"])
    print(f"  rows: {len(df):,}")
    print(f"  checked rows: {int(checked.sum()):,}")
    print(f"  completed rows: {int(completed.sum()):,}")
    print(f"  disagreement rows: {len(disagreements):,}")
    print(f"  Cohen's kappa: {kappa:.4f}")
    print(f"  compared columns: {col1} / {col2}")
    print(f"  saved: {config['output']}")


def main():
    for config in FILES:
        save_disagreements(config)


if __name__ == "__main__":
    main()
