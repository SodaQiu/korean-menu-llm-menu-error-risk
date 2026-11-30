"""Reproduce the fixed 300 Gold Set and split the 5,000-row sample.

Outputs:
- fixed_test_300_annotation_sheet_storecap.xlsx
- remaining_4700_annotation_sheet_storecap.xlsx

The fixed 300 is generated in code with the same stratified store-capped
sampling logic used by 04_build_gold_set_stratified.py for batch 1. The previous
fixed-test workbook is used only as an optional verification target, never as
the source of the new output.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "sample_industry_quarter_5000.csv"
DEFAULT_EXPECTED_FIXED = (
    SCRIPT_DIR / "goldset_sample" / "fixed_test_300_annotation_sheet_storecap.xlsx"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "goldset_5000_split"

BATCH_SIZE = 300
STORE_CAP = 2
RANDOM_STATE = 42
TEST_BATCH = 1
STRATA_COLUMNS = ["industry_group", "quarter"]

ANNOTATION_SHEET_COLUMNS = [
    "gold_set_order",
    "sample_row_id",
    "menu_name",
    "description",
    "industry_group",
    "quarter",
    "brand_category",
    "store_name",
    "store_id",
    "price",
    "collect_date",
    "new_menu",
    "gold_main_category",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--store-cap", type=int, default=STORE_CAP)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--expected-fixed",
        type=Path,
        default=DEFAULT_EXPECTED_FIXED,
        help="Optional previous fixed-test workbook used only to verify IDs/order.",
    )
    return parser.parse_args()


def validate_input(df: pd.DataFrame, batch_size: int, store_cap: int) -> None:
    required = {"sample_row_id", "store_id", *STRATA_COLUMNS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if store_cap <= 0:
        raise ValueError("--store-cap must be positive.")
    if batch_size >= len(df):
        raise ValueError("--batch-size must be smaller than the input row count.")
    if df["sample_row_id"].isna().any():
        raise ValueError("sample_row_id contains missing values.")
    if df["sample_row_id"].duplicated().any():
        raise ValueError("sample_row_id must be unique.")
    if df[STRATA_COLUMNS].isna().any().any():
        raise ValueError(f"{STRATA_COLUMNS} cannot contain missing values.")
    if df["store_id"].isna().any():
        raise ValueError("store_id cannot contain missing values.")


def read_input_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def stratum_key(df: pd.DataFrame) -> pd.Series:
    return df[STRATA_COLUMNS].astype(str).agg("\x1f".join, axis=1)


def allocate_largest_remainder(capacities: pd.Series, target_n: int) -> pd.Series:
    """Allocate target_n proportionally without exceeding stratum capacity."""
    capacities = capacities[capacities > 0].astype(int).sort_index()
    if target_n > int(capacities.sum()):
        raise ValueError(
            f"Requested {target_n:,} rows, but only {int(capacities.sum()):,} "
            "eligible rows remain under the current store cap."
        )

    raw = capacities / capacities.sum() * target_n
    allocation = np.floor(raw).astype(int).clip(upper=capacities)
    while int(allocation.sum()) < target_n:
        eligible = allocation < capacities
        priorities = (raw - allocation).where(eligible, -np.inf)
        allocation.loc[priorities.idxmax()] += 1
    return allocation


def cumulative_batch_allocation(
    base_capacities: pd.Series,
    selected_stratum_counts: pd.Series,
    batch_size: int,
    batch_number: int,
) -> pd.Series:
    """Allocate the next batch from cumulative proportional targets."""
    target_cumulative = allocate_largest_remainder(
        base_capacities, batch_size * batch_number
    )
    selected = selected_stratum_counts.reindex(target_cumulative.index, fill_value=0)
    allocation = (target_cumulative - selected).clip(lower=0).astype(int)

    if int(allocation.sum()) > batch_size:
        excess = int(allocation.sum() - batch_size)
        while excess > 0:
            reducible = allocation > 0
            stratum = (allocation - target_cumulative).where(reducible, -np.inf).idxmax()
            allocation.loc[stratum] -= 1
            excess -= 1

    if int(allocation.sum()) < batch_size:
        shortfall = int(batch_size - allocation.sum())
        priorities = (target_cumulative - selected - allocation).sort_values(
            ascending=False
        )
        for stratum in priorities.index:
            if shortfall <= 0:
                break
            allocation.loc[stratum] += 1
            shortfall -= 1

    if int(allocation.sum()) != batch_size:
        raise RuntimeError(
            f"Batch {batch_number} allocation sums to {int(allocation.sum())}, "
            f"expected {batch_size}."
        )
    return allocation


def eligible_rows(
    df: pd.DataFrame,
    selected_ids: set[int],
    store_counts: dict[object, int],
    store_cap: int,
) -> pd.DataFrame:
    selected = df["sample_row_id"].isin(selected_ids)
    under_cap = df["store_id"].map(lambda store_id: store_counts[store_id] < store_cap)
    return df.loc[~selected & under_cap].copy()


def draw_rows_for_role(
    df: pd.DataFrame,
    target_n: int,
    annotation_batch: int,
    selected_ids: set[int],
    store_counts: dict[object, int],
    store_cap: int,
    random_state: int,
    allocation: pd.Series,
) -> pd.DataFrame:
    """Draw one annotation batch while preserving strata as closely as possible."""
    selected_parts = []
    selected_n = 0
    iteration = 0

    while selected_n < target_n:
        remaining_n = target_n - selected_n
        eligible = eligible_rows(df, selected_ids, store_counts, store_cap)
        if eligible.empty:
            raise ValueError(
                f"No eligible rows remain while sampling batch {annotation_batch}."
            )

        made_progress = False
        current_allocation = allocation.copy()
        if selected_n:
            already_drawn = (
                pd.concat(selected_parts, ignore_index=True)["_stratum_key"]
                .value_counts()
                .reindex(current_allocation.index, fill_value=0)
            )
            current_allocation = (current_allocation - already_drawn).clip(lower=0)
        if int(current_allocation.sum()) != remaining_n:
            current_allocation = allocate_largest_remainder(
                eligible["_stratum_key"].value_counts().sort_index(), remaining_n
            )

        for stratum_number, (key, n) in enumerate(current_allocation.items()):
            if n <= 0:
                continue
            group = eligible.loc[eligible["_stratum_key"].eq(key)]
            shuffled = group.sample(
                frac=1,
                random_state=random_state + iteration * 10_000 + stratum_number,
            )

            chosen_indices = []
            for index, row in shuffled.iterrows():
                store_id = row["store_id"]
                if store_counts[store_id] >= store_cap:
                    continue
                chosen_indices.append(index)
                store_counts[store_id] += 1
                selected_ids.add(int(row["sample_row_id"]))
                if len(chosen_indices) >= int(n):
                    break

            if chosen_indices:
                selected_parts.append(df.loc[chosen_indices])
                selected_n += len(chosen_indices)
                made_progress = True

        if not made_progress:
            raise RuntimeError(
                f"Unable to make sampling progress for batch {annotation_batch}."
            )
        iteration += 1

    sampled = (
        pd.concat(selected_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state + 999_999)
        .reset_index(drop=True)
    )
    if len(sampled) != target_n:
        raise RuntimeError(
            f"Batch {annotation_batch} sampled {len(sampled):,} rows, "
            f"expected {target_n:,}."
        )
    return sampled


def build_fixed_300(
    df: pd.DataFrame,
    batch_size: int,
    store_cap: int,
    random_state: int,
) -> pd.DataFrame:
    work = df.copy()
    work["_stratum_key"] = stratum_key(work)
    base_capacities = work["_stratum_key"].value_counts().sort_index()
    allocation = cumulative_batch_allocation(
        base_capacities=base_capacities,
        selected_stratum_counts=pd.Series(dtype="int64"),
        batch_size=batch_size,
        batch_number=TEST_BATCH,
    )
    fixed = draw_rows_for_role(
        df=work,
        target_n=batch_size,
        annotation_batch=TEST_BATCH,
        selected_ids=set(),
        store_counts=defaultdict(int),
        store_cap=store_cap,
        random_state=random_state + TEST_BATCH * 1_000,
        allocation=allocation,
    )
    return fixed


def add_annotation_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.drop(columns=["_stratum_key"], errors="ignore").copy()
    result["gold_main_category"] = ""
    result["gold_set_order"] = np.arange(1, len(result) + 1)

    for column in ANNOTATION_SHEET_COLUMNS:
        if column not in result.columns:
            result[column] = ""
    return result[ANNOTATION_SHEET_COLUMNS]


def write_annotation_workbook(df: pd.DataFrame, xlsx_path: Path) -> None:
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="annotation")
        worksheet = writer.book["annotation"]
        worksheet.freeze_panes = "A2"
        text_columns = {"sample_row_id", "store_id"}
        wide_columns = {"menu_name", "description", "store_name", "gold_main_category"}
        for column_cells in worksheet.columns:
            header = column_cells[0].value
            width = 14
            if header in wide_columns:
                width = 34
            elif header in text_columns:
                width = 18
            worksheet.column_dimensions[column_cells[0].column_letter].width = width
            if header in text_columns:
                for cell in column_cells[1:]:
                    cell.number_format = "@"


def verify_against_expected_fixed(
    fixed: pd.DataFrame,
    expected_fixed_path: Path,
) -> bool | None:
    if not expected_fixed_path.exists():
        return None

    expected = pd.read_excel(expected_fixed_path, dtype={"sample_row_id": "Int64"})
    expected_ids = expected["sample_row_id"].astype(int).tolist()
    actual_ids = fixed["sample_row_id"].astype(int).tolist()
    return actual_ids == expected_ids


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = read_input_file(args.input)
    validate_input(df, args.batch_size, args.store_cap)

    fixed = build_fixed_300(
        df=df,
        batch_size=args.batch_size,
        store_cap=args.store_cap,
        random_state=args.random_state,
    )
    fixed_ids = set(fixed["sample_row_id"].astype(int))
    remaining = df.loc[~df["sample_row_id"].astype(int).isin(fixed_ids)].reset_index(
        drop=True
    )

    if len(fixed) != args.batch_size:
        raise AssertionError(f"Fixed set has {len(fixed):,} rows; expected {args.batch_size:,}.")
    if len(remaining) != len(df) - args.batch_size:
        raise AssertionError("Remaining set row count is invalid.")
    if fixed["sample_row_id"].duplicated().any():
        raise AssertionError("Fixed set contains duplicate sample_row_id values.")
    if int(fixed["store_id"].value_counts().max()) > args.store_cap:
        raise AssertionError("At least one store exceeds the configured store cap.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixed_output = args.output_dir / f"fixed_test_{args.batch_size}_annotation_sheet_storecap.xlsx"
    remaining_output = (
        args.output_dir / f"remaining_{len(remaining)}_annotation_sheet_storecap.xlsx"
    )

    write_annotation_workbook(add_annotation_columns(fixed), fixed_output)
    write_annotation_workbook(add_annotation_columns(remaining), remaining_output)

    expected_match = verify_against_expected_fixed(fixed, args.expected_fixed)
    overlap_n = len(fixed_ids & set(remaining["sample_row_id"].astype(int)))

    print(f"Input rows: {len(df):,}")
    print(f"Fixed test rows: {len(fixed):,}")
    print(f"Remaining rows: {len(remaining):,}")
    print(f"Fixed/remaining overlap: {overlap_n:,}")
    print(f"Max selected rows per store in fixed test: {int(fixed['store_id'].value_counts().max())}")
    if expected_match is None:
        print(f"Expected fixed workbook not found, skipped verification: {args.expected_fixed}")
    else:
        print(f"Fixed IDs match previous workbook order: {expected_match}")
    print(f"Saved fixed test workbook: {fixed_output}")
    print(f"Saved remaining workbook: {remaining_output}")


if __name__ == "__main__":
    main()
