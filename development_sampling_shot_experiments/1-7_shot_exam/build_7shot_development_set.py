"""
韩国菜单分类：7-shot sensitivity analysis 的 development set 补样脚本。

脚本作用：
1. 只基于当前已经构建好的 final_development_set.xlsx 和 final_main_analysis_set.xlsx。
2. 为了 Gemini 7-shot sensitivity analysis，把 development 中低于 12 条的类别补到最多 12 条。
3. 补样只从 main analysis set 中相同最终类别内随机抽取。
4. 抽样使用 fixed seed，保证可复现。
5. 不设置 main analysis set 最低保留量；如果 main 同类样本不足 needed_n，则能补多少补多少。
6. 被补入 development 的样本从 sensitivity main set 中删除，保证两个集合完全互斥。
7. 输出实验数据文件不新增任何辅助列，列名和列顺序保持原文件一致。
8. 抽样、审计和检查信息只写入 supplementation_audit_7shot.xlsx。

注意：
- 这个脚本生成的是 7-shot sensitivity analysis 专用数据。
- 不会覆盖原始 outputs/final_development_set.xlsx 和 outputs/final_main_analysis_set.xlsx。
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ===== 路径设置 =====
PROJECT_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = PROJECT_DIR / "development_sampling_shot_experiments"
INPUT_DIR = WORK_DIR / "outputs"
OUTPUT_DIR = WORK_DIR / "1-7_shot_exam" / "outputs"

DEV_INPUT_FILE = INPUT_DIR / "final_development_set.xlsx"
MAIN_INPUT_FILE = INPUT_DIR / "final_main_analysis_set.xlsx"

DEV_OUTPUT_FILE = OUTPUT_DIR / "final_development_set_7shot_sensitivity.xlsx"
MAIN_OUTPUT_FILE = OUTPUT_DIR / "final_main_analysis_set_7shot_sensitivity.xlsx"
AUDIT_OUTPUT_FILE = OUTPUT_DIR / "supplementation_audit_7shot.xlsx"


# ===== 列名设置 =====
ROW_ID_COL = "sample_row_id"
DEV_CATEGORY_COL = "gold_main_category_final"
MAIN_CATEGORY_COL = "final_main_category"


# ===== 补样规则 =====
TARGET_N_PER_CATEGORY = 12
RANDOM_SEED = 42
EXPECTED_INITIAL_TOTAL_N = 5000
EXPECTED_FINAL_CATEGORY_N = 24
N_FOLDS = 3
TARGET_SHOT = 7


def normalize_category(value: Any) -> Any:
    # 中文说明：只用于内部匹配，避免隐藏空格或 Unicode 组合差异影响类别比较。
    if pd.isna(value):
        return value
    return unicodedata.normalize("NFC", str(value).strip())


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 中文说明：读取当前 final development 和 final main；不读取原始 fixed300/remaining4700。
    if not DEV_INPUT_FILE.exists():
        raise FileNotFoundError(f"Development file not found: {DEV_INPUT_FILE}")
    if not MAIN_INPUT_FILE.exists():
        raise FileNotFoundError(f"Main file not found: {MAIN_INPUT_FILE}")

    dev = pd.read_excel(DEV_INPUT_FILE, sheet_name=0)
    main = pd.read_excel(MAIN_INPUT_FILE, sheet_name=0)
    return dev, main


def validate_inputs(dev: pd.DataFrame, main: pd.DataFrame) -> list[str]:
    # 中文说明：检查必要列、唯一 ID、互斥关系、总样本数和 24 类类别体系。
    for name, df, category_col in [
        ("development", dev, DEV_CATEGORY_COL),
        ("main", main, MAIN_CATEGORY_COL),
    ]:
        missing = [col for col in [ROW_ID_COL, category_col] if col not in df.columns]
        if missing:
            raise RuntimeError(f"{name} file missing columns: {missing}")
        if df[ROW_ID_COL].isna().any():
            raise RuntimeError(f"{name} has missing {ROW_ID_COL}.")
        if df[ROW_ID_COL].duplicated().any():
            raise RuntimeError(f"{name} has duplicated {ROW_ID_COL}.")
        if df[category_col].isna().any():
            raise RuntimeError(f"{name} has missing category values.")

    dev_ids = set(dev[ROW_ID_COL])
    main_ids = set(main[ROW_ID_COL])
    if dev_ids.intersection(main_ids):
        raise RuntimeError("Input development and main sets overlap.")
    if len(dev) + len(main) != EXPECTED_INITIAL_TOTAL_N:
        raise RuntimeError(f"Input total N is not {EXPECTED_INITIAL_TOTAL_N}.")

    dev_categories = set(dev[DEV_CATEGORY_COL].map(normalize_category))
    main_categories = set(main[MAIN_CATEGORY_COL].map(normalize_category))
    labels = sorted(dev_categories | main_categories)
    if len(labels) != EXPECTED_FINAL_CATEGORY_N:
        raise RuntimeError(f"Expected {EXPECTED_FINAL_CATEGORY_N} categories, found {len(labels)}.")

    return labels


def min_candidate_count_under_threefold(class_n: int) -> int:
    # 中文说明：3-fold 中最大 validation fold 大约为 ceil(n/3)，最小 candidate = n - ceil(n/3)。
    return class_n - math.ceil(class_n / N_FOLDS)


def supports_target_shot(class_n: int) -> bool:
    # 中文说明：判断某类别样本数在 3-fold CV 下是否能支持 7-shot。
    return min_candidate_count_under_threefold(class_n) >= TARGET_SHOT


def make_value_signature(df: pd.DataFrame, id_col: str, ignore_cols: set[str]) -> pd.DataFrame:
    # 中文说明：生成非 category 字段签名，用于检查补样过程没有修改实验字段值。
    check_cols = [col for col in df.columns if col not in ignore_cols]
    return df[[id_col] + [col for col in check_cols if col != id_col]].sort_values(id_col).reset_index(drop=True)


def assert_same_non_category_values(
    original_df: pd.DataFrame,
    final_df: pd.DataFrame,
    id_col: str,
    category_cols: set[str],
) -> None:
    # 中文说明：除类别字段外，其他变量值必须保持不变。
    original_sig = make_value_signature(original_df, id_col, category_cols)
    final_sig = make_value_signature(final_df, id_col, category_cols)

    if list(original_sig.columns) != list(final_sig.columns):
        raise RuntimeError("Non-category value check failed because columns differ.")

    original_sig = original_sig.astype("object").where(pd.notna(original_sig), None)
    final_sig = final_sig.astype("object").where(pd.notna(final_sig), None)
    if not original_sig.equals(final_sig):
        raise RuntimeError("Non-category values changed unexpectedly.")


def build_7shot_sensitivity_sets(
    dev_raw: pd.DataFrame,
    main_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 中文说明：按 target=12 执行类别定向补样，不设置 main 最低保留量。
    labels = validate_inputs(dev_raw, main_raw)
    dev_columns = list(dev_raw.columns)
    main_columns = list(main_raw.columns)

    dev = dev_raw.copy()
    main = main_raw.copy()
    dev_category = dev[DEV_CATEGORY_COL].map(normalize_category)
    main_category = main[MAIN_CATEGORY_COL].map(normalize_category)

    rng = np.random.default_rng(RANDOM_SEED)
    sampled_ids: list[Any] = []
    audit_rows: list[dict[str, Any]] = []

    dev_counts = dev_category.value_counts()
    main_counts = main_category.value_counts()

    for category in labels:
        original_dev_n = int(dev_counts.get(category, 0))
        original_main_n = int(main_counts.get(category, 0))
        needed_n = max(0, TARGET_N_PER_CATEGORY - original_dev_n)
        sampled_n = min(needed_n, original_main_n)

        category_sampled_ids: list[Any] = []
        warning = ""
        if sampled_n < needed_n:
            warning = "WARNING: main has fewer same-category samples than needed_n"

        if sampled_n > 0:
            # 中文说明：关键规则，只能从 main 中同一最终类别内随机抽样，不允许跨类。
            same_category_pool = main.loc[main_category == category, ROW_ID_COL].to_numpy()
            category_sampled_ids = rng.choice(
                same_category_pool,
                size=sampled_n,
                replace=False,
            ).tolist()
            sampled_ids.extend(category_sampled_ids)

        final_dev_n = original_dev_n + sampled_n
        remaining_main_n = original_main_n - sampled_n
        audit_rows.append(
            {
                "category": category,
                "original_dev_n": original_dev_n,
                "original_main_n": original_main_n,
                "target_n": TARGET_N_PER_CATEGORY,
                "needed_n": needed_n,
                "sampled_n": sampled_n,
                "final_dev_n": final_dev_n,
                "remaining_main_n": remaining_main_n,
                "supports_7shot_3fold": supports_target_shot(final_dev_n),
                "min_candidate_under_3fold": min_candidate_count_under_threefold(final_dev_n),
                "random_seed": RANDOM_SEED,
                "sampled_row_ids": ";".join(map(str, category_sampled_ids)),
                "warning": warning,
            }
        )

    if len(sampled_ids) != len(set(sampled_ids)):
        raise RuntimeError("The same main sample was selected more than once.")

    sampled_id_set = set(sampled_ids)
    sampled_main_rows = main[main[ROW_ID_COL].isin(sampled_id_set)].copy()
    remaining_main = main[~main[ROW_ID_COL].isin(sampled_id_set)].copy()

    # 中文说明：main 行追加到 development 时，需要转为 development 的列结构。
    main_to_dev_column_map = {
        "gold_main_category-v1": "gold_main_category_01",
        "gold_main_category-v2": "gold_main_category_02",
        MAIN_CATEGORY_COL: DEV_CATEGORY_COL,
    }
    sampled_rows_for_dev = sampled_main_rows.rename(columns=main_to_dev_column_map)
    missing_dev_cols = [col for col in dev_columns if col not in sampled_rows_for_dev.columns]
    if missing_dev_cols:
        raise RuntimeError(f"Sampled main rows cannot align to development columns: {missing_dev_cols}")

    final_dev = pd.concat([dev, sampled_rows_for_dev[dev_columns]], ignore_index=True)
    final_main = remaining_main[main_columns].copy()

    unsupported_7shot: list[str] = []
    final_dev_counts = final_dev[DEV_CATEGORY_COL].map(normalize_category).value_counts()
    for category, category_n in final_dev_counts.items():
        min_candidate_n = min_candidate_count_under_threefold(int(category_n))
        if min_candidate_n < TARGET_SHOT:
            unsupported_7shot.append(
                f"{category} (final_dev_n={int(category_n)}, min_candidate_n={min_candidate_n})"
            )
    if unsupported_7shot:
        raise RuntimeError(
            "Final development set cannot support 7-shot under 3-fold CV for: "
            + "; ".join(unsupported_7shot)
        )

    dev_ids = set(final_dev[ROW_ID_COL])
    main_ids = set(final_main[ROW_ID_COL])
    overlap_n = len(dev_ids.intersection(main_ids))
    total_n = len(final_dev) + len(final_main)

    if overlap_n != 0:
        raise RuntimeError("Final development and main sets overlap.")
    if total_n != EXPECTED_INITIAL_TOTAL_N:
        raise RuntimeError(f"Total count changed: {total_n}")
    if list(final_dev.columns) != dev_columns:
        raise RuntimeError("Final development columns changed.")
    if list(final_main.columns) != main_columns:
        raise RuntimeError("Final main columns changed.")

    assert_same_non_category_values(
        original_df=dev_raw,
        final_df=final_dev[final_dev[ROW_ID_COL].isin(set(dev_raw[ROW_ID_COL]))],
        id_col=ROW_ID_COL,
        category_cols={DEV_CATEGORY_COL},
    )
    final_main_as_original_schema = pd.concat([final_main, sampled_main_rows[main_columns]], ignore_index=True)
    assert_same_non_category_values(
        original_df=main_raw,
        final_df=final_main_as_original_schema,
        id_col=ROW_ID_COL,
        category_cols={MAIN_CATEGORY_COL},
    )

    audit = pd.DataFrame(audit_rows)
    audit["overlap_check"] = "PASS" if overlap_n == 0 else "FAIL"
    audit["total_count_check"] = "PASS" if total_n == EXPECTED_INITIAL_TOTAL_N else "FAIL"
    audit["final_dev_total_n"] = len(final_dev)
    audit["final_main_total_n"] = len(final_main)
    audit["all_categories_support_7shot_3fold"] = bool(audit["supports_7shot_3fold"].all())

    return final_dev, final_main, audit


def write_outputs(final_dev: pd.DataFrame, final_main: pd.DataFrame, audit: pd.DataFrame) -> None:
    # 中文说明：保存 sensitivity 专用 development/main 和单独 audit，不覆盖原正式数据。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_dev.to_excel(DEV_OUTPUT_FILE, index=False, sheet_name="data")
    final_main.to_excel(MAIN_OUTPUT_FILE, index=False, sheet_name="data")
    audit.to_excel(AUDIT_OUTPUT_FILE, index=False, sheet_name="supplementation_audit_7shot")


def print_summary(final_dev: pd.DataFrame, final_main: pd.DataFrame, audit: pd.DataFrame) -> None:
    # 中文说明：控制台打印关键检查结果。
    print("7-shot sensitivity supplementation finished.")
    print(f"Target development n per category: {TARGET_N_PER_CATEGORY}")
    print("Main preservation minimum per category: not applied")
    print(f"Sampled rows moved from main to development: {int(audit['sampled_n'].sum())}")
    print(f"Final development rows: {len(final_dev)}")
    print(f"Final main rows: {len(final_main)}")
    print(f"Total rows: {len(final_dev) + len(final_main)}")
    print(f"Final categories: {final_dev[DEV_CATEGORY_COL].nunique()}")
    print(f"Minimum development class n: {int(final_dev[DEV_CATEGORY_COL].value_counts().min())}")
    print(f"Minimum main class n: {int(final_main[MAIN_CATEGORY_COL].value_counts().min())}")
    print(f"All categories support 7-shot under 3-fold: {bool(audit['all_categories_support_7shot_3fold'].iloc[0])}")
    print(f"Overlap check: {audit['overlap_check'].iloc[0]}")
    print(f"Total count check: {audit['total_count_check'].iloc[0]}")
    print(f"Output directory: {OUTPUT_DIR}")


def main() -> None:
    # 中文说明：主流程：读取、补样、保存、打印审计结果。
    dev, main = read_inputs()
    final_dev, final_main, audit = build_7shot_sensitivity_sets(dev, main)
    write_outputs(final_dev, final_main, audit)
    print_summary(final_dev, final_main, audit)


if __name__ == "__main__":
    main()
