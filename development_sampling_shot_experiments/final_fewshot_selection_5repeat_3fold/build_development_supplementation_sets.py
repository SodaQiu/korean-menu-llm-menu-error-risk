"""
韩国菜单分类研究：Development Set 定向补样与后续 few-shot 实验数据构建。

脚本作用：
1. 读取 fixed300_final_labels.xlsx 和 remaining4700_final_labels.xlsx。
2. 在代码内部把 스프류、빙과류、유제품류 合并为 소수류。
3. 按合并后的最终 category 统计 fixed 中低于 10 条的类别。
4. 只从 main 中同一最终 category 的样本里，用固定随机种子随机补样。
5. 被抽中的 main 样本移动到 development，保证 final development 和 final main 完全互斥。
6. final_development_set.xlsx 保持 fixed300 原始列名和列顺序。
7. final_main_analysis_set.xlsx 保持 remaining4700 原始列名和列顺序。
8. 所有 seed、sampled IDs、补样数量和检查结果只写入 supplementation_audit.xlsx。
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ===== 路径设置：用统一根目录精简输入/输出路径 =====
PROJECT_DIR = Path(__file__).resolve().parents[2]
COMPLETED_FORM_DIR = PROJECT_DIR / "new_exam" / "goldset_5000_split" / "Completed form"
WORK_DIR = PROJECT_DIR / "development_sampling_shot_experiments"

DEFAULT_FIXED_FILE = COMPLETED_FORM_DIR / "fixed300_final_labels.xlsx"
DEFAULT_MAIN_FILE = COMPLETED_FORM_DIR / "remaining4700_final_labels.xlsx"
DEFAULT_OUTPUT_DIR = WORK_DIR / "outputs"


# ===== 列名设置 =====
FIXED_CATEGORY_COL = "gold_main_category_final"
MAIN_CATEGORY_COL = "final_main_category"
PREFERRED_ID_COL = "sample_row_id"

# main 样本被移动到 development 文件时，需要临时转换成 fixed300 的列结构。
# 这个映射只用于 final_development_set.xlsx 中追加的 main 行，不改变 final_main_analysis_set.xlsx 的原始列名。
MAIN_TO_FIXED_COLUMN_MAP = {
    "gold_main_category-v1": "gold_main_category_01",
    "gold_main_category-v2": "gold_main_category_02",
    "final_main_category": "gold_main_category_final",
}


# ===== 教授确认的 category 合并规则 =====
CATEGORY_MERGE_MAP = {
    "스프류": "소수류",
    "빙과류": "소수류",
    "유제품류": "소수류",
}


# ===== 实验参数 =====
TARGET_N_PER_CATEGORY = 10
RANDOM_SEED = 42
EXPECTED_TOTAL_N = 5000
EXPECTED_FINAL_CATEGORY_N = 24


def read_single_sheet_excel(path: Path) -> pd.DataFrame:
    """读取 Excel 的第一个 sheet。"""
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    return pd.read_excel(path, sheet_name=0)


def ensure_required_columns(df: pd.DataFrame, required_cols: Iterable[str], label: str) -> None:
    """检查输入文件是否包含必要字段。"""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def normalize_category_for_matching(value: object) -> object:
    """只用于内部匹配的 category 规范化，不直接写入最终实验文件。"""
    if pd.isna(value):
        return value
    normalized = unicodedata.normalize("NFC", str(value).strip())
    return CATEGORY_MERGE_MAP.get(normalized, normalized)


def apply_explicit_category_merge_to_output(df: pd.DataFrame, category_col: str) -> pd.DataFrame:
    """最终输出只对教授确认的三类做明确替换，不改其他 category 字符串。"""
    df = df.copy()
    df[category_col] = df[category_col].replace(CATEGORY_MERGE_MAP)
    return df


def validate_unique_sample_row_id(fixed_df: pd.DataFrame, main_df: pd.DataFrame) -> None:
    """强制使用唯一 sample_row_id；如果不存在或不唯一，直接报错。"""
    ensure_required_columns(fixed_df, [PREFERRED_ID_COL], "fixed file")
    ensure_required_columns(main_df, [PREFERRED_ID_COL], "main file")
    combined_ids = pd.concat([fixed_df[PREFERRED_ID_COL], main_df[PREFERRED_ID_COL]], ignore_index=True)
    if combined_ids.isna().any():
        raise ValueError("sample_row_id contains missing values.")
    if combined_ids.nunique(dropna=False) != len(combined_ids):
        raise ValueError("sample_row_id is not unique across fixed and main files.")


def print_original_overlap_check(fixed_df: pd.DataFrame, main_df: pd.DataFrame) -> None:
    """在控制台打印原始 fixed300 和 remaining4700 是否存在 sample_row_id 重叠。"""
    fixed_ids = set(fixed_df[PREFERRED_ID_COL])
    main_ids = set(main_df[PREFERRED_ID_COL])
    overlap_ids = sorted(fixed_ids.intersection(main_ids))

    print("Original fixed/main overlap check:")
    print(f"  fixed rows: {len(fixed_df)}")
    print(f"  main rows: {len(main_df)}")
    print(f"  overlapping sample_row_id count: {len(overlap_ids)}")
    if overlap_ids:
        print(f"  overlapping sample_row_id examples: {overlap_ids[:20]}")
    else:
        print("  result: PASS, no overlap found.")


def make_main_rows_for_development(main_rows: pd.DataFrame, fixed_columns: list[str]) -> pd.DataFrame:
    """
    将被抽中的 main 行转换为 fixed300 的列结构，用于追加到 final_development_set.xlsx。

    注意：这一步只影响 development 输出文件中追加行的列名和列顺序；
    final_main_analysis_set.xlsx 仍保留 remaining4700 文件自己的原始列结构。
    """
    dev_rows = main_rows.rename(columns=MAIN_TO_FIXED_COLUMN_MAP).copy()
    missing_after_mapping = [col for col in fixed_columns if col not in dev_rows.columns]
    if missing_after_mapping:
        raise ValueError(f"Sampled main rows cannot be aligned to fixed columns: {missing_after_mapping}")
    return dev_rows[fixed_columns]


def make_value_signature(df: pd.DataFrame, id_col: str, ignore_cols: set[str]) -> pd.DataFrame:
    """生成非 category 字段签名，用于检查补样过程没有改动其他变量值。"""
    check_cols = [col for col in df.columns if col not in ignore_cols]
    return df[[id_col] + [col for col in check_cols if col != id_col]].sort_values(id_col).reset_index(drop=True)


def assert_same_non_category_values(
    original_df: pd.DataFrame,
    final_df: pd.DataFrame,
    id_col: str,
    category_cols: set[str],
) -> None:
    """检查除 category 合并外，其他变量值是否保持不变。"""
    original_sig = make_value_signature(original_df, id_col, category_cols)
    final_sig = make_value_signature(final_df, id_col, category_cols)

    if list(original_sig.columns) != list(final_sig.columns):
        raise RuntimeError("Non-category value check failed because compared columns differ.")

    original_sig = original_sig.astype("object").where(pd.notna(original_sig), None)
    final_sig = final_sig.astype("object").where(pd.notna(final_sig), None)

    if not original_sig.equals(final_sig):
        raise RuntimeError("Non-category values changed unexpectedly.")


def assert_output_columns(
    final_development: pd.DataFrame,
    final_main: pd.DataFrame,
    fixed_columns: list[str],
    main_columns: list[str],
) -> None:
    """检查两个最终实验文件分别保持各自原始列名和列顺序。"""
    if list(final_development.columns) != fixed_columns:
        raise RuntimeError("Development output columns do not match the original fixed file columns.")
    if list(final_main.columns) != main_columns:
        raise RuntimeError("Main output columns do not match the original main file columns.")


def build_sets(
    fixed_df_raw: pd.DataFrame,
    main_df_raw: pd.DataFrame,
    target_n: int = TARGET_N_PER_CATEGORY,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行类别定向补样，返回 final development、final main 和 audit。"""
    ensure_required_columns(fixed_df_raw, [FIXED_CATEGORY_COL], "fixed file")
    ensure_required_columns(main_df_raw, [MAIN_CATEGORY_COL], "main file")
    validate_unique_sample_row_id(fixed_df_raw, main_df_raw)

    fixed_columns = list(fixed_df_raw.columns)
    main_columns = list(main_df_raw.columns)
    id_col = PREFERRED_ID_COL

    fixed_original_for_check = fixed_df_raw[fixed_columns].copy()
    main_original_for_check = main_df_raw[main_columns].copy()

    # 最终输出只对教授确认的三类做明确合并；其他 category 字符串保持原样。
    fixed_merged = apply_explicit_category_merge_to_output(fixed_original_for_check, FIXED_CATEGORY_COL)
    main_merged = apply_explicit_category_merge_to_output(main_original_for_check, MAIN_CATEGORY_COL)

    # 内部匹配可做 normalize，避免隐藏空格或 Unicode 组合差异影响同类抽样。
    fixed_category_for_sampling = fixed_merged[FIXED_CATEGORY_COL].map(normalize_category_for_matching)
    main_category_for_sampling = main_merged[MAIN_CATEGORY_COL].map(normalize_category_for_matching)

    final_categories = sorted(
        set(fixed_category_for_sampling.dropna().tolist())
        | set(main_category_for_sampling.dropna().tolist())
    )
    if len(final_categories) != EXPECTED_FINAL_CATEGORY_N:
        raise RuntimeError(
            f"Expected {EXPECTED_FINAL_CATEGORY_N} final categories after merging, "
            f"but found {len(final_categories)}."
        )

    rng = np.random.default_rng(seed)
    sampled_ids: list[object] = []
    audit_rows: list[dict[str, object]] = []

    fixed_counts = fixed_category_for_sampling.value_counts(dropna=False)
    main_counts = main_category_for_sampling.value_counts(dropna=False)

    for category in final_categories:
        original_fixed_n = int(fixed_counts.get(category, 0))
        original_main_n = int(main_counts.get(category, 0))
        needed_n = max(0, target_n - original_fixed_n)
        sampled_n = min(needed_n, original_main_n)

        category_sampled_ids: list[object] = []
        warning = ""
        if sampled_n < needed_n:
            warning = "WARNING: main has fewer same-category samples than needed_n"

        if sampled_n > 0:
            # 关键规则：只在 main 中同一最终 category 的样本池内抽样。
            same_category_pool = main_merged.loc[main_category_for_sampling == category, id_col].to_numpy()
            category_sampled_ids = rng.choice(
                same_category_pool,
                size=sampled_n,
                replace=False,
            ).tolist()
            sampled_ids.extend(category_sampled_ids)

        audit_rows.append(
            {
                "category": category,
                "original_fixed_n": original_fixed_n,
                "original_main_n": original_main_n,
                "target_n": target_n,
                "needed_n": needed_n,
                "sampled_n": sampled_n,
                "final_dev_n": original_fixed_n + sampled_n,
                "remaining_main_n": original_main_n - sampled_n,
                "random_seed": seed,
                "sampled_row_ids": ";".join(map(str, category_sampled_ids)),
                "overlap_check": "pending",
                "total_count_check": "pending",
                "warning": warning,
            }
        )

    if len(sampled_ids) != len(set(sampled_ids)):
        raise RuntimeError("The same sample was selected more than once.")

    sampled_id_set = set(sampled_ids)
    sampled_main_rows = main_merged[main_merged[id_col].isin(sampled_id_set)].copy()
    remaining_main_rows = main_merged[~main_merged[id_col].isin(sampled_id_set)].copy()

    sampled_rows_for_development = make_main_rows_for_development(sampled_main_rows, fixed_columns)
    final_development = pd.concat([fixed_merged, sampled_rows_for_development], ignore_index=True)
    final_main = remaining_main_rows[main_columns].copy()

    dev_ids = set(final_development[id_col])
    main_ids = set(final_main[id_col])
    overlap_ok = len(dev_ids.intersection(main_ids)) == 0
    total_ok = len(final_development) + len(final_main) == EXPECTED_TOTAL_N

    if not overlap_ok:
        raise RuntimeError("Final development and main analysis sets overlap.")
    if not total_ok:
        raise RuntimeError(
            f"Total count changed: dev={len(final_development)}, main={len(final_main)}"
        )

    # 检查 fixed 非 category 字段没有被修改。
    assert_same_non_category_values(
        original_df=fixed_original_for_check,
        final_df=final_development[final_development[id_col].isin(set(fixed_original_for_check[id_col]))],
        id_col=id_col,
        category_cols={FIXED_CATEGORY_COL},
    )

    # 检查 main 非 category 字段没有被修改；这里包含 remaining 和 moved 两部分。
    final_main_as_original_schema = pd.concat(
        [
            final_main,
            sampled_main_rows[main_columns],
        ],
        ignore_index=True,
    )
    assert_same_non_category_values(
        original_df=main_original_for_check,
        final_df=final_main_as_original_schema,
        id_col=id_col,
        category_cols={MAIN_CATEGORY_COL},
    )

    audit = pd.DataFrame(audit_rows)
    audit["overlap_check"] = "PASS" if overlap_ok else "FAIL"
    audit["total_count_check"] = "PASS" if total_ok else "FAIL"
    audit["final_category_count"] = len(final_categories)

    final_development = final_development[fixed_columns]
    final_main = final_main[main_columns]
    assert_output_columns(final_development, final_main, fixed_columns, main_columns)

    return final_development, final_main, audit


def write_outputs(
    final_development: pd.DataFrame,
    final_main: pd.DataFrame,
    audit: pd.DataFrame,
    output_dir: Path,
) -> None:
    """保存两个纯实验数据文件和一个单独审计文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    final_development.to_excel(
        output_dir / "final_development_set.xlsx",
        index=False,
        sheet_name="data",
    )
    final_main.to_excel(
        output_dir / "final_main_analysis_set.xlsx",
        index=False,
        sheet_name="data",
    )
    audit.to_excel(
        output_dir / "supplementation_audit.xlsx",
        index=False,
        sheet_name="supplementation_audit",
    )


def main() -> None:
    fixed_df = read_single_sheet_excel(DEFAULT_FIXED_FILE)
    main_df = read_single_sheet_excel(DEFAULT_MAIN_FILE)

    validate_unique_sample_row_id(fixed_df, main_df)
    print_original_overlap_check(fixed_df, main_df)

    final_development, final_main, audit = build_sets(fixed_df_raw=fixed_df, main_df_raw=main_df)
    write_outputs(final_development, final_main, audit, DEFAULT_OUTPUT_DIR)

    print("Finished development supplementation.")
    print(f"final_development_set.xlsx rows: {len(final_development)}")
    print(f"final_main_analysis_set.xlsx rows: {len(final_main)}")
    print(f"Total rows: {len(final_development) + len(final_main)}")
    print(f"Final category count: {int(audit['final_category_count'].iloc[0])}")
    print(f"Output directory: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
