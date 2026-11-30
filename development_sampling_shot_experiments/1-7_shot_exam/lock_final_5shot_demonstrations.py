"""
韩国菜单分类：最终 main evaluation 用 5-shot demonstration 固定脚本。

脚本作用：
1. 只读取 7-shot sensitivity 后的 development pool：
   final_development_set_7shot_sensitivity.xlsx, N = 426。
2. 同时读取对应的 common held-out main set：
   final_main_analysis_set_7shot_sensitivity.xlsx, N = 4,574，只用于 overlap 检查。
3. 从 development pool 中按最终 category 每类随机抽取 5 条 demonstration。
4. 抽样使用固定随机种子，保证论文复现性。
5. 不使用模型预测结果、菜单难度、error pattern 或人工判断选择 demonstration。
6. 输出 locked_5shot_demonstrations.xlsx，记录最终 main evaluation 要使用的 24 x 5 = 120 条示例。
7. 输出 locked_5shot_demonstration_config.json，记录 seed、输入文件、抽样规则和检查结果。

重要说明：
- 本脚本不调用任何 LLM。
- 本脚本不修改 development 或 main 原始实验数据文件。
- 最终 main evaluation 应使用 common held-out main set N = 4,574。
"""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ===== 路径设置 =====
PROJECT_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = PROJECT_DIR / "development_sampling_shot_experiments" / "1-7_shot_exam"
INPUT_DIR = WORK_DIR / "outputs"
OUTPUT_DIR = INPUT_DIR / "final_main_evaluation_demo_lock"

DEV_INPUT_FILE = INPUT_DIR / "final_development_set_7shot_sensitivity.xlsx"
MAIN_INPUT_FILE = INPUT_DIR / "final_main_analysis_set_7shot_sensitivity.xlsx"

LOCKED_DEMO_FILE = OUTPUT_DIR / "locked_5shot_demonstrations.xlsx"
CONFIG_FILE = OUTPUT_DIR / "locked_5shot_demonstration_config.json"


# ===== 列名设置 =====
ROW_ID_COL = "sample_row_id"
DEV_CATEGORY_COL = "gold_main_category_final"
MAIN_CATEGORY_COL = "final_main_category"
MENU_NAME_COL = "menu_name"
DESCRIPTION_COL = "description"


# ===== 固定抽样参数 =====
EXPECTED_DEV_N = 426
EXPECTED_MAIN_N = 4574
EXPECTED_CATEGORY_N = 24
SHOT_PER_CLASS = 5
DEMO_RANDOM_SEED = 42


OUTPUT_COLUMNS = [
    "category",
    "demo_rank",
    "sample_row_id",
    "menu_name",
    "description",
    "gold_label",
    "demo_random_seed",
    "source_pool",
]


def normalize_text(value: Any) -> str:
    """中文说明：统一文本格式，只做 Unicode normalization 和首尾空格清理。"""
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """中文说明：读取 sensitivity development pool 和 common held-out main set。"""
    if not DEV_INPUT_FILE.exists():
        raise FileNotFoundError(f"Development input file not found: {DEV_INPUT_FILE}")
    if not MAIN_INPUT_FILE.exists():
        raise FileNotFoundError(f"Main input file not found: {MAIN_INPUT_FILE}")

    dev = pd.read_excel(DEV_INPUT_FILE, sheet_name=0)
    main = pd.read_excel(MAIN_INPUT_FILE, sheet_name=0)
    return dev, main


def validate_inputs(dev: pd.DataFrame, main: pd.DataFrame) -> list[str]:
    """中文说明：检查 N、类别数、ID 唯一性，以及 development/main 是否完全互斥。"""
    dev_required = [ROW_ID_COL, DEV_CATEGORY_COL, MENU_NAME_COL, DESCRIPTION_COL]
    main_required = [ROW_ID_COL, MAIN_CATEGORY_COL]

    missing_dev = [col for col in dev_required if col not in dev.columns]
    missing_main = [col for col in main_required if col not in main.columns]
    if missing_dev:
        raise RuntimeError(f"Development file missing columns: {missing_dev}")
    if missing_main:
        raise RuntimeError(f"Main file missing columns: {missing_main}")

    if len(dev) != EXPECTED_DEV_N:
        raise RuntimeError(f"Expected development N={EXPECTED_DEV_N}, found {len(dev)}")
    if len(main) != EXPECTED_MAIN_N:
        raise RuntimeError(f"Expected main N={EXPECTED_MAIN_N}, found {len(main)}")

    if dev[ROW_ID_COL].isna().any() or main[ROW_ID_COL].isna().any():
        raise RuntimeError(f"{ROW_ID_COL} contains missing values.")
    if dev[ROW_ID_COL].duplicated().any():
        raise RuntimeError("Development sample_row_id is not unique.")
    if main[ROW_ID_COL].duplicated().any():
        raise RuntimeError("Main sample_row_id is not unique.")

    dev_normalized_category = dev[DEV_CATEGORY_COL].map(normalize_text)
    main_normalized_category = main[MAIN_CATEGORY_COL].map(normalize_text)
    if dev_normalized_category.eq("").any():
        bad_ids = dev.loc[dev_normalized_category.eq(""), ROW_ID_COL].head(20).tolist()
        raise RuntimeError(f"Development category contains blank values after normalization. Example IDs: {bad_ids}")
    if main_normalized_category.eq("").any():
        bad_ids = main.loc[main_normalized_category.eq(""), ROW_ID_COL].head(20).tolist()
        raise RuntimeError(f"Main category contains blank values after normalization. Example IDs: {bad_ids}")

    overlap = set(dev[ROW_ID_COL]).intersection(set(main[ROW_ID_COL]))
    if overlap:
        raise RuntimeError(f"Development and main overlap. Example IDs: {sorted(overlap)[:20]}")

    dev_labels = sorted(dev_normalized_category.unique().tolist())
    main_labels = sorted(main_normalized_category.unique().tolist())
    if len(dev_labels) != EXPECTED_CATEGORY_N:
        raise RuntimeError(f"Expected {EXPECTED_CATEGORY_N} development categories, found {len(dev_labels)}")
    if len(main_labels) != EXPECTED_CATEGORY_N:
        raise RuntimeError(f"Expected {EXPECTED_CATEGORY_N} main categories, found {len(main_labels)}")
    if set(dev_labels) != set(main_labels):
        raise RuntimeError("Development and main category label sets differ.")

    category_counts = dev_normalized_category.value_counts()
    too_small = category_counts[category_counts < SHOT_PER_CLASS]
    if not too_small.empty:
        raise RuntimeError(f"Some categories cannot support 5-shot: {too_small.to_dict()}")

    return dev_labels


def lock_demonstrations(dev: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """中文说明：每个 category 内用固定 seed 随机抽 5 条，且固定 demo_rank 顺序。"""
    rng = np.random.default_rng(DEMO_RANDOM_SEED)
    dev = dev.copy()
    dev["_normalized_category_for_sampling"] = dev[DEV_CATEGORY_COL].map(normalize_text)

    rows: list[dict[str, Any]] = []
    for category in labels:
        class_pool = dev[dev["_normalized_category_for_sampling"] == category].copy()
        class_pool = class_pool.sort_values(ROW_ID_COL, kind="mergesort").reset_index(drop=True)
        sampled_ids = rng.choice(
            class_pool[ROW_ID_COL].to_numpy(),
            size=SHOT_PER_CLASS,
            replace=False,
        ).tolist()

        class_pool_by_id = class_pool.set_index(ROW_ID_COL, drop=False)
        for demo_rank, sample_row_id in enumerate(sampled_ids, start=1):
            sample = class_pool_by_id.loc[sample_row_id]
            rows.append(
                {
                    "category": category,
                    "demo_rank": demo_rank,
                    "sample_row_id": sample_row_id,
                    "menu_name": sample[MENU_NAME_COL],
                    "description": sample[DESCRIPTION_COL],
                    "gold_label": sample[DEV_CATEGORY_COL],
                    "demo_random_seed": DEMO_RANDOM_SEED,
                    "source_pool": "7shot_sensitivity_development_pool",
                }
            )

    locked = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    return locked


def validate_locked_demonstrations(locked: pd.DataFrame, dev: pd.DataFrame, main: pd.DataFrame, labels: list[str]) -> None:
    """中文说明：检查最终 locked demonstrations 是否正好 24 类 x 每类 5 条，且不与 main 重叠。"""
    if len(locked) != EXPECTED_CATEGORY_N * SHOT_PER_CLASS:
        raise RuntimeError(f"Expected {EXPECTED_CATEGORY_N * SHOT_PER_CLASS} locked demos, found {len(locked)}")
    if locked[ROW_ID_COL].duplicated().any():
        raise RuntimeError("Locked demonstrations contain duplicated sample_row_id.")

    counts = locked["category"].value_counts()
    if set(counts.index) != set(labels):
        raise RuntimeError("Locked demonstrations do not cover all categories.")
    bad_counts = counts[counts != SHOT_PER_CLASS]
    if not bad_counts.empty:
        raise RuntimeError(f"Some categories do not have exactly {SHOT_PER_CLASS} demos: {bad_counts.to_dict()}")

    dev_ids = set(dev[ROW_ID_COL])
    main_ids = set(main[ROW_ID_COL])
    locked_ids = set(locked[ROW_ID_COL])
    if not locked_ids.issubset(dev_ids):
        raise RuntimeError("Some locked demonstrations are not from the development pool.")
    if locked_ids.intersection(main_ids):
        raise RuntimeError("Locked demonstrations overlap with the common held-out main set.")

    wrong_label = locked[locked["category"].map(normalize_text) != locked["gold_label"].map(normalize_text)]
    if not wrong_label.empty:
        raise RuntimeError("Some locked demonstrations have category/gold_label mismatch.")


def assert_reproducible_lock(dev: pd.DataFrame, labels: list[str], locked: pd.DataFrame) -> None:
    """中文说明：同一份数据和同一个 seed 连续抽两次，结果必须完全一致。"""
    locked_again = lock_demonstrations(dev, labels)
    if not locked[OUTPUT_COLUMNS].equals(locked_again[OUTPUT_COLUMNS]):
        raise RuntimeError("Reproducibility check failed: locked demonstrations changed across repeated runs.")


def development_category_counts(dev: pd.DataFrame, labels: list[str]) -> dict[str, int]:
    """中文说明：记录 development pool 中每个最终 category 的样本数，用于 JSON 审计。"""
    counts = dev[DEV_CATEGORY_COL].map(normalize_text).value_counts()
    return {label: int(counts.get(label, 0)) for label in labels}


def write_outputs(locked: pd.DataFrame, labels: list[str], dev: pd.DataFrame) -> None:
    """中文说明：保存 locked 5-shot 列表和复现配置，不写入任何 LLM 预测结果。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    locked.to_excel(LOCKED_DEMO_FILE, index=False, sheet_name="locked_5shot_demos")

    config = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Final main evaluation locked 5-shot demonstrations",
        "development_input_file": str(DEV_INPUT_FILE),
        "main_input_file_for_overlap_check": str(MAIN_INPUT_FILE),
        "expected_development_n": EXPECTED_DEV_N,
        "expected_main_n": EXPECTED_MAIN_N,
        "category_n": EXPECTED_CATEGORY_N,
        "shot_per_class": SHOT_PER_CLASS,
        "demo_random_seed": DEMO_RANDOM_SEED,
        "labels": labels,
        "development_category_counts": development_category_counts(dev, labels),
        "sampling_rule": (
            "Within each final category, sample 5 demonstrations from the 7-shot sensitivity "
            "development pool using a fixed random seed and without replacement. Before sampling, "
            "the category-specific candidate pool is stably sorted by sample_row_id."
        ),
        "selection_restrictions": [
            "No main evaluation sample is used as a demonstration.",
            "No demonstration is selected based on model performance.",
            "No demonstration is selected based on prediction errors.",
            "No demonstration is selected based on menu difficulty or manual preference.",
        ],
        "locked_demo_file": str(LOCKED_DEMO_FILE),
    }
    CONFIG_FILE.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def print_summary(locked: pd.DataFrame) -> None:
    """中文说明：控制台打印最终锁定结果，便于复制到实验记录。"""
    print("Final 5-shot demonstration lock finished.")
    print(f"Development source N: {EXPECTED_DEV_N}")
    print(f"Common held-out main N: {EXPECTED_MAIN_N}")
    print(f"Categories: {EXPECTED_CATEGORY_N}")
    print(f"Shot per class: {SHOT_PER_CLASS}")
    print(f"Locked demonstrations: {len(locked)}")
    print(f"Demo random seed: {DEMO_RANDOM_SEED}")
    print(f"Output Excel: {LOCKED_DEMO_FILE}")
    print(f"Config JSON: {CONFIG_FILE}")


def main() -> None:
    """中文说明：主流程：读取数据、检查互斥、抽取并锁定 120 条 final 5-shot examples。"""
    dev, main_df = read_inputs()
    labels = validate_inputs(dev, main_df)
    locked = lock_demonstrations(dev, labels)
    validate_locked_demonstrations(locked, dev, main_df, labels)
    assert_reproducible_lock(dev, labels, locked)
    write_outputs(locked, labels, dev)
    print_summary(locked)


if __name__ == "__main__":
    main()
