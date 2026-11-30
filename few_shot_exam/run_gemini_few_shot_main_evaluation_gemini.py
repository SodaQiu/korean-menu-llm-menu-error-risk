from __future__ import annotations

import json
import importlib.util
import contextlib
import io
import os
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
BASE_SCRIPT = PROJECT_DIR / "zero_shot_exam" / "run_gemini_zero_shot_main_evaluation_gemini.py"
MAIN_INPUT_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
DEMO_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_evaluation_demo_lock"
    / "locked_5shot_demonstrations.xlsx"
)
OUTPUT_DIR = PROJECT_DIR / "few_shot_exam" / "outputs"
RESULTS_FILE = OUTPUT_DIR / "gemini_few_shot_main_evaluation_results.xlsx"
JSON_RESULTS_FILE = OUTPUT_DIR / "gemini_few_shot_main_evaluation_results.json"

SHOT_PER_CLASS = 5
EXPECTED_CATEGORY_N = 24
EXPECTED_DEMO_N = SHOT_PER_CLASS * EXPECTED_CATEGORY_N


def load_base_module(path: Path) -> ModuleType:
    """读取已经验证过的 Gemini zero-shot 主评估脚本，复用 API 调用和结果写出逻辑。"""
    if not path.exists():
        raise FileNotFoundError(f"Base script not found: {path}")
    spec = importlib.util.spec_from_file_location("gemini_zero_shot_base", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load base script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base_module(BASE_SCRIPT)


def validate_main_set_for_few_shot(df: pd.DataFrame) -> list[str]:
    """检查 main evaluation set 是否合格，并按固定 5-shot 实验打印校验摘要。"""
    with contextlib.redirect_stdout(io.StringIO()):
        labels = base.validate_main_set(df)
    print("Main-set integrity check: PASS")
    print(f"Rows: {len(df)} (expected {base.EXPECTED_MAIN_N})")
    print(f"Categories: {len(labels)}")
    print("Input features: menu_name only")
    print(f"Shot setting: fixed {SHOT_PER_CLASS}-shot")
    return labels


def read_locked_demonstrations(labels: list[str], main_df: pd.DataFrame) -> pd.DataFrame:
    """读取锁定的 5-shot 示例，并检查它们覆盖 24 类且不与主评估样本重叠。"""
    if not DEMO_FILE.exists():
        raise FileNotFoundError(f"Locked demonstration file not found: {DEMO_FILE}")
    locked = pd.read_excel(DEMO_FILE, sheet_name="locked_5shot_demos")
    required = {"category", "demo_rank", "sample_row_id", "menu_name", "gold_label"}
    missing = required - set(locked.columns)
    if missing:
        raise RuntimeError(f"Locked demonstration file missing columns: {sorted(missing)}")
    if len(locked) != EXPECTED_DEMO_N:
        raise RuntimeError(f"Expected {EXPECTED_DEMO_N} locked demonstrations, found {len(locked)}")
    if locked["sample_row_id"].duplicated().any():
        raise RuntimeError("Locked demonstrations contain duplicated sample_row_id.")
    counts = locked["category"].value_counts()
    if set(counts.index) != set(labels) or not counts.eq(SHOT_PER_CLASS).all():
        raise RuntimeError("Locked demonstrations must contain exactly 5 rows for each official category.")
    if set(locked["sample_row_id"]).intersection(set(main_df[base.ROW_ID_COL])):
        raise RuntimeError("Locked demonstrations overlap with the main evaluation set.")
    mismatch = locked["category"].map(base.normalize_text) != locked["gold_label"].map(base.normalize_text)
    if mismatch.any():
        raise RuntimeError("Locked demonstration category and gold_label values do not match.")
    return locked.sort_values(["category", "demo_rank"], kind="mergesort").reset_index(drop=True)


def build_demonstrations_text(locked: pd.DataFrame) -> str:
    """把 120 条锁定示例转换成 prompt 中使用的 menu_name -> category 文本。"""
    lines = []
    for row in locked.itertuples(index=False):
        menu_name = base.normalize_text(getattr(row, "menu_name"))
        label = base.normalize_text(getattr(row, "gold_label"))
        lines.append(f"- {menu_name} -> {label}")
    return "\n".join(lines)


def install_few_shot_overrides(demo_text: str, locked: pd.DataFrame) -> None:
    """覆盖 zero-shot 脚本中的路径、prompt 和实验配置，使其成为固定 5-shot 主评估。"""
    base.INPUT_FILE = MAIN_INPUT_FILE
    base.OUTPUT_DIR = OUTPUT_DIR
    base.RESULTS_FILE = RESULTS_FILE
    original_make_config = base.make_experiment_config

    def build_prompt(target_row: pd.Series) -> str:
        """为单条主评估菜单构造包含固定 5-shot 示例的 prompt。"""
        target_menu = base.normalize_text(target_row[base.MENU_NAME_COL])
        return base.USER_PROMPT_TEMPLATE.format(demonstrations=demo_text, menu_name=target_menu)

    def make_experiment_config(df: pd.DataFrame, model: str) -> pd.DataFrame:
        """在原有实验配置基础上记录 few-shot 输入、示例文件和示例数量。"""
        config = original_make_config(df, model).copy()
        config.loc[config["parameter"].eq("shot"), "value"] = SHOT_PER_CLASS
        config.loc[config["parameter"].eq("prompt_source"), "value"] = "zero_shot_template_plus_locked_5shot_demos"
        extra = pd.DataFrame(
            [
                {"parameter": "demo_file", "value": str(DEMO_FILE)},
                {"parameter": "demo_n", "value": len(locked)},
                {"parameter": "demo_categories", "value": locked["category"].nunique()},
                {"parameter": "demo_selection", "value": "fixed random 5 per category from development pool"},
                {"parameter": "main_demo_overlap", "value": 0},
            ],
            columns=base.EXPERIMENT_CONFIG_COLUMNS,
        )
        return pd.concat([config, extra], ignore_index=True)

    def validate_existing_experiment_config_for_few_shot(df: pd.DataFrame, model: str) -> None:
        """断点续跑前校验已有结果是否来自同一套 few-shot 配置，而不是沿用 zero-shot 的 shot=0 校验。"""
        try:
            config = pd.read_excel(RESULTS_FILE, sheet_name="experiment_config")
        except ValueError as exc:
            raise RuntimeError(
                f"Existing results file has no experiment_config sheet. Archive/delete it before resuming: {RESULTS_FILE}"
            ) from exc
        if not {"parameter", "value"}.issubset(config.columns):
            raise RuntimeError("Existing experiment_config sheet must contain parameter and value columns.")

        actual = dict(zip(config["parameter"].astype(str), config["value"]))
        expected_config = make_experiment_config(df, model)
        expected = dict(zip(expected_config["parameter"].astype(str), expected_config["value"]))
        mismatches = [
            key
            for key, expected_value in expected.items()
            if key not in actual or not base.config_values_match(actual[key], expected_value)
        ]
        if mismatches:
            raise RuntimeError(
                f"Existing results file was produced under different few-shot settings: {mismatches}. "
                f"Archive/delete it before resuming: {RESULTS_FILE}"
            )

    base.build_prompt = build_prompt
    base.make_experiment_config = make_experiment_config
    base.validate_existing_experiment_config = validate_existing_experiment_config_for_few_shot


def dataframe_to_json_records(df: pd.DataFrame) -> list[dict]:
    """把 DataFrame 转成 JSON records，并把缺失值自动转成 null。"""
    return json.loads(df.to_json(orient="records", force_ascii=False))


def write_json_results(predictions: pd.DataFrame, labels: list[str], source_df: pd.DataFrame) -> None:
    """在 Excel 结果之外，额外保存一份 JSON，方便后续程序读取。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = base.deduplicate_predictions_keep_last(predictions)
    predictions = predictions.sort_values("sample_id").reset_index(drop=True)
    metrics = base.make_metrics(predictions, labels)
    confusion_pairs = base.make_confusion_pairs(predictions)
    model = os.environ.get("GEMINI_MODEL", base.DEFAULT_GEMINI_MODEL)
    config = base.make_experiment_config(source_df, model)
    payload = {
        "model_label": "Gemini",
        "result_xlsx": str(RESULTS_FILE),
        "metrics": dataframe_to_json_records(metrics),
        "confusion_pairs": dataframe_to_json_records(confusion_pairs),
        "experiment_config": dataframe_to_json_records(config),
        "predictions": dataframe_to_json_records(predictions),
    }
    with JSON_RESULTS_FILE.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    """运行 Gemini 固定 5-shot 主评估，并沿用 zero-shot 脚本的断点续跑和结果表结构。"""
    base.INPUT_FILE = MAIN_INPUT_FILE
    df = base.read_main_set()
    labels = validate_main_set_for_few_shot(df)
    locked = read_locked_demonstrations(labels, df)
    demo_text = build_demonstrations_text(locked)
    install_few_shot_overrides(demo_text, locked)
    predictions = base.run_main_evaluation(df, labels)
    base.validate_final_prediction_coverage(predictions, expected_n=len(df))
    base.write_results(predictions, labels, df)
    write_json_results(predictions, labels, df)
    metrics = base.make_metrics(predictions, labels)
    base.print_metrics(metrics)
    print(f"\nResults saved to: {RESULTS_FILE}")
    print(f"JSON results saved to: {JSON_RESULTS_FILE}")


if __name__ == "__main__":
    main()
