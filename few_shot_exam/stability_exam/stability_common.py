from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


THIS_DIR = Path(__file__).resolve().parent
FEW_SHOT_DIR = THIS_DIR.parent
PROJECT_DIR = FEW_SHOT_DIR.parent
OUTPUT_DIR = THIS_DIR / "outputs"
SAMPLE_FILE = PROJECT_DIR / "zero_shot_exam" / "stability_exam" / "outputs" / "stability_sample_500.xlsx"

STABILITY_SAMPLE_N = 500
STABILITY_SAMPLE_SEED = 42
STABILITY_RUNS = [1, 2, 3]
EXTRA_RUNS = [2, 3]

PREDICTION_COLUMNS = [
    "run",
    "sample_id",
    "menu_name",
    "gold_label",
    "predicted_label",
    "confidence",
    "confidence_valid",
    "correct",
    "error_yn",
    "valid_label",
    "api_error",
    "failure_type",
]


def prepare_few_shot_base(few_base: Any) -> tuple[Any, pd.DataFrame, list[str], pd.DataFrame]:
    """读取 main set 和锁定示例，并把对应模型的 zero-shot 基础模块切换成 fixed 5-shot 运行状态。"""
    runtime_base = few_base.base
    runtime_base.INPUT_FILE = few_base.MAIN_INPUT_FILE
    main_df = runtime_base.read_main_set()
    labels = few_base.validate_main_set_for_few_shot(main_df)
    locked = few_base.read_locked_demonstrations(labels, main_df)
    demo_text = few_base.build_demonstrations_text(locked)
    few_base.install_few_shot_overrides(demo_text, locked)
    runtime_base.FEWSHOT_DEMO_FILE = few_base.DEMO_FILE
    runtime_base.FEWSHOT_SHOT_PER_CLASS = few_base.SHOT_PER_CLASS
    runtime_base.FEWSHOT_DEMO_N = len(locked)
    runtime_base.FEWSHOT_DEMO_CATEGORY_N = locked["category"].nunique()
    return runtime_base, main_df, labels, locked


def sample_id_hash(sample_ids: pd.Series) -> str:
    """根据稳定性样本 ID 生成哈希，用来确认不同模型使用的是同一批 500 条样本。"""
    payload = "\n".join(sample_ids.astype(str).sort_values().tolist())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_stability_sample(base: Any) -> pd.DataFrame:
    """读取固定的 500 条稳定性检验样本，并检查样本量和 ID 唯一性。"""
    if not SAMPLE_FILE.exists():
        raise FileNotFoundError(
            f"Stability sample file does not exist: {SAMPLE_FILE}. "
            "Run zero_shot_exam/stability_exam/01_prepare_stability_sample.py first."
        )
    sampled = pd.read_excel(SAMPLE_FILE, sheet_name="sampled_items")
    required = {base.ROW_ID_COL, base.MENU_NAME_COL, base.GOLD_COL}
    missing = required - set(sampled.columns)
    if missing:
        raise RuntimeError(f"Stability sample misses required columns: {sorted(missing)}")
    if len(sampled) != STABILITY_SAMPLE_N:
        raise RuntimeError(f"Expected stability sample N={STABILITY_SAMPLE_N}, found {len(sampled)}.")
    if sampled[base.ROW_ID_COL].duplicated().any():
        raise RuntimeError("Stability sample contains duplicate sample_row_id values.")
    print(f"Stability sample loaded: {len(sampled)} rows")
    print(f"Stability sample_row_id SHA256: {sample_id_hash(sampled[base.ROW_ID_COL])}")
    return sampled


def validate_sample_against_main(sampled_df: pd.DataFrame, main_df: pd.DataFrame, base: Any) -> None:
    """确认 500 条样本的 ID、菜单名和 Gold Label 都来自当前 main evaluation set。"""
    sample_check = sampled_df[[base.ROW_ID_COL, base.MENU_NAME_COL, base.GOLD_COL]].copy()
    main_check = main_df[[base.ROW_ID_COL, base.MENU_NAME_COL, base.GOLD_COL]].copy()
    sample_check["_sample_id_as_str"] = sample_check[base.ROW_ID_COL].astype(str)
    main_check["_sample_id_as_str"] = main_check[base.ROW_ID_COL].astype(str)

    merged = sample_check.merge(
        main_check,
        on="_sample_id_as_str",
        how="left",
        suffixes=("_sample", "_main"),
        validate="one_to_one",
    )
    missing = merged[merged[f"{base.ROW_ID_COL}_main"].isna()]
    if not missing.empty:
        bad_ids = missing[f"{base.ROW_ID_COL}_sample"].astype(str).head(10).tolist()
        raise RuntimeError(f"Stability sample contains IDs not in the main set: {bad_ids}")

    menu_mismatch = (
        merged[f"{base.MENU_NAME_COL}_sample"].map(str).map(str.strip)
        != merged[f"{base.MENU_NAME_COL}_main"].map(str).map(str.strip)
    )
    label_mismatch = merged[f"{base.GOLD_COL}_sample"] != merged[f"{base.GOLD_COL}_main"]
    if menu_mismatch.any() or label_mismatch.any():
        bad_ids = merged.loc[menu_mismatch | label_mismatch, f"{base.ROW_ID_COL}_sample"].astype(str).head(10).tolist()
        raise RuntimeError(f"Stability sample does not match current main set. Example sample_row_id values: {bad_ids}")
    print("Stability sample/main-set ID, menu_name, and gold-label check: PASS")


def load_main_run_predictions(sampled_df: pd.DataFrame, labels: list[str], base: Any, model_label: str) -> pd.DataFrame:
    """从对应模型的 few-shot 主评估结果中提取 500 条样本，作为稳定性检验的 Run 1。"""
    if not base.RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"{model_label} few-shot main-evaluation result file does not exist: {base.RESULTS_FILE}. Run few-shot main evaluation first."
        )

    main_predictions = pd.read_excel(base.RESULTS_FILE, sheet_name="predictions")
    required = {
        "sample_id",
        "predicted_label",
        "confidence",
        "confidence_valid",
        "valid_label",
        "api_error",
        "failure_type",
    }
    missing = required - set(main_predictions.columns)
    if missing:
        raise RuntimeError(f"{model_label} main prediction file misses required columns: {sorted(missing)}")

    merged = sampled_df.merge(
        main_predictions[
            ["sample_id", "predicted_label", "confidence", "confidence_valid", "valid_label", "api_error", "failure_type"]
        ],
        left_on=base.ROW_ID_COL,
        right_on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if merged["predicted_label"].isna().any():
        raise RuntimeError(f"{model_label} few-shot main predictions do not cover all sampled stability items.")

    rows = []
    for _, row in merged.iterrows():
        predicted_label = base.normalize_text(row["predicted_label"])
        valid_label = int(row["valid_label"])
        api_error = int(row["api_error"])
        correct = int(valid_label == 1 and predicted_label == row[base.GOLD_COL])
        rows.append(
            {
                "run": 1,
                "sample_id": row[base.ROW_ID_COL],
                "menu_name": base.normalize_text(row[base.MENU_NAME_COL]),
                "gold_label": row[base.GOLD_COL],
                "predicted_label": predicted_label,
                "confidence": row["confidence"],
                "confidence_valid": int(row["confidence_valid"]),
                "correct": correct,
                "error_yn": int(correct == 0),
                "valid_label": valid_label,
                "api_error": api_error,
                "failure_type": base.normalize_text(row["failure_type"]),
            }
        )
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def deduplicate_predictions_keep_last(predictions: pd.DataFrame) -> pd.DataFrame:
    """按 run 和 sample_id 去重，断点续跑时保留同一请求的最后一条记录。"""
    if predictions.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    predictions = predictions[PREDICTION_COLUMNS].copy()
    predictions["_sample_id_as_str"] = predictions["sample_id"].astype(str)
    predictions = predictions.drop_duplicates(subset=["run", "_sample_id_as_str"], keep="last")
    predictions = predictions.drop(columns=["_sample_id_as_str"])
    return predictions.reset_index(drop=True)


def load_existing_predictions(results_file: Path) -> pd.DataFrame:
    """读取已有稳定性结果中的 predictions 表，用于断点续跑。"""
    if not results_file.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    try:
        existing = pd.read_excel(results_file, sheet_name="predictions")
    except ValueError:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    missing = [col for col in PREDICTION_COLUMNS if col not in existing.columns]
    if missing:
        raise RuntimeError(f"Existing stability predictions miss columns: {missing}")
    return deduplicate_predictions_keep_last(existing[PREDICTION_COLUMNS].copy())


def config_values_match(actual: Any, expected: Any) -> bool:
    """比较配置值是否一致；统一转成字符串以兼容 Excel 读入后的类型变化。"""
    return str(actual).strip() == str(expected).strip()


def make_experiment_config(sampled_df: pd.DataFrame, base: Any, model_label: str, model: str) -> pd.DataFrame:
    """记录 few-shot 稳定性检验配置，方便结果审计和断点续跑校验。"""
    rows = [
        {"parameter": "evaluation_stage", "value": "few_shot_stability_check"},
        {"parameter": "model_label", "value": model_label},
        {"parameter": "model", "value": model},
        {"parameter": "main_result_file_for_run_1", "value": str(base.RESULTS_FILE)},
        {"parameter": "stability_sample_file", "value": str(SAMPLE_FILE)},
        {"parameter": "stability_sample_n", "value": len(sampled_df)},
        {"parameter": "stability_sample_seed", "value": STABILITY_SAMPLE_SEED},
        {"parameter": "stability_sample_id_sha256", "value": sample_id_hash(sampled_df[base.ROW_ID_COL])},
        {"parameter": "runs", "value": "1,2,3"},
        {"parameter": "extra_runs_called", "value": "2,3"},
        {"parameter": "input_features", "value": "menu_name_only"},
        {"parameter": "shot", "value": getattr(base, "FEWSHOT_SHOT_PER_CLASS", 5)},
        {"parameter": "demo_file", "value": str(getattr(base, "FEWSHOT_DEMO_FILE", ""))},
        {"parameter": "demo_n", "value": getattr(base, "FEWSHOT_DEMO_N", "")},
        {"parameter": "demo_categories", "value": getattr(base, "FEWSHOT_DEMO_CATEGORY_N", "")},
        {"parameter": "prompt_source", "value": "zero_shot_template_plus_locked_5shot_demos"},
        {"parameter": "structured_output", "value": "tool: classify_menu(main_category enum, confidence)"},
    ]
    return pd.DataFrame(rows, columns=["parameter", "value"])


def validate_existing_experiment_config(results_file: Path, sampled_df: pd.DataFrame, base: Any, model_label: str, model: str) -> None:
    """断点续跑前核对旧结果文件是否来自同一批样本、同一模型和同一套 5-shot 配置。"""
    if not results_file.exists():
        return
    try:
        config = pd.read_excel(results_file, sheet_name="experiment_config")
    except ValueError as exc:
        raise RuntimeError(f"Existing stability result file has no experiment_config sheet: {results_file}") from exc
    if not {"parameter", "value"}.issubset(config.columns):
        raise RuntimeError("Existing experiment_config sheet must contain parameter and value columns.")

    actual = dict(zip(config["parameter"].astype(str), config["value"]))
    expected_config = make_experiment_config(sampled_df, base, model_label, model)
    expected = dict(zip(expected_config["parameter"].astype(str), expected_config["value"]))
    keys_to_check = [
        "evaluation_stage",
        "model_label",
        "model",
        "main_result_file_for_run_1",
        "stability_sample_file",
        "stability_sample_n",
        "stability_sample_seed",
        "stability_sample_id_sha256",
        "runs",
        "extra_runs_called",
        "input_features",
        "shot",
        "demo_file",
        "demo_n",
        "demo_categories",
        "prompt_source",
        "structured_output",
    ]
    mismatches = [key for key in keys_to_check if key not in actual or not config_values_match(actual[key], expected[key])]
    if mismatches:
        raise RuntimeError(
            f"Existing stability result file was produced under different settings: {mismatches}. "
            f"Archive/delete it before resuming: {results_file}"
        )


def validate_existing_prediction_sample_ids(existing_predictions: pd.DataFrame, sampled_df: pd.DataFrame, base: Any) -> None:
    """确认已有稳定性预测的 sample_id 全部属于当前固定 500 条样本。"""
    if existing_predictions.empty:
        return
    expected_ids = set(sampled_df[base.ROW_ID_COL].astype(str))
    existing_ids = set(existing_predictions["sample_id"].astype(str))
    extra = existing_ids - expected_ids
    if extra:
        raise RuntimeError(f"Existing stability predictions contain sample IDs outside current sample: {sorted(list(extra))[:10]}")


def completed_request_keys(existing_predictions: pd.DataFrame) -> set[tuple[int, str]]:
    """返回已经完成的 (run, sample_id)，用于跳过断点续跑中已完成的请求。"""
    if existing_predictions.empty:
        return set()
    return set(zip(existing_predictions["run"].astype(int), existing_predictions["sample_id"].astype(str)))


def make_run_metrics(predictions: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """分别计算 Run 1、Run 2、Run 3 的 Accuracy、Macro-F1 和异常输出比例。"""
    rows = []
    for run_id in STABILITY_RUNS:
        run_df = predictions[predictions["run"] == run_id]
        if run_df.empty:
            continue
        rows.append(
            {
                "run": run_id,
                "n": len(run_df),
                "accuracy": accuracy_score(run_df["gold_label"], run_df["predicted_label"]),
                "macro_f1": f1_score(run_df["gold_label"], run_df["predicted_label"], labels=labels, average="macro", zero_division=0),
                "invalid_n": int((run_df["valid_label"] == 0).sum()),
                "invalid_rate": float((run_df["valid_label"] == 0).mean()),
                "api_error_n": int((run_df["api_error"] == 1).sum()),
                "api_error_rate": float((run_df["api_error"] == 1).mean()),
                "confidence_invalid_n": int((run_df["confidence_valid"] == 0).sum()),
                "confidence_invalid_rate": float((run_df["confidence_valid"] == 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def make_item_consistency(predictions: pd.DataFrame) -> pd.DataFrame:
    """计算每条菜单三次预测的众数标签、一致性比例和完全一致标记。"""
    rows = []
    for sample_id, group in predictions.groupby("sample_id", sort=False):
        sorted_group = group.sort_values("run")
        valid_group = sorted_group[sorted_group["valid_label"] == 1]
        labels = valid_group["predicted_label"].astype(str).tolist()
        if labels:
            counts = pd.Series(labels).value_counts()
            modal_label = counts.index[0]
            modal_count = int(counts.iloc[0])
        else:
            modal_label = "__INVALID__"
            modal_count = 0
        rows.append(
            {
                "sample_id": sample_id,
                "gold_label": group["gold_label"].iloc[0],
                "valid_run_n": len(valid_group),
                "invalid_run_n": int((sorted_group["valid_label"] == 0).sum()),
                "modal_label": modal_label,
                "modal_count": modal_count,
                "modal_label_consistency": modal_count / len(STABILITY_RUNS),
                "three_run_exact_agreement": int(len(labels) == len(STABILITY_RUNS) and len(set(labels)) == 1),
            }
        )
    return pd.DataFrame(rows)


def make_stability_summary(run_metrics: pd.DataFrame, item_consistency: pd.DataFrame) -> pd.DataFrame:
    """汇总稳定性指标，包括 Accuracy/Macro-F1 的均值标准差和三次一致性指标。"""
    return pd.DataFrame(
        [
            {"metric": "sample_n", "value": len(item_consistency)},
            {"metric": "accuracy_mean", "value": run_metrics["accuracy"].mean()},
            {"metric": "accuracy_sd", "value": run_metrics["accuracy"].std(ddof=1)},
            {"metric": "macro_f1_mean", "value": run_metrics["macro_f1"].mean()},
            {"metric": "macro_f1_sd", "value": run_metrics["macro_f1"].std(ddof=1)},
            {"metric": "three_run_exact_agreement_rate", "value": item_consistency["three_run_exact_agreement"].mean()},
            {"metric": "mean_modal_label_consistency", "value": item_consistency["modal_label_consistency"].mean()},
            {"metric": "mean_valid_run_n", "value": item_consistency["valid_run_n"].mean()},
        ]
    )


def stability_predictions_complete(predictions: pd.DataFrame, sample_n: int) -> bool:
    """判断是否每条样本都已经拥有 Run 1、Run 2、Run 3 三次预测。"""
    expected_n = sample_n * len(STABILITY_RUNS)
    if len(predictions) != expected_n:
        return False
    if set(predictions["run"].astype(int).unique()) != set(STABILITY_RUNS):
        return False
    if predictions.duplicated(subset=["sample_id", "run"]).any():
        return False
    complete_items = predictions.groupby("sample_id")["run"].nunique()
    return bool((complete_items == len(STABILITY_RUNS)).all())


def make_incomplete_status(predictions: pd.DataFrame, sample_n: int) -> pd.DataFrame:
    """三次预测未完成时生成占位说明，避免把阶段性结果误读为最终指标。"""
    expected_n = sample_n * len(STABILITY_RUNS)
    return pd.DataFrame(
        [
            {
                "status": "not_computed_until_all_three_runs_complete",
                "current_prediction_n": len(predictions),
                "expected_prediction_n": expected_n,
                "message": "Interim checkpoint: metrics are withheld until every sampled item has Runs 1, 2, and 3.",
            }
        ]
    )


def print_stability_console_summary(predictions: pd.DataFrame, labels: list[str], sample_n: int) -> None:
    """在控制台打印最终稳定性指标；如果三次预测未完成，只打印当前进度。"""
    predictions = deduplicate_predictions_keep_last(predictions)
    if not stability_predictions_complete(predictions, sample_n=sample_n):
        expected_n = sample_n * len(STABILITY_RUNS)
        print("")
        print("Stability metrics not computed yet.")
        print(f"Current prediction records: {len(predictions)}/{expected_n}")
        print("Metrics will be printed after every sampled item has Runs 1, 2, and 3.")
        return

    run_metrics = make_run_metrics(predictions, labels)
    item_consistency = make_item_consistency(predictions)
    summary = make_stability_summary(run_metrics, item_consistency)

    print("")
    print("Run-level stability metrics")
    print("run | n | accuracy | macro_f1 | invalid_rate | confidence_invalid_rate | api_error_rate")
    print("-" * 94)
    for _, row in run_metrics.iterrows():
        print(
            f"{int(row['run'])} | {int(row['n'])} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['invalid_rate']:.4f} | {row['confidence_invalid_rate']:.4f} | {row['api_error_rate']:.4f}"
        )

    print("")
    print("Stability summary")
    print("metric | value")
    print("-" * 56)
    for _, row in summary.iterrows():
        value = row["value"]
        if isinstance(value, float):
            value = f"{value:.4f}"
        print(f"{row['metric']} | {value}")


def write_results(
    predictions: pd.DataFrame,
    labels: list[str],
    sampled_df: pd.DataFrame,
    base: Any,
    model_label: str,
    model: str,
    results_file: Path,
) -> None:
    """写出稳定性结果 Excel；三次预测全部完成后才计算正式稳定性指标。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = deduplicate_predictions_keep_last(predictions)
    predictions = predictions.sort_values(["run", "sample_id"]).reset_index(drop=True)
    if stability_predictions_complete(predictions, sample_n=len(sampled_df)):
        run_metrics = make_run_metrics(predictions, labels)
        item_consistency = make_item_consistency(predictions)
        summary = make_stability_summary(run_metrics, item_consistency)
    else:
        run_metrics = make_incomplete_status(predictions, sample_n=len(sampled_df))
        item_consistency = make_incomplete_status(predictions, sample_n=len(sampled_df))
        summary = make_incomplete_status(predictions, sample_n=len(sampled_df))
    config = make_experiment_config(sampled_df, base, model_label, model)

    with pd.ExcelWriter(results_file, engine="openpyxl") as writer:
        predictions.to_excel(writer, index=False, sheet_name="predictions")
        run_metrics.to_excel(writer, index=False, sheet_name="run_metrics")
        summary.to_excel(writer, index=False, sheet_name="stability_summary")
        item_consistency.to_excel(writer, index=False, sheet_name="item_consistency")
        sampled_df.to_excel(writer, index=False, sheet_name="sampled_items")
        config.to_excel(writer, index=False, sheet_name="experiment_config")


def run_stability(
    *,
    base: Any,
    model_label: str,
    model: str,
    client: Any,
    sampled_df: pd.DataFrame,
    labels: list[str],
    results_file: Path,
) -> pd.DataFrame:
    """执行单个模型的 few-shot 稳定性检验：读取 Run 1，并对同一 500 条样本运行 Run 2 和 Run 3。"""
    main_run = load_main_run_predictions(sampled_df, labels, base, model_label)
    validate_existing_experiment_config(results_file, sampled_df, base, model_label, model)
    existing = load_existing_predictions(results_file)
    validate_existing_prediction_sample_ids(existing, sampled_df, base)
    rows_df = pd.concat([main_run, existing[existing["run"] != 1]], ignore_index=True)
    rows_df = deduplicate_predictions_keep_last(rows_df)
    rows = rows_df.to_dict("records")
    completed_keys = completed_request_keys(rows_df)

    planned_extra = len(sampled_df) * len(EXTRA_RUNS)
    completed_extra = len([key for key in completed_keys if key[0] in EXTRA_RUNS])
    print(f"Model: {model_label} ({model})")
    print(f"Stability sample size: {len(sampled_df)}")
    print(f"Planned extra predictions: {planned_extra}")
    print(f"Already recorded extra predictions: {completed_extra}")

    new_calls_since_save = 0
    for run_id in EXTRA_RUNS:
        for _, target_row in sampled_df.sort_values(base.ROW_ID_COL).iterrows():
            sample_id = target_row[base.ROW_ID_COL]
            key = (run_id, str(sample_id))
            if key in completed_keys:
                continue

            prompt = base.build_prompt(target_row)
            raw_output, confidence, confidence_valid, failure_type = base.call_llm_with_retry(client, model, prompt, labels)
            api_error = int(failure_type == "request_error")

            if api_error:
                predicted_label = "__INVALID__"
                valid_label = 0
            else:
                predicted_label, valid_label_bool = base.parse_prediction(raw_output, labels)
                valid_label = int(valid_label_bool)
                if not valid_label_bool and not failure_type:
                    failure_type = "invalid_label"

            correct = int(valid_label == 1 and predicted_label == target_row[base.GOLD_COL])
            rows.append(
                {
                    "run": run_id,
                    "sample_id": sample_id,
                    "menu_name": base.normalize_text(target_row[base.MENU_NAME_COL]),
                    "gold_label": target_row[base.GOLD_COL],
                    "predicted_label": predicted_label,
                    "confidence": confidence,
                    "confidence_valid": confidence_valid,
                    "correct": correct,
                    "error_yn": int(correct == 0),
                    "valid_label": valid_label,
                    "api_error": api_error,
                    "failure_type": failure_type,
                }
            )

            completed_keys.add(key)
            new_calls_since_save += 1
            completed_extra = len([item for item in completed_keys if item[0] in EXTRA_RUNS])
            if completed_extra == 1 or completed_extra % base.PROGRESS_PRINT_EVERY == 0:
                print(f"Extra-run progress: {completed_extra}/{planned_extra}")

            if new_calls_since_save >= base.SAVE_EVERY_N_CALLS:
                write_results(pd.DataFrame(rows, columns=PREDICTION_COLUMNS), labels, sampled_df, base, model_label, model, results_file)
                new_calls_since_save = 0

            time.sleep(base.REQUEST_SLEEP_SECONDS)

    predictions = deduplicate_predictions_keep_last(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))
    write_results(predictions, labels, sampled_df, base, model_label, model, results_file)
    print_stability_console_summary(predictions, labels, sample_n=len(sampled_df))
    return predictions


def validate_stability_coverage(predictions: pd.DataFrame, sample_n: int) -> None:
    """最终检查稳定性结果是否覆盖 500 条样本，且每条样本正好三次预测。"""
    expected_n = sample_n * len(STABILITY_RUNS)
    if len(predictions) != expected_n:
        raise RuntimeError(f"Stability predictions are incomplete. Expected {expected_n}, found {len(predictions)}.")
    observed_runs = set(predictions["run"].astype(int).unique())
    if observed_runs != set(STABILITY_RUNS):
        raise RuntimeError(f"Stability predictions must contain only runs {STABILITY_RUNS}; found {sorted(observed_runs)}.")
    if predictions.duplicated(subset=["sample_id", "run"]).any():
        raise RuntimeError("Each sampled item must have exactly one prediction per run; duplicate sample_id/run rows found.")
    complete_items = predictions.groupby("sample_id")["run"].nunique()
    if not (complete_items == len(STABILITY_RUNS)).all():
        raise RuntimeError("Each sampled item must have predictions for runs 1, 2, and 3.")
    print("Stability prediction coverage check: PASS")
