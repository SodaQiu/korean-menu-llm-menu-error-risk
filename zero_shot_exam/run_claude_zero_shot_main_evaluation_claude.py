"""
Korean menu classification: Claude zero-shot main evaluation.

This script evaluates the full held-out main set once using the same Claude
model parameters, Korean prompt template, menu-name-only input, and structured
category-enum tool output used in the development sensitivity script.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
import time
import unicodedata
from pathlib import Path
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from anthropic import Anthropic
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
OUTPUT_DIR = PROJECT_DIR / "zero_shot_exam" / "outputs"
RESULTS_FILE = OUTPUT_DIR / "claude_zero_shot_main_evaluation_results.xlsx"
API_KEY_FILE = PROJECT_DIR / "new_exam" / "api_key"


ROW_ID_COL = "sample_row_id"
GOLD_COL = "final_main_category"
MENU_NAME_COL = "menu_name"


EXPECTED_MAIN_N = 4574
EXPECTED_CATEGORY_N = 24


DEFAULT_CLAUDE_MODEL = "claude-haiku-4-5"
CLAUDE_TEMPERATURE = 0.0
CLAUDE_MAX_TOKENS = 120
CLAUDE_STRICT_TOOL_USE = True

MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2.0
REQUEST_SLEEP_SECONDS = 0.2
SAVE_EVERY_N_CALLS = 25
PROGRESS_PRINT_EVERY = 50

CONFIDENCE_FAILURE_TYPES = {
    "missing_confidence",
    "nonnumeric_confidence",
    "nonfinite_confidence",
    "out_of_range_confidence",
}
RETRYABLE_FAILURE_TYPES = {"request_error", "empty_response", "parse_error", "invalid_label"} | CONFIDENCE_FAILURE_TYPES


SYSTEM_PROMPT = """
당신은 한국 배달앱 메뉴명을 회사 메뉴 분류체계로 분류하는 분류기입니다.
반드시 아래 24개 분류명 중 하나만 출력합니다.
""".strip()


USER_PROMPT_TEMPLATE = """
다음 메뉴명을 아래 분류 목록 중 정확히 하나로 분류하세요.

[분류 목록과 하위 유형]
- 구이류: 소, 돼지, 닭, 양, 오리, 해물, 부속
- 국류: 국
- 기타: 음식이 아닌 항목(배달 안내·옵션·추가 요금·상차림비 등)
- 만두류: 찐만두, 군만두, 물만두
- 면류: 라면, 라멘, 우동, 국수, 수제비, 중화면, 파스타
- 무침류: 해물, 회, 기타무침류
- 반찬류: 김치류, 나물류, 무침류, 장아찌, 장류, 젓갈류, 조림류
- 밥류: 국밥, 볶음밥, 비빔밥류, 덮밥류, 간편밥류
- 복합메뉴: 정식·코스, 세트·콤비네이션, 도시락류
- 볶음류: 육류볶음, 해산물볶음, 떡볶이
- 부침류: 전류, 적류
- 비가열류(생식): 회·사시미류, 샐러드류, 과일류
- 사이드메뉴: 소스류, 추가메뉴, 추가재료
- 소수류: 스프, 유제품, 빙과(아이스크림·빙수)
- 외국식: 케밥류, 동남아식, 피자류, 타코류
- 음료·차류: 차류, 커피, 과일∙채소류음료, 탄산음료, 우유음료, 두유음료, 발효음료, 기능성음료, 물
- 제과류: 쿠키·비스킷류, 슈과자류, 케이크류, 파이·타르트류, 전통과자류
- 제빵류: 샌드위치, 버거, 핫도그
- 조림류: 육류조림, 해산물조림
- 주류: 발효주류, 증류주류, 주정
- 죽류: 일반죽류, 이유식류
- 찜류: 육류찜, 해산물찜
- 탕·찌개·전골류: 탕, 찌개, 전골
- 튀김류: 육류튀김, 해산물튀김, 야채튀김

[분류 원칙]
- 분류체계의 하위 유형에 명시된 음식은 해당 대분류로 분류한다.
- 명시되지 않은 음식은 조리 형태(구이·튀김·찜·조림·볶음·부침 등)를 기준으로 분류한다.
- 서로 다른 음식을 묶어 파는 메뉴는 복합메뉴로, 같은 음식의 맛·부위·수량 변형은 그 음식 기준으로 분류한다.
- 위 기준으로 분류할 수 없는 외국 요리는 외국식으로 분류한다.
- 음식이 아닌 항목(배달 안내·옵션·추가 요금·상차림비 등)은 기타로 분류한다.

[예시]
{demonstrations}

[메뉴명] "{menu_name}"

[출력 형식]
24개 분류명 중 하나만 그대로 출력하세요.
도구 출력에는 main_category와 confidence만 포함하세요. main_category는 24개 공식 카테고리 중 하나이고, confidence는 0에서 1 사이 숫자입니다.
""".strip()


OFFICIAL_LABELS = [
    "구이류",
    "국류",
    "기타",
    "만두류",
    "면류",
    "무침류",
    "반찬류",
    "밥류",
    "복합메뉴",
    "볶음류",
    "부침류",
    "비가열류(생식)",
    "사이드메뉴",
    "소수류",
    "외국식",
    "음료·차류",
    "제과류",
    "제빵류",
    "조림류",
    "주류",
    "죽류",
    "찜류",
    "탕·찌개·전골류",
    "튀김류",
]


PREDICTION_COLUMNS = [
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

METRIC_COLUMNS = [
    "n",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "balanced_accuracy",
    "invalid_n",
    "invalid_rate",
    "api_error_n",
    "api_error_rate",
    "confidence_invalid_n",
    "confidence_invalid_rate",
]

EXPERIMENT_CONFIG_COLUMNS = ["parameter", "value"]


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def validate_confidence(value: Any) -> tuple[Any, int, str]:
    if value is None:
        return value, 0, "missing_confidence"
    if isinstance(value, bool) or not isinstance(value, Real):
        return value, 0, "nonnumeric_confidence"
    confidence = float(value)
    if not np.isfinite(confidence):
        return value, 0, "nonfinite_confidence"
    if confidence < 0 or confidence > 1:
        return value, 0, "out_of_range_confidence"
    return value, 1, ""


def read_claude_api_key() -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
    if api_key:
        return api_key.strip()

    if API_KEY_FILE.exists():
        for line in API_KEY_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("ANTHROPIC_API_KEY=") or line.startswith("CLAUDE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
                if key:
                    return key
            if line.startswith("sk-ant-"):
                return line.strip().strip("\"'")

    raise RuntimeError(
        f"Claude API key not found. Set ANTHROPIC_API_KEY/CLAUDE_API_KEY or check {API_KEY_FILE}"
    )


def read_main_set() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file does not exist: {INPUT_FILE}")
    return pd.read_excel(INPUT_FILE, sheet_name=0)


def validate_main_set(df: pd.DataFrame) -> list[str]:
    required_cols = {ROW_ID_COL, GOLD_COL, MENU_NAME_COL}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise RuntimeError(f"Missing required columns: {sorted(missing_cols)}")
    if len(df) != EXPECTED_MAIN_N:
        raise RuntimeError(f"Expected main-set N={EXPECTED_MAIN_N}, found N={len(df)}")
    if df[ROW_ID_COL].isna().any():
        raise RuntimeError(f"{ROW_ID_COL} contains missing values.")
    if df[ROW_ID_COL].duplicated().any():
        raise RuntimeError(f"{ROW_ID_COL} must be unique.")
    if df[GOLD_COL].isna().any():
        raise RuntimeError(f"{GOLD_COL} contains missing values.")

    labels = sorted(df[GOLD_COL].unique().tolist())
    if len(labels) != EXPECTED_CATEGORY_N:
        raise RuntimeError(f"Expected {EXPECTED_CATEGORY_N} categories, found {len(labels)}")
    if set(labels) != set(OFFICIAL_LABELS):
        missing = sorted(set(OFFICIAL_LABELS) - set(labels))
        extra = sorted(set(labels) - set(OFFICIAL_LABELS))
        raise RuntimeError(
            f"Main-set labels do not match OFFICIAL_LABELS. Missing: {missing}; Extra: {extra}"
        )

    print("Main-set integrity check: PASS")
    print(f"Rows: {len(df)} (expected {EXPECTED_MAIN_N})")
    print(f"Categories: {len(labels)}")
    print("Input features: menu_name only")
    print("Shot setting: 0-shot")
    return labels


def build_prompt(target_row: pd.Series) -> str:
    target_menu = normalize_text(target_row[MENU_NAME_COL])
    return USER_PROMPT_TEMPLATE.format(
        demonstrations="",
        menu_name=target_menu,
    )


def structured_output_parameters(labels: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "main_category": {
                "type": "string",
                "enum": labels,
                "description": "Predicted category; must be one of the predefined labels.",
            },
            "confidence": {
                "type": "number",
                "description": "Model confidence score from 0 to 1.",
            },
        },
        "required": ["main_category", "confidence"],
        "additionalProperties": False,
    }


def make_claude_classification_tool(labels: list[str]) -> dict[str, Any]:
    return {
        "name": "classify_menu",
        "description": "Return the predicted Korean menu main category and confidence.",
        "input_schema": structured_output_parameters(labels),
        "strict": CLAUDE_STRICT_TOOL_USE,
    }


def extract_tool_prediction(response: Any) -> tuple[str, Any, int, str]:
    for block in getattr(response, "content", []) or []:
        block_type = getattr(block, "type", None)
        block_name = getattr(block, "name", None)
        if block_type == "tool_use" and block_name == "classify_menu":
            tool_input = getattr(block, "input", None) or {}
            if isinstance(tool_input, Mapping):
                confidence, confidence_valid, confidence_failure = validate_confidence(tool_input.get("confidence"))
                return normalize_text(tool_input.get("main_category", "")), confidence, confidence_valid, confidence_failure
            try:
                tool_input_dict = dict(tool_input)
            except (TypeError, ValueError):
                return "", pd.NA, 0, "parse_error"
            confidence, confidence_valid, confidence_failure = validate_confidence(tool_input_dict.get("confidence"))
            return normalize_text(tool_input_dict.get("main_category", "")), confidence, confidence_valid, confidence_failure
    return "", pd.NA, 0, "empty_response"


def call_llm_with_retry(client: Anthropic, model: str, prompt: str, labels: list[str]) -> tuple[str, Any, int, str]:
    last_error: Exception | None = None
    last_failure_type = "empty_response"
    last_raw_output = ""
    last_confidence: Any = pd.NA
    last_confidence_valid = 0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=CLAUDE_MAX_TOKENS,
                temperature=CLAUDE_TEMPERATURE,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                tools=[make_claude_classification_tool(labels)],
                tool_choice={"type": "tool", "name": "classify_menu"},
            )
            raw_output, confidence, confidence_valid, failure_type = extract_tool_prediction(response)
            last_raw_output = raw_output
            last_confidence = confidence
            last_confidence_valid = confidence_valid
            if raw_output in labels and confidence_valid:
                return raw_output, confidence, confidence_valid, ""
            if raw_output and raw_output not in labels:
                last_failure_type = "invalid_label"
            else:
                last_failure_type = failure_type or "empty_response"
            last_error = RuntimeError(last_failure_type)
        except Exception as exc:
            last_error = exc
            last_failure_type = "request_error"
            last_raw_output = ""
            last_confidence = pd.NA
            last_confidence_valid = 0
            print(f"API error on attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_SLEEP_SECONDS * attempt)

    print(f"API request failed after {MAX_RETRIES} attempts: {last_error}")
    return last_raw_output, last_confidence, last_confidence_valid, last_failure_type


def parse_prediction(raw_output: str, official_labels: list[str]) -> tuple[str, bool]:
    cleaned = normalize_text(raw_output).strip("`'\"“”‘’").rstrip(".。").strip()
    if cleaned in official_labels:
        return cleaned, True
    return "__INVALID__", False


def deduplicate_predictions_keep_last(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    predictions = predictions[PREDICTION_COLUMNS].copy()
    predictions["_sample_id_as_str"] = predictions["sample_id"].astype(str)
    predictions = predictions.drop_duplicates(subset=["_sample_id_as_str"], keep="last")
    predictions = predictions.drop(columns=["_sample_id_as_str"])
    return predictions.reset_index(drop=True)


def config_values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (int, float)):
        try:
            return float(actual) == float(expected)
        except (TypeError, ValueError):
            return False
    return normalize_text(actual) == normalize_text(expected)


def validate_existing_experiment_config(df: pd.DataFrame, model: str) -> None:
    try:
        config = pd.read_excel(RESULTS_FILE, sheet_name="experiment_config")
    except ValueError as exc:
        raise RuntimeError(
            f"Existing results file has no experiment_config sheet. Archive/delete it before resuming: {RESULTS_FILE}"
        ) from exc
    if not {"parameter", "value"}.issubset(config.columns):
        raise RuntimeError("Existing experiment_config sheet must contain parameter and value columns.")

    actual = dict(zip(config["parameter"].astype(str), config["value"]))
    expected = {
        "evaluation_stage": "main_evaluation",
        "shot": 0,
        "main_n": len(df),
        "categories": df[GOLD_COL].nunique(),
        "input_file": str(INPUT_FILE),
        "model": model,
        "temperature": CLAUDE_TEMPERATURE,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "structured_output": "tool: classify_menu(main_category enum, confidence)",
        "structured_output_strict": CLAUDE_STRICT_TOOL_USE,
        "input_features": "menu_name_only",
        "prompt_source": "hardcoded_in_script",
    }
    mismatches = [
        key
        for key, expected_value in expected.items()
        if key not in actual or not config_values_match(actual[key], expected_value)
    ]
    if mismatches:
        raise RuntimeError(
            f"Existing results file was produced under different experiment settings: {mismatches}. "
            f"Archive/delete it before resuming: {RESULTS_FILE}"
        )


def load_existing_predictions(df: pd.DataFrame, model: str) -> pd.DataFrame:
    if not RESULTS_FILE.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    validate_existing_experiment_config(df, model)
    try:
        existing = pd.read_excel(RESULTS_FILE, sheet_name="predictions")
    except ValueError:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    missing_cols = [col for col in PREDICTION_COLUMNS if col not in existing.columns]
    if missing_cols:
        raise RuntimeError(f"Existing results file misses prediction columns: {missing_cols}")
    return deduplicate_predictions_keep_last(existing[PREDICTION_COLUMNS].copy())


def completed_successful_sample_ids(existing_predictions: pd.DataFrame) -> set[str]:
    if existing_predictions.empty:
        return set()
    failure_type = existing_predictions["failure_type"].fillna("")
    completed = existing_predictions[~failure_type.isin(RETRYABLE_FAILURE_TYPES)]
    return set(completed["sample_id"].astype(str).tolist())


def validate_existing_predictions(predictions: pd.DataFrame, labels: list[str]) -> None:
    if predictions.empty:
        return
    for col in ["correct", "error_yn", "valid_label", "api_error"]:
        if not predictions[col].isin([0, 1, True, False]).all():
            raise RuntimeError(f"Column {col} must contain only 0/1 values.")
    allowed_failure_types = {"", "request_error", "empty_response", "parse_error", "invalid_label"} | CONFIDENCE_FAILURE_TYPES
    if not predictions["failure_type"].fillna("").isin(allowed_failure_types).all():
        raise RuntimeError(f"failure_type must be one of {sorted(allowed_failure_types)}.")
    if not predictions["confidence_valid"].isin([0, 1, True, False]).all():
        raise RuntimeError("Column confidence_valid must contain only 0/1 values.")
    illegal_valid_predictions = predictions[
        (predictions["valid_label"] == 1) & (~predictions["predicted_label"].isin(labels))
    ]
    if not illegal_valid_predictions.empty:
        raise RuntimeError("Existing predictions contain valid_label=1 but predicted_label is not official.")


def make_metrics(predictions: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    gold = predictions["gold_label"].to_numpy()
    pred = predictions["predicted_label"].to_numpy()
    invalid_n = int((predictions["valid_label"] == 0).sum())
    api_error_n = int((predictions["api_error"] == 1).sum())
    confidence_invalid_n = int((predictions["confidence_valid"] == 0).sum())
    row = {
        "n": len(predictions),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "macro_precision": precision_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(gold, pred, labels=labels, average="weighted", zero_division=0),
        "balanced_accuracy": recall_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "invalid_n": invalid_n,
        "invalid_rate": invalid_n / len(predictions),
        "api_error_n": api_error_n,
        "api_error_rate": api_error_n / len(predictions),
        "confidence_invalid_n": confidence_invalid_n,
        "confidence_invalid_rate": confidence_invalid_n / len(predictions),
    }
    return pd.DataFrame([row], columns=METRIC_COLUMNS)


def make_confusion_pairs(predictions: pd.DataFrame) -> pd.DataFrame:
    errors = predictions[predictions["error_yn"] == 1].copy()
    if errors.empty:
        return pd.DataFrame(columns=["gold_label", "predicted_label", "n"])
    return (
        errors.groupby(["gold_label", "predicted_label"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .reset_index(drop=True)
    )


def make_experiment_config(df: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = [
        {"parameter": "evaluation_stage", "value": "main_evaluation"},
        {"parameter": "shot", "value": 0},
        {"parameter": "main_n", "value": len(df)},
        {"parameter": "categories", "value": df[GOLD_COL].nunique()},
        {"parameter": "input_file", "value": str(INPUT_FILE)},
        {"parameter": "model", "value": model},
        {"parameter": "temperature", "value": CLAUDE_TEMPERATURE},
        {"parameter": "max_tokens", "value": CLAUDE_MAX_TOKENS},
        {"parameter": "structured_output", "value": "tool: classify_menu(main_category enum, confidence)"},
        {"parameter": "structured_output_strict", "value": CLAUDE_STRICT_TOOL_USE},
        {"parameter": "input_features", "value": "menu_name_only"},
        {"parameter": "prompt_source", "value": "hardcoded_in_script"},
    ]
    return pd.DataFrame(rows, columns=EXPERIMENT_CONFIG_COLUMNS)


def write_results(predictions: pd.DataFrame, labels: list[str], source_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = deduplicate_predictions_keep_last(predictions)
    predictions = predictions.sort_values("sample_id").reset_index(drop=True)
    metrics = make_metrics(predictions, labels)
    confusion_pairs = make_confusion_pairs(predictions)
    model = os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    config = make_experiment_config(source_df, model)

    try:
        with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as writer:
            predictions.to_excel(writer, index=False, sheet_name="predictions")
            metrics.to_excel(writer, index=False, sheet_name="metrics")
            confusion_pairs.to_excel(writer, index=False, sheet_name="confusion_pairs")
            config.to_excel(writer, index=False, sheet_name="experiment_config")
    except PermissionError as exc:
        raise PermissionError(f"Please close the open Excel file before saving: {RESULTS_FILE}") from exc


def validate_final_prediction_coverage(predictions: pd.DataFrame, expected_n: int) -> None:
    if len(predictions) != expected_n:
        raise RuntimeError(f"Predictions are incomplete. Expected {expected_n}, found {len(predictions)}.")
    if predictions["sample_id"].nunique() != expected_n:
        raise RuntimeError("Each main-set sample must appear once.")
    confidence_valid_n = int((predictions["confidence_valid"] == 1).sum())
    print("Final prediction coverage check: PASS")
    print(f"Valid confidence count: {confidence_valid_n}")


def run_main_evaluation(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    model = os.environ.get("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)
    client = Anthropic(api_key=read_claude_api_key())

    existing_predictions = load_existing_predictions(df, model)
    validate_existing_predictions(existing_predictions, labels)
    completed_ids = completed_successful_sample_ids(existing_predictions)
    rows: list[dict[str, Any]] = existing_predictions.to_dict("records")
    new_calls_since_save = 0

    print(f"Planned predictions: {len(df)}")
    print(f"Already completed successful predictions: {len(completed_ids)}")

    for _, target_row in df.sort_values(ROW_ID_COL).iterrows():
        sample_id = target_row[ROW_ID_COL]
        if str(sample_id) in completed_ids:
            continue

        prompt = build_prompt(target_row)
        raw_output, confidence, confidence_valid, failure_type = call_llm_with_retry(client, model, prompt, labels)
        api_error = failure_type == "request_error"

        if api_error:
            predicted_label = "__INVALID__"
            valid_label = 0
        else:
            predicted_label, valid_label_bool = parse_prediction(raw_output, labels)
            valid_label = int(valid_label_bool)
            if not valid_label_bool and not failure_type:
                failure_type = "invalid_label"

        correct = int(valid_label == 1 and predicted_label == target_row[GOLD_COL])
        error_yn = int(correct == 0)
        rows.append(
            {
                "sample_id": sample_id,
                "menu_name": normalize_text(target_row[MENU_NAME_COL]),
                "gold_label": target_row[GOLD_COL],
                "predicted_label": predicted_label,
                "confidence": confidence,
                "confidence_valid": confidence_valid,
                "correct": correct,
                "error_yn": error_yn,
                "valid_label": valid_label,
                "api_error": int(api_error),
                "failure_type": failure_type,
            }
        )

        if failure_type not in RETRYABLE_FAILURE_TYPES:
            completed_ids.add(str(sample_id))
        new_calls_since_save += 1

        completed_or_recorded = len(rows)
        if completed_or_recorded == 1 or completed_or_recorded % PROGRESS_PRINT_EVERY == 0:
            print(f"Progress: {completed_or_recorded}/{len(df)}")

        if new_calls_since_save >= SAVE_EVERY_N_CALLS:
            current_predictions = deduplicate_predictions_keep_last(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))
            write_results(current_predictions, labels, df)
            new_calls_since_save = 0

        time.sleep(REQUEST_SLEEP_SECONDS)

    predictions = deduplicate_predictions_keep_last(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))
    write_results(predictions, labels, df)
    return predictions


def print_metrics(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        print("No metrics to print.")
        return
    row = metrics.iloc[0]
    print("")
    print("n | accuracy | macro_f1 | macro_precision | macro_recall | weighted_f1 | balanced_accuracy | invalid_rate")
    print("-" * 108)
    print(
        f"{int(row['n'])} | "
        f"{row['accuracy']:.3f} | "
        f"{row['macro_f1']:.3f} | "
        f"{row['macro_precision']:.3f} | "
        f"{row['macro_recall']:.3f} | "
        f"{row['weighted_f1']:.3f} | "
        f"{row['balanced_accuracy']:.3f} | "
        f"{row['invalid_rate']:.3f}"
    )


def main() -> None:
    df = read_main_set()
    labels = validate_main_set(df)
    predictions = run_main_evaluation(df, labels)
    validate_final_prediction_coverage(predictions, expected_n=len(df))
    metrics = make_metrics(predictions, labels)
    print_metrics(metrics)
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
