"""
韩国菜单分类：Gemini 7-shot sensitivity analysis。

实验目的：
- 只使用 final_development_set_7shot_sensitivity.xlsx。
- 不读取 4700 条 main evaluation set。
- 在 development set 内使用 5 repeated stratified 3-fold CV。
- 比较 0/1/3/5/7-shot per class。
- 用 mean Macro-F1 作为主要 sensitivity analysis 指标。

核心设计：
- N_REPEATS = 5。
- N_FOLDS = 3。
- 每个 repeat 内，每个样本恰好进入一次 validation。
- 当前 fold 外的两个 folds 作为 demonstration candidate pool。
- demonstration 只能从当前 candidate pool 的同类别样本中抽取。
- 1/3/5/7-shot 使用同一套 nested demonstrations。
- invalid prediction 不删除，按错误预测处理。

输出：
- gemini_7shot_sensitivity_results.xlsx
  - predictions
  - repeat_results
  - final_summary
  - paired_differences

运行说明：
- 直接运行本脚本会调用 Gemini API。
- API key 不写死在代码里：优先读 GEMINI_API_KEY；否则读取 new_exam/api_key 中的 GEMINI_API_KEY。
"""

from __future__ import annotations

import os
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


# ===== 路径设置 =====
PROJECT_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = PROJECT_DIR / "development_sampling_shot_experiments"
SENSITIVITY_DIR = WORK_DIR / "1-7_shot_exam"
INPUT_FILE = SENSITIVITY_DIR / "outputs" / "final_development_set_7shot_sensitivity.xlsx"
OUTPUT_DIR = SENSITIVITY_DIR / "outputs" / "gemini_7shot_sensitivity"
RESULTS_FILE = OUTPUT_DIR / "gemini_7shot_sensitivity_results.xlsx"
DEMO_PLAN_FILE = OUTPUT_DIR / "gemini_7shot_sensitivity_demo_plan.xlsx"
API_KEY_FILE = PROJECT_DIR / "new_exam" / "api_key"


# ===== 数据列设置 =====
ROW_ID_COL = "sample_row_id"
DV_COL = "gold_main_category_final"
MENU_NAME_COL = "menu_name"


# ===== 实验参数 =====
EXPECTED_N = 426
EXPECTED_CATEGORY_N = 24
MIN_N_PER_CATEGORY = 11
N_REPEATS = 5
N_FOLDS = 3
SHOT_SETTINGS = [0, 1, 3, 5, 7]
MAX_SHOT = 7
BASE_RANDOM_SEED = 42


# ===== API 参数 =====
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TEMPERATURE = 0.0
GEMINI_CANDIDATE_COUNT = 1
GEMINI_MAX_OUTPUT_TOKENS = 60
GEMINI_RESPONSE_MIME_TYPE = "text/plain"
GEMINI_GENERATION_SEED = 42
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2.0
REQUEST_SLEEP_SECONDS = 0.2
SAVE_EVERY_N_CALLS = 25
PROGRESS_PRINT_EVERY = 50
INTERIM_METRIC_PRINT_EVERY = 1000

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
JSON, confidence, reason, 설명 문장, 추가 단어는 출력하지 마세요.
""".strip()


DEMO_TEMPLATE = """{menu_name} -> {label}"""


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
    "repeat",
    "fold",
    "shot",
    "sample_id",
    "gold_label",
    "predicted_label",
    "correct",
    "valid_label",
    "api_error",
]

REPEAT_RESULT_COLUMNS = [
    "shot",
    "repeat",
    "n",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "balanced_accuracy",
    "invalid_n",
    "invalid_rate",
]

FINAL_SUMMARY_COLUMNS = [
    "shot",
    "mean_accuracy",
    "sd_accuracy",
    "mean_macro_f1",
    "sd_macro_f1",
    "mean_macro_precision",
    "sd_macro_precision",
    "mean_macro_recall",
    "sd_macro_recall",
    "mean_weighted_f1",
    "sd_weighted_f1",
    "mean_balanced_accuracy",
    "sd_balanced_accuracy",
    "invalid_rate",
    "delta_accuracy_key_comparison",
    "delta_macro_f1_key_comparison",
    "numerically_best_shot",
]

EXPERIMENT_CONFIG_COLUMNS = [
    "parameter",
    "value",
]

PAIRED_DIFFERENCE_COLUMNS = [
    "repeat",
    "macro_f1_0shot",
    "macro_f1_1shot",
    "macro_f1_3shot",
    "macro_f1_5shot",
    "macro_f1_7shot",
    "accuracy_0shot",
    "accuracy_1shot",
    "accuracy_3shot",
    "accuracy_5shot",
    "accuracy_7shot",
    "delta_macro_f1_1_vs_0",
    "delta_macro_f1_3_vs_1",
    "delta_macro_f1_5_vs_3",
    "delta_macro_f1_7_vs_5",
    "delta_accuracy_1_vs_0",
    "delta_accuracy_3_vs_1",
    "delta_accuracy_5_vs_3",
    "delta_accuracy_7_vs_5",
]


def normalize_text(value: Any) -> str:
    # 中文说明：统一文本格式，只做首尾空格和 Unicode normalization。
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def read_gemini_api_key() -> str:
    # 中文说明：API key 不写死；优先读环境变量，否则读本地 api_key 文件中的 GEMINI_API_KEY。
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        return api_key.strip()

    if API_KEY_FILE.exists():
        for line in API_KEY_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
                if key:
                    return key

    raise RuntimeError(f"Gemini API key not found. Set GEMINI_API_KEY or check {API_KEY_FILE}")


def read_development_set() -> pd.DataFrame:
    # 只读取 final_development_set.xlsx；本脚本绝不读取 main evaluation set。
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file does not exist: {INPUT_FILE}")
    return pd.read_excel(INPUT_FILE, sheet_name=0)


def validate_development_set(df: pd.DataFrame) -> list[str]:
    # 检查 N、类别数、每类最小样本数和唯一 sample_id。
    required_cols = {ROW_ID_COL, DV_COL, MENU_NAME_COL}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise RuntimeError(f"Missing required columns: {sorted(missing_cols)}")

    if len(df) != EXPECTED_N:
        raise RuntimeError(f"Expected N={EXPECTED_N}, found N={len(df)}")
    if df[ROW_ID_COL].isna().any():
        raise RuntimeError(f"{ROW_ID_COL} contains missing values.")
    if df[ROW_ID_COL].duplicated().any():
        raise RuntimeError(f"{ROW_ID_COL} must be unique.")
    if df[DV_COL].isna().any():
        raise RuntimeError(f"{DV_COL} contains missing values.")

    category_counts = df[DV_COL].value_counts()
    if len(category_counts) != EXPECTED_CATEGORY_N:
        raise RuntimeError(f"Expected {EXPECTED_CATEGORY_N} categories, found {len(category_counts)}")
    if int(category_counts.min()) < MIN_N_PER_CATEGORY:
        raise RuntimeError(f"Each category must have at least {MIN_N_PER_CATEGORY} samples.")

    labels = sorted(df[DV_COL].unique().tolist())

    if set(labels) != set(OFFICIAL_LABELS):
        missing = sorted(set(OFFICIAL_LABELS) - set(labels))
        extra = sorted(set(labels) - set(OFFICIAL_LABELS))
        raise RuntimeError(
            f"Development labels do not match OFFICIAL_LABELS. "
            f"Missing: {missing}; Extra: {extra}"
        )

    print("Development set check: PASS")
    print(f"Rows: {len(df)}")
    print(f"Categories: {len(labels)}")
    print(f"Minimum rows per category: {int(category_counts.min())}")
    print("Main evaluation set was not used.")
    return labels


def split_seed(repeat_id: int) -> int:
    # 中文说明：每个 repeat 使用固定但不同的 seed，保证可复现。
    return BASE_RANDOM_SEED + repeat_id


def demo_seed(repeat_id: int, fold_id: int) -> int:
    # 中文说明：每个 repeat/fold 的 demo 抽样使用固定 seed，和 split seed 分开。
    return BASE_RANDOM_SEED + 10000 + repeat_id * 100 + fold_id


def generate_one_repeat_folds(df: pd.DataFrame, labels: list[str], repeat_id: int) -> dict[int, set[Any]]:
    # 中文说明：在每个类别内部打乱并切成 3 folds，确保每个 fold 都有每个类别。
    rng = np.random.default_rng(split_seed(repeat_id))
    folds: dict[int, list[Any]] = {fold_id: [] for fold_id in range(1, N_FOLDS + 1)}

    for label in labels:
        class_ids = df.loc[df[DV_COL] == label, ROW_ID_COL].to_numpy()
        shuffled_ids = rng.permutation(class_ids)
        class_folds = np.array_split(shuffled_ids, N_FOLDS)
        for fold_index, fold_ids in enumerate(class_folds, start=1):
            folds[fold_index].extend(fold_ids.tolist())

    return {fold_id: set(row_ids) for fold_id, row_ids in folds.items()}


def generate_all_splits(df: pd.DataFrame, labels: list[str]) -> dict[int, dict[int, dict[str, set[Any]]]]:
    # 中文说明：生成 5 repeats x 3 folds；每个 repeat 内每个样本恰好 validation 一次。
    all_splits: dict[int, dict[int, dict[str, set[Any]]]] = {}
    all_ids = set(df[ROW_ID_COL].tolist())

    for repeat_id in range(1, N_REPEATS + 1):
        folds = generate_one_repeat_folds(df, labels, repeat_id)
        validation_union: set[Any] = set()
        all_splits[repeat_id] = {}

        for fold_id in range(1, N_FOLDS + 1):
            validation_ids = folds[fold_id]
            candidate_ids = all_ids - validation_ids
            all_splits[repeat_id][fold_id] = {
                "candidate_ids": candidate_ids,
                "validation_ids": validation_ids,
            }
            validation_union.update(validation_ids)

        if validation_union != all_ids:
            raise RuntimeError(f"Repeat {repeat_id}: not every sample appears exactly once as validation.")
        if sum(len(folds[fold_id]) for fold_id in folds) != len(all_ids):
            raise RuntimeError(f"Repeat {repeat_id}: validation folds do not partition the dataset.")

    return all_splits


def sample_nested_demonstrations(
    df: pd.DataFrame,
    labels: list[str],
    candidate_ids: set[Any],
    seed: int,
) -> dict[str, list[Any]]:
    # 中文说明：每类从 candidate pool 抽 5 条；k-shot 使用前 k 条，形成 nested demos。
    rng = np.random.default_rng(seed)
    candidate_df = df[df[ROW_ID_COL].isin(candidate_ids)]
    demo_plan: dict[str, list[Any]] = {}

    for label in labels:
        pool_ids = candidate_df.loc[candidate_df[DV_COL] == label, ROW_ID_COL].to_numpy()
        if len(pool_ids) < MAX_SHOT:
            raise RuntimeError(f"Category {label} has fewer than {MAX_SHOT} candidate samples.")
        demo_plan[label] = rng.choice(pool_ids, size=MAX_SHOT, replace=False).tolist()

    return demo_plan


def build_all_demo_plans(
    df: pd.DataFrame,
    labels: list[str],
    splits: dict[int, dict[int, dict[str, set[Any]]]],
) -> dict[int, dict[int, dict[str, list[Any]]]]:
    # 中文说明：为每个 repeat/fold 生成一套 7-shot nested demo plan。
    demo_plans: dict[int, dict[int, dict[str, list[Any]]]] = {}
    for repeat_id, repeat_splits in splits.items():
        demo_plans[repeat_id] = {}
        for fold_id, split in repeat_splits.items():
            demo_plans[repeat_id][fold_id] = sample_nested_demonstrations(
                df,
                labels,
                split["candidate_ids"],
                seed=demo_seed(repeat_id, fold_id),
            )
    return demo_plans


def validate_split_and_demo_integrity(
    df: pd.DataFrame,
    labels: list[str],
    splits: dict[int, dict[int, dict[str, set[Any]]]],
    demo_plans: dict[int, dict[int, dict[str, list[Any]]]],
) -> None:
    # 中文说明：LLM 调用前统一检查 split、demo、类别和 leakage。
    all_ids = set(df[ROW_ID_COL].tolist())

    for repeat_id, repeat_splits in splits.items():
        repeat_validation_counts: dict[Any, int] = {row_id: 0 for row_id in all_ids}

        for fold_id, split in repeat_splits.items():
            candidate_ids = split["candidate_ids"]
            validation_ids = split["validation_ids"]

            if candidate_ids.intersection(validation_ids):
                raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}: candidate/validation overlap.")
            if candidate_ids | validation_ids != all_ids:
                raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}: split does not cover all rows.")

            validation_df = df[df[ROW_ID_COL].isin(validation_ids)]
            if set(validation_df[DV_COL].unique().tolist()) != set(labels):
                raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}: validation misses category.")

            candidate_df = df[df[ROW_ID_COL].isin(candidate_ids)]
            candidate_counts = candidate_df[DV_COL].value_counts()
            if len(candidate_counts) != len(labels) or int(candidate_counts.min()) < MAX_SHOT:
                raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}: candidate cannot support {MAX_SHOT}-shot.")

            for row_id in validation_ids:
                repeat_validation_counts[row_id] += 1

            demo_plan = demo_plans[repeat_id][fold_id]
            for label in labels:
                demo_ids = demo_plan[label]
                if len(demo_ids) != MAX_SHOT:
                    raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}, {label}: wrong demo count.")
                if len(demo_ids) != len(set(demo_ids)):
                    raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}, {label}: duplicated demos.")
                if not set(demo_ids).issubset(candidate_ids):
                    raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}, {label}: demo not in candidate.")
                if set(demo_ids).intersection(validation_ids):
                    raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}, {label}: demo/validation overlap.")

                demo_labels = df.loc[df[ROW_ID_COL].isin(demo_ids), DV_COL].tolist()
                if any(demo_label != label for demo_label in demo_labels):
                    raise RuntimeError(f"Repeat {repeat_id}, fold {fold_id}, {label}: wrong demo category.")

        if any(count != 1 for count in repeat_validation_counts.values()):
            raise RuntimeError(f"Repeat {repeat_id}: each sample must be validation exactly once.")

    print("Split and demonstration integrity check: PASS")
    print(f"Splits: {N_REPEATS} repeats x {N_FOLDS} folds = {N_REPEATS * N_FOLDS}")
    print(f"Shot settings: {SHOT_SETTINGS}")


def get_demo_ids_for_shot(demo_plan: dict[str, list[Any]], labels: list[str], shot: int) -> dict[str, list[Any]]:
    # 中文说明：0-shot 不提供 demo；k-shot 使用 nested 7-demo plan 的前 k 条。
    if shot == 0:
        return {label: [] for label in labels}
    return {label: demo_plan[label][:shot] for label in labels}


def assert_target_gold_label_not_in_prompt_features(menu_name: str) -> None:
    # 中文说明：target prompt 的输入特征只允许 menu_name，不允许 gold label 字段混入。
    target_feature_text = f"menu_name: {menu_name}".lower()
    forbidden_terms = [
        DV_COL.lower(),
        "gold_label",
        "gold category",
        "correct category",
        "label:",
    ]
    if any(term in target_feature_text for term in forbidden_terms):
        raise RuntimeError("Potential target gold-label leakage in prompt features.")


def build_prompt(
    df_by_id: pd.DataFrame,
    labels: list[str],
    demos_by_category: dict[str, list[Any]],
    target_row: pd.Series,
    user_prompt_template: str,
    demo_template: str,
) -> str:
    # 中文说明：构建 prompt；demo 允许带 label，target 绝不带 gold label。
    label_text = "\n".join(labels)
    demo_ids: list[Any] = []
    for label in labels:
        demo_ids.extend(demos_by_category[label])

    demo_text = ""
    if demo_ids:
        demo_rows = df_by_id.loc[demo_ids]
        demo_text = "\n".join(
            demo_template.format(
                menu_name=normalize_text(row[MENU_NAME_COL]),
                label=normalize_text(row[DV_COL]),
            )
            for _, row in demo_rows.iterrows()
        )

    target_menu = normalize_text(target_row[MENU_NAME_COL])
    assert_target_gold_label_not_in_prompt_features(target_menu)

    return user_prompt_template.format(
        labels=label_text,
        demonstrations=demo_text,
        menu_name=target_menu,
    )


def extract_response_text(response: Any) -> str:
    # 中文说明：只提取 Gemini generate_content response 的最终文本。
    response_text = getattr(response, "text", None)
    if response_text:
        return str(response_text).strip()

    texts: list[str] = []
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            text = getattr(part, "text", None)
            if text:
                texts.append(str(text))
    return "\n".join(texts).strip()


def make_gemini_classification_tool(labels: list[str]) -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="classify_menu",
                description="Return the predicted Korean menu main category.",
                parameters={
                    "type": "object",
                    "properties": {
                        "main_category": {
                            "type": "string",
                            "enum": labels,
                            "description": "Predicted category; must be one of the predefined labels.",
                        },
                    },
                    "required": ["main_category"],
                },
            )
        ]
    )


def extract_tool_main_category(response: Any) -> str:
    function_calls = getattr(response, "function_calls", None) or []
    for function_call in function_calls:
        if getattr(function_call, "name", None) == "classify_menu":
            args = getattr(function_call, "args", None) or {}
            return normalize_text(args.get("main_category", ""))

    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            function_call = getattr(part, "function_call", None)
            if getattr(function_call, "name", None) == "classify_menu":
                args = getattr(function_call, "args", None) or {}
                return normalize_text(args.get("main_category", ""))

    return extract_response_text(response)


def make_gemini_generation_config(
    system_instruction: str | None = None,
    labels: list[str] | None = None,
) -> types.GenerateContentConfig:
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": GEMINI_TEMPERATURE,
        "candidate_count": GEMINI_CANDIDATE_COUNT,
        "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
        "seed": GEMINI_GENERATION_SEED,
    }
    if labels is not None:
        config_kwargs["tools"] = [make_gemini_classification_tool(labels)]
        config_kwargs["tool_config"] = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="ANY",
                allowed_function_names=["classify_menu"],
            )
        )
    else:
        config_kwargs["response_mime_type"] = GEMINI_RESPONSE_MIME_TYPE
    return types.GenerateContentConfig(**config_kwargs)


def check_gemini_api(client: genai.Client, model: str) -> None:
    # 中文说明：正式批量调用前先做一次最小 Gemini API 检查，失败就停止。
    try:
        response = client.models.generate_content(
            model=model,
            contents="Return exactly: OK",
            config=make_gemini_generation_config(),
        )
        output_text = extract_response_text(response)
        if normalize_text(output_text) != "OK":
            raise RuntimeError(f"Unexpected API check output: {output_text!r}")
        print(f"Gemini API check: PASS ({model})")
    except Exception as exc:
        print(f"Gemini API check: FAIL ({type(exc).__name__}: {exc})")
        raise


def call_llm_with_retry(
    client: genai.Client,
    model: str,
    system_prompt: str,
    prompt: str,
    labels: list[str],
) -> tuple[str, bool]:
    # 中文说明：只对 API/网络/空输出失败 retry；不会因为预测错误或 invalid label retry。
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=make_gemini_generation_config(system_instruction=system_prompt, labels=labels),
            )
            raw_output = extract_tool_main_category(response)
            if raw_output:
                return raw_output, False
            last_error = RuntimeError("empty_response")
        except Exception as exc:
            last_error = exc
            print(f"API error on attempt {attempt}/{MAX_RETRIES}: {type(exc).__name__}: {exc}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_SLEEP_SECONDS * attempt)

    print(f"API request failed after {MAX_RETRIES} attempts: {last_error}")
    return "", True


def parse_prediction(raw_output: str, official_labels: list[str]) -> tuple[str, bool]:
    # 中文说明：严格解析；只做允许的清洗，不做模糊匹配或自动纠正。
    cleaned = normalize_text(raw_output).strip("`'\"“”‘’").rstrip(".。").strip()
    if cleaned in official_labels:
        return cleaned, True
    return "__INVALID__", False


def make_request_key(repeat_id: int, fold_id: int, shot: int, sample_id: Any) -> tuple[int, int, int, str]:
    # 中文说明：用 repeat/fold/shot/sample_id 判断某次请求是否已经成功完成。
    return int(repeat_id), int(fold_id), int(shot), str(sample_id)


def deduplicate_predictions_keep_last(predictions: pd.DataFrame) -> pd.DataFrame:
    # 中文说明：断点续跑时，同一请求可能先 API error 后成功；只保留最后一次记录。
    if predictions.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    predictions = predictions[PREDICTION_COLUMNS].copy()
    predictions["_sample_id_as_str"] = predictions["sample_id"].astype(str)
    predictions = predictions.drop_duplicates(
        subset=["repeat", "fold", "shot", "_sample_id_as_str"],
        keep="last",
    )
    predictions = predictions.drop(columns=["_sample_id_as_str"])
    return predictions.reset_index(drop=True)


def load_existing_predictions() -> pd.DataFrame:
    # 中文说明：读取已有 predictions sheet，用于断点续跑。
    if not RESULTS_FILE.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    try:
        existing = pd.read_excel(RESULTS_FILE, sheet_name="predictions")
    except ValueError:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    missing_cols = [col for col in PREDICTION_COLUMNS if col not in existing.columns]
    if missing_cols:
        raise RuntimeError(f"Existing results file misses prediction columns: {missing_cols}")
    return deduplicate_predictions_keep_last(existing[PREDICTION_COLUMNS].copy())


def completed_successful_request_keys(existing_predictions: pd.DataFrame) -> set[tuple[int, int, int, str]]:
    # 中文说明：只跳过 api_error=False 的已完成请求；API error 行下次运行会重新尝试。
    if existing_predictions.empty:
        return set()
    completed = existing_predictions[existing_predictions["api_error"] == 0]
    return {
        make_request_key(row["repeat"], row["fold"], row["shot"], row["sample_id"])
        for _, row in completed.iterrows()
    }


def planned_prediction_count() -> int:
    # 中文说明：5 repeats 中每个样本每个 shot 会被验证一次。
    return EXPECTED_N * N_REPEATS * len(SHOT_SETTINGS)


def make_repeat_results(predictions: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    # 中文说明：每个 repeat 内合并 3 folds 的 out-of-fold predictions 后计算指标。
    rows: list[dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame(columns=REPEAT_RESULT_COLUMNS)

    for shot in SHOT_SETTINGS:
        shot_rows = predictions[predictions["shot"] == shot].copy()
        for repeat_id in range(1, N_REPEATS + 1):
            group = shot_rows[shot_rows["repeat"] == repeat_id].copy()
            if group.empty:
                continue
            gold = group["gold_label"].to_numpy()
            pred = group["predicted_label"].to_numpy()
            invalid_n = int((group["valid_label"] == 0).sum())

            rows.append(
                {
                    "shot": shot,
                    "repeat": repeat_id,
                    "n": len(group),
                    "accuracy": accuracy_score(gold, pred),
                    "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
                    "macro_precision": precision_score(gold, pred, labels=labels, average="macro", zero_division=0),
                    "macro_recall": recall_score(gold, pred, labels=labels, average="macro", zero_division=0),
                    "weighted_f1": f1_score(gold, pred, labels=labels, average="weighted", zero_division=0),
                    "balanced_accuracy": recall_score(gold, pred, labels=labels, average="macro", zero_division=0),
                    "invalid_n": invalid_n,
                    "invalid_rate": invalid_n / len(group),
                }
            )

    return pd.DataFrame(rows, columns=REPEAT_RESULT_COLUMNS)


def make_final_summary(repeat_results: pd.DataFrame) -> pd.DataFrame:
    # 中文说明：每个 shot 汇总 5 个 repeat-level 结果，并标记数值最高的 Macro-F1。
    rows: list[dict[str, Any]] = []
    if repeat_results.empty:
        return pd.DataFrame(columns=FINAL_SUMMARY_COLUMNS)

    mean_by_shot = repeat_results.groupby("shot")[["accuracy", "macro_f1"]].mean()
    best_shot = int(mean_by_shot["macro_f1"].idxmax())

    def safe_delta(metric: str, later_shot: int, earlier_shot: int) -> float:
        # 中文说明：中途保存时某些 shot 可能尚未完成；缺失时 delta 暂记为空。
        if later_shot not in mean_by_shot.index or earlier_shot not in mean_by_shot.index:
            return np.nan
        return float(mean_by_shot.loc[later_shot, metric] - mean_by_shot.loc[earlier_shot, metric])

    delta_accuracy = {
        1: safe_delta("accuracy", 1, 0),
        3: safe_delta("accuracy", 3, 1),
        5: safe_delta("accuracy", 5, 3),
        7: safe_delta("accuracy", 7, 5),
    }
    delta_macro_f1 = {
        1: safe_delta("macro_f1", 1, 0),
        3: safe_delta("macro_f1", 3, 1),
        5: safe_delta("macro_f1", 5, 3),
        7: safe_delta("macro_f1", 7, 5),
    }

    for shot in SHOT_SETTINGS:
        group = repeat_results[repeat_results["shot"] == shot]
        if group.empty:
            continue
        rows.append(
            {
                "shot": shot,
                "mean_accuracy": float(group["accuracy"].mean()),
                "sd_accuracy": float(group["accuracy"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_macro_f1": float(group["macro_f1"].mean()),
                "sd_macro_f1": float(group["macro_f1"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_macro_precision": float(group["macro_precision"].mean()),
                "sd_macro_precision": float(group["macro_precision"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_macro_recall": float(group["macro_recall"].mean()),
                "sd_macro_recall": float(group["macro_recall"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_weighted_f1": float(group["weighted_f1"].mean()),
                "sd_weighted_f1": float(group["weighted_f1"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_balanced_accuracy": float(group["balanced_accuracy"].mean()),
                "sd_balanced_accuracy": float(group["balanced_accuracy"].std(ddof=1)) if len(group) > 1 else 0.0,
                "invalid_rate": float(group["invalid_rate"].mean()),
                "delta_accuracy_key_comparison": delta_accuracy.get(shot, np.nan),
                "delta_macro_f1_key_comparison": delta_macro_f1.get(shot, np.nan),
                "numerically_best_shot": int(shot == best_shot),
            }
        )

    return pd.DataFrame(rows, columns=FINAL_SUMMARY_COLUMNS)


def make_experiment_config(df: pd.DataFrame, labels: list[str], model: str) -> pd.DataFrame:
    # 中文说明：把正式实验设置写入单独 sheet，方便论文和复现检查。
    category_counts = df[DV_COL].value_counts()
    rows = [
        {"parameter": "development_n", "value": len(df)},
        {"parameter": "categories", "value": len(labels)},
        {"parameter": "minimum_class_n", "value": int(category_counts.min())},
        {"parameter": "repeats", "value": N_REPEATS},
        {"parameter": "folds", "value": N_FOLDS},
        {"parameter": "shot_settings", "value": ",".join(map(str, SHOT_SETTINGS))},
        {"parameter": "max_shot", "value": MAX_SHOT},
        {"parameter": "base_random_seed", "value": BASE_RANDOM_SEED},
        {"parameter": "model", "value": model},
        {"parameter": "gemini_temperature", "value": GEMINI_TEMPERATURE},
        {"parameter": "gemini_candidate_count", "value": GEMINI_CANDIDATE_COUNT},
        {"parameter": "gemini_max_output_tokens", "value": GEMINI_MAX_OUTPUT_TOKENS},
        {"parameter": "gemini_generation_seed", "value": GEMINI_GENERATION_SEED},
        {"parameter": "structured_output", "value": "tool: classify_menu.main_category enum"},
        {"parameter": "input_features", "value": "menu_name_only"},
        {"parameter": "prompt_source", "value": "hardcoded_in_script"},
        {"parameter": "selection_metric", "value": "mean Macro-F1"},
        {"parameter": "main_evaluation_used", "value": False},
    ]
    return pd.DataFrame(rows, columns=EXPERIMENT_CONFIG_COLUMNS)


def make_paired_differences(repeat_results: pd.DataFrame) -> pd.DataFrame:
    # 中文说明：利用相同 5 repeated CV 结构，计算 repeat-level paired differences。
    if repeat_results.empty:
        return pd.DataFrame(columns=PAIRED_DIFFERENCE_COLUMNS)

    metric_by_repeat_shot = repeat_results.set_index(["repeat", "shot"])
    rows: list[dict[str, Any]] = []

    def safe_value(repeat_id: int, shot: int, metric: str) -> float:
        # 中文说明：中途保存时某个 repeat/shot 可能尚未完成；缺失时记为空。
        key = (repeat_id, shot)
        if key not in metric_by_repeat_shot.index:
            return np.nan
        return float(metric_by_repeat_shot.loc[key, metric])

    for repeat_id in range(1, N_REPEATS + 1):
        row: dict[str, Any] = {"repeat": repeat_id}
        for shot in SHOT_SETTINGS:
            row[f"macro_f1_{shot}shot"] = safe_value(repeat_id, shot, "macro_f1")
            row[f"accuracy_{shot}shot"] = safe_value(repeat_id, shot, "accuracy")

        row["delta_macro_f1_1_vs_0"] = row["macro_f1_1shot"] - row["macro_f1_0shot"]
        row["delta_macro_f1_3_vs_1"] = row["macro_f1_3shot"] - row["macro_f1_1shot"]
        row["delta_macro_f1_5_vs_3"] = row["macro_f1_5shot"] - row["macro_f1_3shot"]
        row["delta_macro_f1_7_vs_5"] = row["macro_f1_7shot"] - row["macro_f1_5shot"]
        row["delta_accuracy_1_vs_0"] = row["accuracy_1shot"] - row["accuracy_0shot"]
        row["delta_accuracy_3_vs_1"] = row["accuracy_3shot"] - row["accuracy_1shot"]
        row["delta_accuracy_5_vs_3"] = row["accuracy_5shot"] - row["accuracy_3shot"]
        row["delta_accuracy_7_vs_5"] = row["accuracy_7shot"] - row["accuracy_5shot"]
        rows.append(row)

    return pd.DataFrame(rows, columns=PAIRED_DIFFERENCE_COLUMNS)


def write_results(predictions: pd.DataFrame, labels: list[str], source_df: pd.DataFrame | None = None) -> None:
    # 中文说明：只写一个 Excel，包含正式结果与 paired difference，不输出 prompt/token/debug 表。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = deduplicate_predictions_keep_last(predictions)
    predictions = predictions.sort_values(["repeat", "fold", "shot", "sample_id"]).reset_index(drop=True)
    repeat_results = make_repeat_results(predictions, labels)
    final_summary = make_final_summary(repeat_results)
    paired_differences = make_paired_differences(repeat_results)
    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    config_df = make_experiment_config(source_df if source_df is not None else read_development_set(), labels, model)

    try:
        with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as writer:
            predictions.to_excel(writer, index=False, sheet_name="predictions")
            repeat_results.to_excel(writer, index=False, sheet_name="repeat_results")
            final_summary.to_excel(writer, index=False, sheet_name="final_summary")
            paired_differences.to_excel(writer, index=False, sheet_name="paired_differences")
            config_df.to_excel(writer, index=False, sheet_name="experiment_config")
    except PermissionError as exc:
        raise PermissionError(f"Please close the open Excel file before saving: {RESULTS_FILE}") from exc


def write_demo_plan_audit(
    df: pd.DataFrame,
    labels: list[str],
    demo_plans: dict[int, dict[int, dict[str, list[Any]]]],
) -> None:
    # 中文说明：单独保存每个 repeat/fold/shot 实际使用的 demonstration 样本，不写入正式结果 Excel。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_by_id = df.set_index(ROW_ID_COL, drop=False)
    rows: list[dict[str, Any]] = []

    for repeat_id in range(1, N_REPEATS + 1):
        for fold_id in range(1, N_FOLDS + 1):
            demo_plan = demo_plans[repeat_id][fold_id]
            for shot in SHOT_SETTINGS:
                if shot == 0:
                    continue
                for label in labels:
                    for demo_rank, sample_id in enumerate(demo_plan[label][:shot], start=1):
                        sample_row = df_by_id.loc[sample_id]
                        rows.append(
                            {
                                "repeat": repeat_id,
                                "fold": fold_id,
                                "shot": shot,
                                "category": label,
                                "demo_rank": demo_rank,
                                "sample_id": sample_id,
                                "menu_name": sample_row[MENU_NAME_COL],
                                "gold_label": sample_row[DV_COL],
                            }
                        )

    demo_plan_df = pd.DataFrame(
        rows,
        columns=[
            "repeat",
            "fold",
            "shot",
            "category",
            "demo_rank",
            "sample_id",
            "menu_name",
            "description",
            "gold_label",
        ],
    )
    try:
        demo_plan_df.to_excel(DEMO_PLAN_FILE, index=False, sheet_name="demo_plan")
    except PermissionError as exc:
        raise PermissionError(f"Please close the open Excel file before saving: {DEMO_PLAN_FILE}") from exc


def validate_existing_predictions(predictions: pd.DataFrame, labels: list[str]) -> None:
    # 中文说明：检查已有结果没有非法列含义错误；invalid/API error 必须按错误处理。
    if predictions.empty:
        return

    for col in ["correct", "valid_label", "api_error"]:
        if not predictions[col].isin([0, 1, True, False]).all():
            raise RuntimeError(f"Column {col} must contain only 0/1 values.")

    illegal_valid_predictions = predictions[
        (predictions["valid_label"] == 1) & (~predictions["predicted_label"].isin(labels))
    ]
    if not illegal_valid_predictions.empty:
        raise RuntimeError("Existing predictions contain valid_label=1 but predicted_label is not official.")

    invalid_rows = predictions[predictions["valid_label"] == 0]
    if not invalid_rows.empty and not invalid_rows["predicted_label"].eq("__INVALID__").all():
        raise RuntimeError("Invalid predictions must use predicted_label='__INVALID__'.")


def validate_final_prediction_coverage(predictions: pd.DataFrame) -> None:
    # 中文说明：最终完成后检查每个 shot/repeat 是否都有 EXPECTED_N 条 out-of-fold predictions。
    expected_total = planned_prediction_count()
    if len(predictions) != expected_total:
        print(f"Warning: predictions are incomplete. Expected {expected_total}, found {len(predictions)}.")
        return

    for shot in SHOT_SETTINGS:
        for repeat_id in range(1, N_REPEATS + 1):
            group = predictions[(predictions["shot"] == shot) & (predictions["repeat"] == repeat_id)]
            if len(group) != EXPECTED_N:
                raise RuntimeError(f"Shot {shot}, repeat {repeat_id}: expected {EXPECTED_N} predictions.")
            if group["sample_id"].nunique() != EXPECTED_N:
                raise RuntimeError(f"Shot {shot}, repeat {repeat_id}: each sample must appear once.")

    print("Final prediction coverage check: PASS")


def print_interim_gold_metric_summary(rows: list[dict[str, Any]], labels: list[str], completed_n: int, planned_total: int) -> None:
    # 中文说明：长时间运行时，每 1000 条用当前 gold/prediction 先打印一次临时累计指标。
    predictions = deduplicate_predictions_keep_last(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))
    predictions = predictions[predictions["api_error"] == 0].copy()
    if predictions.empty:
        print(f"\nInterim gold-label metric summary at {completed_n}/{planned_total}: no successful predictions yet.")
        return

    print(f"\nInterim gold-label metric summary at {completed_n}/{planned_total}")
    print("shot | n | accuracy | macro_f1 | invalid_rate")
    print("-" * 52)
    for shot in SHOT_SETTINGS:
        group = predictions[predictions["shot"] == shot]
        if group.empty:
            continue
        gold = group["gold_label"].to_numpy()
        pred = group["predicted_label"].to_numpy()
        invalid_rate = float((group["valid_label"] == 0).mean())
        print(
            f"{shot:>4} | "
            f"{len(group):>4} | "
            f"{accuracy_score(gold, pred):.3f} | "
            f"{f1_score(gold, pred, labels=labels, average='macro', zero_division=0):.3f} | "
            f"{invalid_rate:.3f}"
        )
    print("")


def run_llm_experiment(
    df: pd.DataFrame,
    labels: list[str],
    splits: dict[int, dict[int, dict[str, set[Any]]]],
    demo_plans: dict[int, dict[int, dict[str, list[Any]]]],
) -> pd.DataFrame:
    # 中文说明：正式运行 LLM；支持断点续跑，已成功完成的请求不会重复调用。
    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    client = genai.Client(api_key=read_gemini_api_key())
    check_gemini_api(client, model)
    system_prompt = SYSTEM_PROMPT
    user_prompt_template = USER_PROMPT_TEMPLATE
    demo_template = DEMO_TEMPLATE

    df_by_id = df.set_index(ROW_ID_COL, drop=False)
    existing_predictions = load_existing_predictions()
    validate_existing_predictions(existing_predictions, labels)
    completed_keys = completed_successful_request_keys(existing_predictions)

    rows: list[dict[str, Any]] = existing_predictions.to_dict("records")
    planned_total = planned_prediction_count()
    new_calls_since_save = 0

    print(f"Planned predictions: {planned_total}")
    print(f"Already completed successful predictions: {len(completed_keys)}")

    for repeat_id in range(1, N_REPEATS + 1):
        for fold_id in range(1, N_FOLDS + 1):
            split = splits[repeat_id][fold_id]
            validation_rows = df[df[ROW_ID_COL].isin(split["validation_ids"])].copy()
            validation_rows = validation_rows.sort_values(ROW_ID_COL).reset_index(drop=True)
            demo_plan = demo_plans[repeat_id][fold_id]

            for shot in SHOT_SETTINGS:
                demos_by_category = get_demo_ids_for_shot(demo_plan, labels, shot)
                for _, target_row in validation_rows.iterrows():
                    sample_id = target_row[ROW_ID_COL]
                    request_key = make_request_key(repeat_id, fold_id, shot, sample_id)
                    if request_key in completed_keys:
                        continue

                    prompt = build_prompt(
                        df_by_id,
                        labels,
                        demos_by_category,
                        target_row,
                        user_prompt_template,
                        demo_template,
                    )
                    raw_output, api_error = call_llm_with_retry(client, model, system_prompt, prompt, labels)

                    if api_error:
                        predicted_label = "__INVALID__"
                        valid_label = 0
                    else:
                        predicted_label, valid_label_bool = parse_prediction(raw_output, labels)
                        valid_label = int(valid_label_bool)

                    correct = int(valid_label == 1 and predicted_label == target_row[DV_COL])
                    rows.append(
                        {
                            "repeat": repeat_id,
                            "fold": fold_id,
                            "shot": shot,
                            "sample_id": sample_id,
                            "gold_label": target_row[DV_COL],
                            "predicted_label": predicted_label,
                            "correct": correct,
                            "valid_label": valid_label,
                            "api_error": int(api_error),
                        }
                    )

                    if not api_error:
                        completed_keys.add(request_key)
                    new_calls_since_save += 1

                    completed_or_recorded = len(rows)
                    if completed_or_recorded == 1 or completed_or_recorded % PROGRESS_PRINT_EVERY == 0:
                        print(f"Progress: {completed_or_recorded}/{planned_total}")
                    if completed_or_recorded % INTERIM_METRIC_PRINT_EVERY == 0:
                        print_interim_gold_metric_summary(rows, labels, completed_or_recorded, planned_total)

                    if new_calls_since_save >= SAVE_EVERY_N_CALLS:
                        current_predictions = deduplicate_predictions_keep_last(
                            pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
                        )
                        write_results(current_predictions, labels, df)
                        new_calls_since_save = 0

                    time.sleep(REQUEST_SLEEP_SECONDS)

    predictions = deduplicate_predictions_keep_last(pd.DataFrame(rows, columns=PREDICTION_COLUMNS))
    write_results(predictions, labels, df)
    return predictions


def select_best_shot(final_summary: pd.DataFrame) -> int:
    # 中文说明：只标记 mean Macro-F1 数值最高的 shot，不使用人为 tie tolerance。
    if final_summary.empty:
        raise RuntimeError("final_summary is empty; cannot select shot.")
    best_row = final_summary.sort_values(["mean_macro_f1", "shot"], ascending=[False, True]).iloc[0]
    return int(best_row["shot"])


def print_final_summary(final_summary: pd.DataFrame) -> None:
    # 中文说明：最终控制台只打印指定字段，并打印数值最高的 shot。
    print("")
    print(
        "shot | mean_accuracy | sd_accuracy | mean_macro_f1 | sd_macro_f1 | "
        "mean_macro_precision | mean_macro_recall | mean_weighted_f1 | mean_balanced_accuracy | invalid_rate"
    )
    print("-" * 152)
    for _, row in final_summary.sort_values("shot").iterrows():
        print(
            f"{int(row['shot']):>4} | "
            f"{row['mean_accuracy']:.3f} | "
            f"{row['sd_accuracy']:.3f} | "
            f"{row['mean_macro_f1']:.3f} | "
            f"{row['sd_macro_f1']:.3f} | "
            f"{row['mean_macro_precision']:.3f} | "
            f"{row['mean_macro_recall']:.3f} | "
            f"{row['mean_weighted_f1']:.3f} | "
            f"{row['mean_balanced_accuracy']:.3f} | "
            f"{row['invalid_rate']:.3f}"
        )
    print(f"\nNumerically best shot = {select_best_shot(final_summary)}")
    print("Main evaluation set was not used.")


def main() -> None:
    # 中文说明：主流程：检查数据，生成 split/demo，跑 LLM，汇总并选择 few-shot 数量。
    df = read_development_set()
    labels = validate_development_set(df)
    splits = generate_all_splits(df, labels)
    demo_plans = build_all_demo_plans(df, labels, splits)
    validate_split_and_demo_integrity(df, labels, splits, demo_plans)
    write_demo_plan_audit(df, labels, demo_plans)
    print(f"Demonstration plan saved to: {DEMO_PLAN_FILE}")

    predictions = run_llm_experiment(df, labels, splits, demo_plans)
    validate_final_prediction_coverage(predictions)
    repeat_results = make_repeat_results(predictions, labels)
    final_summary = make_final_summary(repeat_results)
    print_final_summary(final_summary)
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
