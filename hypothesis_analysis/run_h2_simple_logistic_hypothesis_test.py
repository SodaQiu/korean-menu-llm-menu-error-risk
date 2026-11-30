from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


PROJECT_DIR = Path(__file__).resolve().parents[1]
H2_FEATURE_FILE = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h2_oov_features_kiwi_audit.xlsx"
OUTPUT_XLSX = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h2_final_logistic_hypothesis_results.xlsx"

PREDICTION_FILES = [
    ("GPT", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gpt_zero_shot_main_evaluation_results.xlsx"),
    ("Claude", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "claude_zero_shot_main_evaluation_results.xlsx"),
    ("Gemini", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gemini_zero_shot_main_evaluation_results.xlsx"),
    ("GPT", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gpt_few_shot_main_evaluation_results.xlsx"),
    ("Claude", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "claude_few_shot_main_evaluation_results.xlsx"),
    ("Gemini", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gemini_few_shot_main_evaluation_results.xlsx"),
]

H2_COLUMNS = [
    "sample_id",
    "menu_name",
    "dict_oov_yn",
    "industry_group",
    "quarter",
]

PRIMARY_CONTROLS = "menu_char_len + C(industry_group) + C(quarter)"
POOLED_CONTROLS = PRIMARY_CONTROLS + " + C(model) + C(setting)"


def read_h2_features() -> pd.DataFrame:
    """读取 H2 变量，并生成 primary model 需要的菜单长度控制变量。"""
    if not H2_FEATURE_FILE.exists():
        raise FileNotFoundError(f"H2 feature file not found: {H2_FEATURE_FILE}")

    df = pd.read_excel(H2_FEATURE_FILE, sheet_name="menu_oov_features")
    missing = set(H2_COLUMNS) - set(df.columns)
    if missing:
        raise RuntimeError(f"H2 feature file misses columns: {sorted(missing)}")

    out = df[H2_COLUMNS].copy()
    out["dict_oov_yn"] = pd.to_numeric(out["dict_oov_yn"], errors="coerce")

    out["menu_name"] = out["menu_name"].fillna("").astype(str)
    out["menu_char_len"] = out["menu_name"].str.len().astype(float)

    for col in ["industry_group", "quarter"]:
        out[col] = out[col].fillna("missing").astype(str)

    return out


def read_predictions(model: str, setting: str, file_path: Path) -> pd.DataFrame:
    """读取单个模型结果中的 error_yn。"""
    if not file_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {file_path}")

    df = pd.read_excel(file_path, sheet_name="predictions")
    required = {"sample_id", "error_yn", "valid_label", "api_error"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"{model} {setting} prediction file misses columns: {sorted(missing)}")

    out = df[["sample_id", "error_yn", "valid_label", "api_error"]].copy()
    out["model"] = model
    out["setting"] = setting
    for col in ["error_yn", "valid_label", "api_error"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def make_analysis_data(predictions: pd.DataFrame, h2_features: pd.DataFrame) -> pd.DataFrame:
    """合并预测结果和 H2 变量，并保留有效预测样本。"""
    df = predictions.merge(h2_features, on="sample_id", how="left", validate="many_to_one")
    df = df[(df["valid_label"] == 1) & (df["api_error"] == 0)].copy()

    needed = [
        "sample_id",
        "error_yn",
        "dict_oov_yn",
        "menu_char_len",
        "industry_group",
        "quarter",
    ]
    df = df.dropna(subset=needed)
    df["error_yn"] = df["error_yn"].astype(int)
    df["dict_oov_yn"] = df["dict_oov_yn"].astype(int)
    df["menu_char_len"] = df["menu_char_len"].astype(float)
    return df


def fit_glm(
    df: pd.DataFrame,
    formula: str,
    term: str,
    analysis: str,
    cluster_sample: bool = False,
) -> dict[str, Any]:
    """运行 logistic GLM，并返回核心 term 的 OR、95% CI 和 p 值。"""
    model = smf.glm(formula=formula, data=df, family=sm.families.Binomial())
    if cluster_sample:
        result = model.fit(cov_type="cluster", cov_kwds={"groups": df["sample_id"]})
        se_type = "cluster_sample_id"
    else:
        result = model.fit()
        se_type = "model_based"

    coef = float(result.params[term])
    ci_low, ci_high = result.conf_int().loc[term]
    return {
        "analysis": analysis,
        "formula": formula,
        "term": term,
        "n": int(result.nobs),
        "coef": coef,
        "se": float(result.bse[term]),
        "odds_ratio": math.exp(coef),
        "or_ci_low": math.exp(float(ci_low)),
        "or_ci_high": math.exp(float(ci_high)),
        "p_value": float(result.pvalues[term]),
        "se_type": se_type,
        "converged": bool(getattr(result, "converged", True)),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """对同一 family 的 p 值做 Holm multiple-comparison correction。"""
    n = len(p_values)
    order = sorted(range(n), key=lambda idx: p_values[idx])
    adjusted = [np.nan] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        raw = p_values[idx]
        value = min((n - rank) * raw, 1.0)
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def build_pooled_data(h2_features: pd.DataFrame) -> pd.DataFrame:
    """生成 6 个模型/setting 合并后的 pooled 数据。"""
    frames = []
    for model, setting, file_path in PREDICTION_FILES:
        predictions = read_predictions(model, setting, file_path)
        frames.append(make_analysis_data(predictions, h2_features))
    return pd.concat(frames, ignore_index=True)


def run_pooled_primary(pooled: pd.DataFrame) -> pd.DataFrame:
    """H2 主检验：pooled model，并按 sample_id 使用 clustered robust SE。"""
    row = fit_glm(
        pooled,
        f"error_yn ~ dict_oov_yn + {POOLED_CONTROLS}",
        "dict_oov_yn",
        "pooled_primary_binary_oov",
        cluster_sample=True,
    )
    return pd.DataFrame([row])


def run_model_setting_replication(h2_features: pd.DataFrame) -> pd.DataFrame:
    """分别在 6 个 model-setting 中重复检验 binary OOV，并对 p 值做 Holm 校正。"""
    rows = []
    for model, setting, file_path in PREDICTION_FILES:
        predictions = read_predictions(model, setting, file_path)
        df = make_analysis_data(predictions, h2_features)
        row = fit_glm(
            df,
            f"error_yn ~ dict_oov_yn + {PRIMARY_CONTROLS}",
            "dict_oov_yn",
            "model_setting_primary_binary_oov",
            cluster_sample=False,
        )
        row["model"] = model
        row["setting"] = setting
        rows.append(row)

    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"].tolist())
    return out


def make_descriptive_stats(pooled: pd.DataFrame) -> pd.DataFrame:
    """生成 model-setting 层面的描述统计。"""
    rows = []
    for (model, setting), group in pooled.groupby(["model", "setting"], sort=False):
        rows.append(
            {
                "model": model,
                "setting": setting,
                "n": int(len(group)),
                "error_rate": float(group["error_yn"].mean()),
                "oov_menu_n": int(group["dict_oov_yn"].sum()),
                "oov_menu_rate": float(group["dict_oov_yn"].mean()),
                "mean_menu_char_len": float(group["menu_char_len"].mean()),
            }
        )
    return pd.DataFrame(rows)


def make_input_checks(pooled: pd.DataFrame) -> pd.DataFrame:
    """记录正式回归前的基本输入检查。"""
    return pd.DataFrame(
        [
            {"check": "pooled_row_n", "value": len(pooled)},
            {"check": "unique_sample_id_n", "value": pooled["sample_id"].nunique()},
            {"check": "model_n", "value": pooled["model"].nunique()},
            {"check": "setting_n", "value": pooled["setting"].nunique()},
            {"check": "missing_dict_oov_yn_n", "value": int(pooled["dict_oov_yn"].isna().sum())},
            {"check": "missing_menu_char_len_n", "value": int(pooled["menu_char_len"].isna().sum())},
            {"check": "missing_industry_group_n", "value": int(pooled["industry_group"].isna().sum())},
            {"check": "missing_quarter_n", "value": int(pooled["quarter"].isna().sum())},
        ]
    )


def main() -> None:
    """执行 H2 final logistic hypothesis tests。"""
    h2_features = read_h2_features()
    pooled = build_pooled_data(h2_features)

    pooled_primary = run_pooled_primary(pooled)
    model_setting_primary = run_model_setting_replication(h2_features)
    descriptives = make_descriptive_stats(pooled)
    input_checks = make_input_checks(pooled)

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        pooled_primary.to_excel(writer, sheet_name="pooled_primary", index=False)
        model_setting_primary.to_excel(writer, sheet_name="model_setting_holm", index=False)
        descriptives.to_excel(writer, sheet_name="descriptive_stats", index=False)
        input_checks.to_excel(writer, sheet_name="input_checks", index=False)

    print("H2 final logistic hypothesis test saved.")
    print(f"Output: {OUTPUT_XLSX}")
    print("\nPooled primary result")
    print(pooled_primary[["n", "odds_ratio", "or_ci_low", "or_ci_high", "p_value", "se_type"]].to_string(index=False))
    print("\nModel-setting replication with Holm correction")
    columns = ["model", "setting", "n", "odds_ratio", "or_ci_low", "or_ci_high", "p_value", "p_holm"]
    print(model_setting_primary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
