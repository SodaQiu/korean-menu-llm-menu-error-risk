from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


PROJECT_DIR = Path(__file__).resolve().parents[1]
H1_FEATURE_FILE = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h1_cue_features_longest_match_audit.xlsx"
OUTPUT_XLSX = PROJECT_DIR / "hypothesis_analysis" / "outputs" / "h1_final_logistic_hypothesis_results.xlsx"

PREDICTION_FILES = [
    ("GPT", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gpt_zero_shot_main_evaluation_results.xlsx"),
    ("Claude", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "claude_zero_shot_main_evaluation_results.xlsx"),
    ("Gemini", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gemini_zero_shot_main_evaluation_results.xlsx"),
    ("GPT", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gpt_few_shot_main_evaluation_results.xlsx"),
    ("Claude", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "claude_few_shot_main_evaluation_results.xlsx"),
    ("Gemini", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gemini_few_shot_main_evaluation_results.xlsx"),
]

H1_COLUMNS = [
    "sample_id",
    "menu_name",
    "h1_level",
    "industry_group",
    "quarter",
]

PRIMARY_CONTROLS = "menu_char_len + C(industry_group) + C(quarter)"
POOLED_CONTROLS = PRIMARY_CONTROLS + " + C(model) + C(setting)"
H1_LEVEL_TERM_PREFIX = "C(h1_level, Treatment(reference=1))"


def read_h1_features() -> pd.DataFrame:
    """读取 H1 cue feature，并生成菜单长度控制变量。"""
    if not H1_FEATURE_FILE.exists():
        raise FileNotFoundError(f"H1 feature file not found: {H1_FEATURE_FILE}")

    df = pd.read_excel(H1_FEATURE_FILE, sheet_name="menu_h1_features")
    missing = set(H1_COLUMNS) - set(df.columns)
    if missing:
        raise RuntimeError(f"H1 feature file misses columns: {sorted(missing)}")

    out = df[H1_COLUMNS].copy()
    out["menu_name"] = out["menu_name"].fillna("").astype(str)
    out["menu_char_len"] = out["menu_name"].str.len().astype(float)
    out["h1_level"] = pd.to_numeric(out["h1_level"], errors="coerce")
    out["h1_level"] = out["h1_level"].astype("Int64")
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


def make_analysis_data(predictions: pd.DataFrame, h1_features: pd.DataFrame) -> pd.DataFrame:
    """合并预测结果和 H1 变量，并保留有效预测样本。"""
    df = predictions.merge(h1_features, on="sample_id", how="left", validate="many_to_one")
    df = df[(df["valid_label"] == 1) & (df["api_error"] == 0)].copy()
    needed = ["sample_id", "error_yn", "h1_level", "menu_char_len", "industry_group", "quarter"]
    df = df.dropna(subset=needed)
    df["error_yn"] = df["error_yn"].astype(int)
    df["h1_level"] = df["h1_level"].astype(int)
    df["menu_char_len"] = df["menu_char_len"].astype(float)
    df["h1a_no_cue_yn"] = (df["h1_level"] == 0).astype(int)
    return df


def fit_glm(
    df: pd.DataFrame,
    formula: str,
    terms: list[str],
    analysis: str,
    cluster_sample: bool = False,
) -> list[dict[str, Any]]:
    """运行 logistic GLM，并返回指定 term 的 OR、95% CI 和 p 值。"""
    model = smf.glm(formula=formula, data=df, family=sm.families.Binomial())
    if cluster_sample:
        result = model.fit(cov_type="cluster", cov_kwds={"groups": df["sample_id"]})
        se_type = "cluster_sample_id"
    else:
        result = model.fit()
        se_type = "model_based"

    rows = []
    conf = result.conf_int()
    for term in terms:
        coef = float(result.params[term])
        ci_low, ci_high = conf.loc[term]
        rows.append(
            {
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
        )
    return rows


def holm_adjust(p_values: list[float]) -> list[float]:
    """对同一 family 的 p 值做 Holm multiple-comparison correction。"""
    n = len(p_values)
    order = sorted(range(n), key=lambda idx: p_values[idx])
    adjusted = [np.nan] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min((n - rank) * p_values[idx], 1.0)
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def build_pooled_data(h1_features: pd.DataFrame) -> pd.DataFrame:
    """生成 6 个模型/setting 合并后的 pooled 数据。"""
    frames = []
    for model, setting, file_path in PREDICTION_FILES:
        predictions = read_predictions(model, setting, file_path)
        frames.append(make_analysis_data(predictions, h1_features))
    return pd.concat(frames, ignore_index=True)


def h1_level_terms(df: pd.DataFrame) -> list[str]:
    """根据数据中存在的 h1_level 生成 categorical term 名称，level 1 为 reference。"""
    levels = sorted(level for level in df["h1_level"].dropna().unique().tolist() if level != 1)
    return [f"{H1_LEVEL_TERM_PREFIX}[T.{int(level)}]" for level in levels]


def run_pooled_primary(pooled: pd.DataFrame) -> pd.DataFrame:
    """H1 主检验：pooled model，h1_level 1 为 reference，并按 sample_id clustered SE。"""
    formula = f"error_yn ~ {H1_LEVEL_TERM_PREFIX} + {POOLED_CONTROLS}"
    rows = fit_glm(
        pooled,
        formula,
        h1_level_terms(pooled),
        "pooled_primary_h1_level",
        cluster_sample=True,
    )
    return pd.DataFrame(rows)


def run_h1a_pooled(pooled: pd.DataFrame) -> pd.DataFrame:
    """H1a 聚焦检验：只比较 no cue(level 0) 与 matched same-category cue(level 1)。"""
    subset = pooled[pooled["h1_level"].isin([0, 1])].copy()
    formula = f"error_yn ~ h1a_no_cue_yn + {POOLED_CONTROLS}"
    rows = fit_glm(
        subset,
        formula,
        ["h1a_no_cue_yn"],
        "pooled_h1a_level0_vs_level1",
        cluster_sample=True,
    )
    return pd.DataFrame(rows)


def run_model_setting_h1a(h1_features: pd.DataFrame) -> pd.DataFrame:
    """分别在 6 个 model-setting 中重复 H1a，并对 p 值做 Holm 校正。"""
    rows = []
    for model, setting, file_path in PREDICTION_FILES:
        predictions = read_predictions(model, setting, file_path)
        df = make_analysis_data(predictions, h1_features)
        subset = df[df["h1_level"].isin([0, 1])].copy()
        formula = f"error_yn ~ h1a_no_cue_yn + {PRIMARY_CONTROLS}"
        row = fit_glm(
            subset,
            formula,
            ["h1a_no_cue_yn"],
            "model_setting_h1a_level0_vs_level1",
            cluster_sample=False,
        )[0]
        row["model"] = model
        row["setting"] = setting
        rows.append(row)

    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"].tolist())
    return out


def make_descriptive_stats(pooled: pd.DataFrame) -> pd.DataFrame:
    """生成 h1_level 和 model-setting 层面的描述统计。"""
    rows = []
    for (model, setting, level), group in pooled.groupby(["model", "setting", "h1_level"], sort=False):
        rows.append(
            {
                "model": model,
                "setting": setting,
                "h1_level": int(level),
                "n": int(len(group)),
                "error_rate": float(group["error_yn"].mean()),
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
            {"check": "h1_level_0_n_pooled", "value": int((pooled["h1_level"] == 0).sum())},
            {"check": "h1_level_1_n_pooled", "value": int((pooled["h1_level"] == 1).sum())},
            {"check": "h1_level_2_n_pooled", "value": int((pooled["h1_level"] == 2).sum())},
            {"check": "h1_level_3_n_pooled", "value": int((pooled["h1_level"] == 3).sum())},
            {"check": "missing_h1_level_n", "value": int(pooled["h1_level"].isna().sum())},
            {"check": "missing_menu_char_len_n", "value": int(pooled["menu_char_len"].isna().sum())},
            {"check": "missing_industry_group_n", "value": int(pooled["industry_group"].isna().sum())},
            {"check": "missing_quarter_n", "value": int(pooled["quarter"].isna().sum())},
        ]
    )


def main() -> None:
    """执行 H1 final logistic hypothesis tests。"""
    h1_features = read_h1_features()
    pooled = build_pooled_data(h1_features)

    pooled_primary = run_pooled_primary(pooled)
    h1a_pooled = run_h1a_pooled(pooled)
    model_setting_h1a = run_model_setting_h1a(h1_features)
    descriptives = make_descriptive_stats(pooled)
    input_checks = make_input_checks(pooled)

    OUTPUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        pooled_primary.to_excel(writer, sheet_name="pooled_primary_h1_level", index=False)
        h1a_pooled.to_excel(writer, sheet_name="pooled_h1a", index=False)
        model_setting_h1a.to_excel(writer, sheet_name="model_setting_h1a_holm", index=False)
        descriptives.to_excel(writer, sheet_name="descriptive_stats", index=False)
        input_checks.to_excel(writer, sheet_name="input_checks", index=False)

    print("H1 final logistic hypothesis test saved.")
    print(f"Output: {OUTPUT_XLSX}")
    print("\nPooled primary H1 level result")
    print(pooled_primary[["term", "n", "odds_ratio", "or_ci_low", "or_ci_high", "p_value", "se_type"]].to_string(index=False))
    print("\nPooled H1a result")
    print(h1a_pooled[["term", "n", "odds_ratio", "or_ci_low", "or_ci_high", "p_value", "se_type"]].to_string(index=False))
    print("\nModel-setting H1a replication with Holm correction")
    columns = ["model", "setting", "n", "odds_ratio", "or_ci_low", "or_ci_high", "p_value", "p_holm"]
    print(model_setting_h1a[columns].to_string(index=False))


if __name__ == "__main__":
    main()
