from __future__ import annotations

"""RQ2 补充检验：分析 H1 与 H2 是否存在解释信息重叠。

脚本只读取已经冻结的项目输入。除一份核心系数 CSV 外，其余结果均打印到
控制台。H1/H2 定义、控制变量、参考类别、有效样本筛选和按 sample_id
聚类的标准误均与原有 H1/H2 分析保持一致。
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor


PROJECT_DIR = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_DIR / "hypothesis_analysis"
H1_FILE = ANALYSIS_DIR / "outputs" / "h1_cue_features_longest_match_audit.xlsx"
H2_FILE = ANALYSIS_DIR / "outputs" / "h2_oov_features_kiwi_audit.xlsx"
OUTPUT_CSV = ANALYSIS_DIR / "outputs" / "rq2_h1_h2_overlap_core_coefficients.csv"

PREDICTION_FILES = [
    ("GPT", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gpt_zero_shot_main_evaluation_results.xlsx"),
    ("Claude", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "claude_zero_shot_main_evaluation_results.xlsx"),
    ("Gemini", "zero-shot", PROJECT_DIR / "zero_shot_exam" / "outputs" / "gemini_zero_shot_main_evaluation_results.xlsx"),
    ("GPT", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gpt_few_shot_main_evaluation_results.xlsx"),
    ("Claude", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "claude_few_shot_main_evaluation_results.xlsx"),
    ("Gemini", "few-shot", PROJECT_DIR / "few_shot_exam" / "outputs" / "gemini_few_shot_main_evaluation_results.xlsx"),
]

H1_TERM = "C(h1_level, Treatment(reference=1))"
BASE_CONTROLS = "menu_char_len + C(industry_group) + C(quarter)"
SCOPE_CONTROLS = {
    "pooled": BASE_CONTROLS + " + C(model) + C(setting)",
    # setting is constant in this restriction and therefore is not estimable.
    "5shot_only": BASE_CONTROLS + " + C(model)",
}
H1_VALID_LEVELS = {0, 1, 2, 3}
BINARY_LEVELS = {0, 1}


def check_allowed_values(
    values: pd.Series,
    allowed: set[int],
    variable: str,
    *,
    allow_missing: bool = False,
) -> None:
    """检查变量是否只包含允许值，并在建模前尽早报告非法值。"""
    if not allow_missing and values.isna().any():
        raise RuntimeError(f"{variable} contains missing or non-numeric values.")
    invalid = set(values.dropna().unique().tolist()).difference(allowed)
    if invalid:
        raise RuntimeError(f"{variable} contains illegal values: {sorted(invalid)}")


def read_features() -> pd.DataFrame:
    """读取并核对 H1/H2 菜单级特征，返回两个假设共用的特征表。

    这里同时确认两个特征文件具有相同且唯一的 sample_id，并确认两份文件
    中的行业和季度信息一致。菜单字符长度沿用原分析的计算方法。
    """
    h1 = pd.read_excel(H1_FILE, sheet_name="menu_h1_features")
    h2 = pd.read_excel(H2_FILE, sheet_name="menu_oov_features")
    h1_required = {"sample_id", "menu_name", "h1_level", "industry_group", "quarter"}
    h2_required = {"sample_id", "dict_oov_yn", "industry_group", "quarter"}
    if missing := h1_required.difference(h1.columns):
        raise RuntimeError(f"H1 feature file misses columns: {sorted(missing)}")
    if missing := h2_required.difference(h2.columns):
        raise RuntimeError(f"H2 feature file misses columns: {sorted(missing)}")
    if h1["sample_id"].isna().any() or h2["sample_id"].isna().any():
        raise RuntimeError("Feature files contain missing sample_id values.")
    if h1["sample_id"].duplicated().any() or h2["sample_id"].duplicated().any():
        raise RuntimeError("Feature files must contain one row per sample_id.")

    h1_keep = h1[["sample_id", "menu_name", "h1_level", "industry_group", "quarter"]].copy()
    h2_keep = h2[["sample_id", "dict_oov_yn", "industry_group", "quarter"]].copy()
    features = h1_keep.merge(
        h2_keep,
        on="sample_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_h1", "_h2"),
    )
    if len(features) != len(h1) or len(features) != len(h2):
        raise RuntimeError("H1 and H2 feature files do not contain identical sample IDs.")

    # 行业、季度同时存在于两份特征文件中；合并后必须逐行完全一致。
    for column in ["industry_group", "quarter"]:
        left = features[f"{column}_h1"].fillna("missing").astype(str)
        right = features[f"{column}_h2"].fillna("missing").astype(str)
        if not left.equals(right):
            raise RuntimeError(f"H1 and H2 disagree on {column}.")
        features[column] = left

    features["menu_name"] = features["menu_name"].fillna("").astype(str)
    features["menu_char_len"] = features["menu_name"].str.len().astype(float)
    features["h1_level"] = pd.to_numeric(features["h1_level"], errors="coerce")
    features["dict_oov_yn"] = pd.to_numeric(features["dict_oov_yn"], errors="coerce")
    check_allowed_values(features["h1_level"], H1_VALID_LEVELS, "h1_level")
    check_allowed_values(features["dict_oov_yn"], BINARY_LEVELS, "dict_oov_yn")
    return features[
        [
            "sample_id",
            "h1_level",
            "dict_oov_yn",
            "menu_char_len",
            "industry_group",
            "quarter",
        ]
    ]


def read_prediction(model: str, setting: str, path: Path) -> pd.DataFrame:
    """读取一个 LLM–setting 的预测结果并检查 ID 与二元变量是否合法。"""
    prediction = pd.read_excel(path, sheet_name="predictions")
    required = {"sample_id", "error_yn", "valid_label", "api_error"}
    if missing := required.difference(prediction.columns):
        raise RuntimeError(f"{path.name} misses columns: {sorted(missing)}")
    out = prediction[["sample_id", "error_yn", "valid_label", "api_error"]].copy()
    if out["sample_id"].isna().any():
        raise RuntimeError(f"{model} {setting} contains missing sample_id values.")
    if out["sample_id"].duplicated().any():
        raise RuntimeError(f"{model} {setting} must contain one row per sample_id.")
    for column in ["error_yn", "valid_label", "api_error"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    check_allowed_values(out["valid_label"], BINARY_LEVELS, f"{model} {setting} valid_label")
    check_allowed_values(out["api_error"], BINARY_LEVELS, f"{model} {setting} api_error")
    # 无效预测或 API 错误行的 error_yn 可以缺失；只要有值就必须是 0/1。
    check_allowed_values(
        out["error_yn"], BINARY_LEVELS, f"{model} {setting} error_yn", allow_missing=True
    )
    out["model"] = model
    out["setting"] = setting
    return out


def build_analysis_data(features: pd.DataFrame) -> pd.DataFrame:
    """构造 pooled 分析数据，并检查六个 LLM–setting 的样本完全一致。

    有效样本仍按原论文口径定义为 valid_label=1 且 api_error=0。函数分别
    比较原始 sample_id 集合和筛选后的分析 sample_id 集合，防止不同模型
    实际使用不同菜单却被直接拼接。
    """
    frames = []
    feature_ids = frozenset(features["sample_id"])
    reference_analysis_ids: frozenset | None = None
    needed = [
        "sample_id",
        "error_yn",
        "h1_level",
        "dict_oov_yn",
        "menu_char_len",
        "industry_group",
        "quarter",
        "model",
        "setting",
    ]

    for model, setting, path in PREDICTION_FILES:
        prediction = read_prediction(model, setting, path)
        raw_ids = frozenset(prediction["sample_id"])
        if raw_ids != feature_ids:
            raise RuntimeError(f"{model} {setting} sample IDs differ from the feature sample.")

        # 保留原有有效预测筛选规则，不在此处引入新的排除标准。
        eligible = prediction[(prediction["valid_label"] == 1) & (prediction["api_error"] == 0)].copy()
        check_allowed_values(eligible["error_yn"], BINARY_LEVELS, f"{model} {setting} eligible error_yn")
        analysis_ids = frozenset(eligible["sample_id"])
        if reference_analysis_ids is None:
            reference_analysis_ids = analysis_ids
        elif analysis_ids != reference_analysis_ids:
            raise RuntimeError("LLM-setting combinations do not have identical analysis-eligible samples.")

        data = eligible.merge(features, on="sample_id", how="left", validate="many_to_one")
        if data[needed].isna().any().any():
            missing_columns = data[needed].columns[data[needed].isna().any()].tolist()
            raise RuntimeError(f"{model} {setting} analysis rows have missing values: {missing_columns}")
        data["error_yn"] = data["error_yn"].astype(int)
        data["h1_level"] = data["h1_level"].astype(int)
        data["dict_oov_yn"] = data["dict_oov_yn"].astype(int)
        data["menu_char_len"] = data["menu_char_len"].astype(float)
        frames.append(data[needed])

    # 拼接后再次按组合核对，避免前面的文件级检查与最终数据不一致。
    combined = pd.concat(frames, ignore_index=True)
    expected_combinations = {(model, setting) for model, setting, _ in PREDICTION_FILES}
    observed_combinations = set(combined[["model", "setting"]].itertuples(index=False, name=None))
    if observed_combinations != expected_combinations:
        raise RuntimeError("The pooled data do not contain all expected LLM-setting combinations.")
    for combination, group in combined.groupby(["model", "setting"]):
        if frozenset(group["sample_id"]) != reference_analysis_ids:
            raise RuntimeError(f"Final analysis sample is inconsistent for {combination}.")
    return combined


def formulas(controls: str) -> dict[str, str]:
    """返回 M1、M2、M3 的固定公式；三个模型只改变 H1/H2 的纳入方式。"""
    return {
        "M1_H1_controls": f"error_yn ~ {H1_TERM} + {controls}",
        "M2_H2_controls": f"error_yn ~ dict_oov_yn + {controls}",
        "M3_H1_H2_controls": f"error_yn ~ {H1_TERM} + dict_oov_yn + {controls}",
    }


def is_core_term(term: str) -> bool:
    """判断一个回归项是否为需要输出的 H1 或 H2 核心系数。"""
    return term == "dict_oov_yn" or term.startswith(H1_TERM)


def fit_models(data: pd.DataFrame, scope: str) -> pd.DataFrame:
    """拟合 M1–M3，并确认三个公式实际使用完全相同的观测。

    statsmodels 可能因缺失值自动删除行，因此不能只比较输入数据的行数。
    这里直接读取每个公式生成的设计矩阵行标签，再比较三个模型的实际用行。
    标准误继续按 sample_id 聚类。
    """
    expected_rows = tuple(data.index)
    rows = []
    for model_name, formula in formulas(SCOPE_CONTROLS[scope]).items():
        glm = smf.glm(formula=formula, data=data, family=sm.families.Binomial())
        used_rows = tuple(glm.data.row_labels)
        if used_rows != expected_rows:
            raise RuntimeError(f"{scope} {model_name} dropped or reordered analysis observations.")

        # 同一个菜单在多个模型/setting 下重复出现，因此按 sample_id 聚类。
        result = glm.fit(cov_type="cluster", cov_kwds={"groups": data["sample_id"]})
        if int(result.nobs) != len(data):
            raise RuntimeError(f"{scope} {model_name} did not use the common analysis sample.")
        confidence = result.conf_int()
        for term in result.params.index:
            if not is_core_term(term):
                continue
            coefficient = float(result.params[term])
            ci_low, ci_high = confidence.loc[term]
            rows.append(
                {
                    "scope": scope,
                    "model_spec": model_name,
                    "term": term,
                    "n_rows": int(result.nobs),
                    "n_clusters": int(data["sample_id"].nunique()),
                    "coef_log_odds": coefficient,
                    "se": float(result.bse[term]),
                    "odds_ratio": math.exp(coefficient),
                    "or_ci_low": math.exp(float(ci_low)),
                    "or_ci_high": math.exp(float(ci_high)),
                    "p_value": float(result.pvalues[term]),
                    "se_type": "cluster_sample_id",
                    "converged": bool(getattr(result, "converged", True)),
                }
            )
    return pd.DataFrame(rows)


def make_h2_change_table(results: pd.DataFrame) -> pd.DataFrame:
    """比较 H2 从 M2 到 M3 的系数、OR 和聚类标准误变化。

    百分比以 M2 系数绝对值为分母；若该系数为零或数值上接近零，则返回
    NaN，避免产生无意义的无穷大百分比。
    """
    h2 = results[results["term"] == "dict_oov_yn"].set_index("model_spec")
    m2, m3 = h2.loc["M2_H2_controls"], h2.loc["M3_H1_H2_controls"]
    coefficient_denominator = abs(float(m2["coef_log_odds"]))
    coefficient_pct_change = (
        np.nan
        if np.isclose(coefficient_denominator, 0.0)
        else 100
        * (float(m3["coef_log_odds"]) - float(m2["coef_log_odds"]))
        / coefficient_denominator
    )
    se_denominator = float(m2["se"])
    se_pct_change = (
        np.nan
        if np.isclose(se_denominator, 0.0)
        else 100 * (float(m3["se"]) - se_denominator) / se_denominator
    )
    return pd.DataFrame(
        [
            {
                "scope": m2["scope"],
                "h2_coef_m2": m2["coef_log_odds"],
                "h2_coef_m3": m3["coef_log_odds"],
                "coef_change_m3_minus_m2": m3["coef_log_odds"] - m2["coef_log_odds"],
                "coef_pct_change_vs_abs_m2": coefficient_pct_change,
                "h2_se_m2": m2["se"],
                "h2_se_m3": m3["se"],
                "se_change_m3_minus_m2": m3["se"] - m2["se"],
                "se_pct_change": se_pct_change,
            }
        ]
    )


def cross_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """生成菜单级 H1×OOV 频数、行百分比和关联强度统计。"""
    # H1/H2 是菜单级属性；交叉表每个菜单只计一次，不能按模型重复六次。
    menu = data[["sample_id", "h1_level", "dict_oov_yn"]].drop_duplicates()
    if menu["sample_id"].duplicated().any():
        raise RuntimeError("H1/H2 are not constant within sample_id.")
    counts = pd.crosstab(menu["h1_level"], menu["dict_oov_yn"], margins=True)
    row_percent = pd.crosstab(menu["h1_level"], menu["dict_oov_yn"], normalize="index") * 100
    base = pd.crosstab(menu["h1_level"], menu["dict_oov_yn"])
    chi2, p_value, dof, _ = chi2_contingency(base)
    n = base.to_numpy().sum()
    denominator = min(base.shape[0] - 1, base.shape[1] - 1)
    cramers_v = math.sqrt((chi2 / n) / denominator) if denominator > 0 else np.nan
    association = pd.DataFrame(
        [
            {
                "unique_menus": int(n),
                "chi_square": float(chi2),
                "df": int(dof),
                "p_value": float(p_value),
                "cramers_v": float(cramers_v),
            }
        ]
    )
    return counts, row_percent, association


def calculate_vif(data: pd.DataFrame, scope: str) -> pd.DataFrame:
    """在 M3 完整行级设计矩阵上计算各列 VIF，每列只计算一次。

    此处不使用菜单级去重样本，因为 VIF 要与实际 M3 回归的设计矩阵一致；
    因而 pooled 包含模型和 setting 虚拟变量，5-shot 包含模型虚拟变量。
    """
    rhs = formulas(SCOPE_CONTROLS[scope])["M3_H1_H2_controls"].split("~", 1)[1]
    design = patsy.dmatrix(rhs, data=data, return_type="dataframe")
    if tuple(design.index) != tuple(data.index):
        raise RuntimeError(f"{scope} VIF design matrix dropped or reordered observations.")
    design_values = design.to_numpy()
    rows = []
    for position, column in enumerate(design.columns):
        if column == "Intercept":
            continue
        vif = float(variance_inflation_factor(design_values, position))
        rows.append(
            {
                "scope": scope,
                "design_column": column,
                "vif": vif,
                "tolerance": float(1.0 / vif),
            }
        )
    return pd.DataFrame(rows).sort_values("vif", ascending=False, ignore_index=True)


def print_table(title: str, table: pd.DataFrame) -> None:
    """以不截断行列的形式将一个结果表打印到控制台。"""
    print(f"\n=== {title} ===")
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 240):
        print(table.to_string(index=False))


def main() -> None:
    """依次运行 pooled 与 5-shot 分析，并只保存一份核心系数 CSV。"""
    features = read_features()
    pooled = build_analysis_data(features)
    scopes = {
        "pooled": pooled,
        "5shot_only": pooled[pooled["setting"] == "few-shot"].copy(),
    }
    coefficient_tables = []

    for scope, data in scopes.items():
        data = data.reset_index(drop=True)
        print(f"\n\n######## {scope} ########")
        print(
            f"Sample checks passed: {len(data)} analysis rows, "
            f"{data['sample_id'].nunique()} unique sample_id values."
        )

        results = fit_models(data, scope)
        coefficient_tables.append(results)
        print_table("M1-M3 core H1/H2 coefficients", results)
        print_table("H2 change from M2 to M3", make_h2_change_table(results))

        print_table("M3 full-design-matrix VIF", calculate_vif(data, scope))

    # pooled 与 5-shot 使用相同菜单，H1/H2 又是菜单级变量，因此交叉表只输出一次。
    counts, row_percent, association = cross_tables(pooled)
    print("\n=== Common analysis sample: h1_level x OOV unique-menu counts ===")
    print(counts.to_string())
    print("\n=== Common analysis sample: h1_level x OOV row percentages ===")
    print(row_percent.to_string(float_format=lambda value: f"{value:.3f}"))
    print_table("Common-sample H1/H2 cross-tab association", association)

    combined_coefficients = pd.concat(coefficient_tables, ignore_index=True)
    combined_coefficients.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved the only CSV output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
