"""RQ3a：绘制不同筛选方法的 Recall@K 曲线。

本脚本只读取现有数据，不调用 LLM API，也不改动任何原始文件。
运行后仅生成一个 Excel 表和一张 PNG 图。
"""

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


FOLDS = 5
BUDGETS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])
MODELS = ("gpt", "claude", "gemini")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parents[1]
OUTPUT_DIR = SCRIPT_DIR / "outputs"
EIR_FILE = OUTPUT_DIR / "eir_scores_oof_v1.csv"
EXCEL_FILE = OUTPUT_DIR / "rq3a_recall_at_k.xlsx"
FIGURE_FILE = OUTPUT_DIR / "rq3a_recall_at_k.png"

MAIN_FILES = {
    model: PROJECT_DIR / "few_shot_exam" / "outputs"
    / f"{model}_few_shot_main_evaluation_results.xlsx"
    for model in MODELS
}

# 类别风险沿用现有基线脚本所用的开发实验。GPT/Claude 的正式输出若在
# 工作区缺失，则读取 previous versions 中与 Git 正式文件哈希一致的只读副本。
DEV_FILE_CANDIDATES = {
    "gpt": [
        PROJECT_DIR / "development_sampling_shot_experiments"
        / "final_fewshot_selection_5repeat_3fold" / "outputs"
        / "development_fewshot_selection_results.xlsx",
        PROJECT_DIR / "development_sampling_shot_experiments"
        / "final_fewshot_selection_5repeat_3fold" / "previous versions"
        / "development_fewshot_selection_results.xlsx",
    ],
    "claude": [
        PROJECT_DIR / "development_sampling_shot_experiments"
        / "final_fewshot_selection_5repeat_3fold" / "outputs"
        / "development_fewshot_selection_results_claude.xlsx",
        PROJECT_DIR / "development_sampling_shot_experiments"
        / "final_fewshot_selection_5repeat_3fold" / "previous versions"
        / "development_fewshot_selection_results_claude.xlsx",
    ],
    "gemini": [
        PROJECT_DIR / "development_sampling_shot_experiments"
        / "1-7_shot_exam" / "outputs" / "gemini_7shot_sensitivity"
        / "gemini_7shot_sensitivity_results.xlsx"
    ],
}

METHOD_LABELS = {
    "eir": "EIR",
    "char_ngram": "Character n-gram",
    "category": "Category risk",
    "confidence": "Self-reported confidence",
    "random": "Random expected",
}


def first_existing(paths):
    """返回候选路径中第一个存在的文件。"""
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("找不到开发实验文件：\n" + "\n".join(map(str, paths)))


def validate_eir_data(data):
    """检查 EIR 文件是否具备计算 Recall@K 所需的基本结构。"""
    required = {"sample_id", "menu_name", "fold", "eir", "error_yn", "model"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"EIR 文件缺少字段：{sorted(missing)}")
    if data.duplicated(["model", "sample_id"]).any():
        raise ValueError("EIR 文件中 model-sample_id 不是唯一组合。")
    if not set(data["error_yn"].dropna().unique()).issubset({0, 1}):
        raise ValueError("error_yn 必须为 0/1。")
    if set(data["model"].unique()) != set(MODELS):
        raise ValueError("EIR 文件中的模型集合与预期不一致。")


def char_ngram_oof(data):
    """依照现有固定 fold，计算字符 n-gram 逻辑回归的 OOF 风险分数。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    scores = np.full(len(data), np.nan)
    texts = data["menu_name"].fillna("").astype(str).to_numpy()
    labels = data["error_yn"].astype(int).to_numpy()

    for fold in range(FOLDS):
        train = data["fold"].to_numpy() != fold
        test = ~train
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), min_df=2
        )
        x_train = vectorizer.fit_transform(texts[train])
        x_test = vectorizer.transform(texts[test])
        classifier = LogisticRegression(max_iter=2000, C=1.0)
        classifier.fit(x_train, labels[train])
        scores[test] = classifier.predict_proba(x_test)[:, 1]

    if np.isnan(scores).any():
        raise ValueError("字符 n-gram OOF 分数未覆盖全部样本。")
    return scores


def load_main_predictions(model, data):
    """读取主评估中的预测类别，并核对样本及错误标签。"""
    main = pd.read_excel(MAIN_FILES[model], sheet_name="predictions")
    columns = ["sample_id", "predicted_label", "confidence", "confidence_valid", "error_yn"]
    main = main[columns].rename(columns={"error_yn": "main_error_yn"})
    main["confidence"] = pd.to_numeric(main["confidence"], errors="coerce")
    merged = data.merge(main, on="sample_id", how="left", validate="one_to_one")

    if merged[["predicted_label", "confidence", "main_error_yn"]].isna().any().any():
        raise ValueError(f"{model} 主评估文件存在缺失的匹配结果。")
    if not merged["confidence_valid"].eq(1).all() or not merged["confidence"].between(0, 1).all():
        raise ValueError(f"{model}: invalid confidence values")
    if not np.array_equal(
        merged["error_yn"].astype(int), merged["main_error_yn"].astype(int)
    ):
        raise ValueError(f"{model} 的 EIR 与主评估错误标签不一致。")
    return merged


def category_risk(model, predicted_labels):
    """用开发实验的 5-shot 类别错误率为主评估菜单赋予类别风险。"""
    dev_file = first_existing(DEV_FILE_CANDIDATES[model])
    dev = pd.read_excel(dev_file, sheet_name="predictions")
    dev = dev.loc[dev["shot"].eq(5)].copy()
    if dev.empty:
        raise ValueError(f"{model} 开发实验中没有 5-shot 结果。")

    error_rate = 1 - dev.groupby("predicted_label")["correct"].mean()
    overall_error_rate = 1 - dev["correct"].mean()
    return predicted_labels.map(error_rate).fillna(overall_error_rate).to_numpy()


def recall_rows(model, labels, method_scores):
    """在各审查预算下计算错误召回率、精确率和 lift。"""
    labels = np.asarray(labels, dtype=int)
    total_errors = int(labels.sum())
    if total_errors == 0:
        raise ValueError(f"{model} 没有错误样本，无法计算 Recall@K。")

    rows = []
    for method, scores in method_scores.items():
        scores = np.asarray(scores, dtype=float)
        # 极小固定随机量仅用于稳定处理完全相同的分数，不改变实际排序尺度。
        jitter = np.random.default_rng(42).uniform(0, 1e-9, len(scores))
        order = np.argsort(-(scores + jitter))

        for budget in BUDGETS:
            selected_n = max(1, int(round(len(labels) * budget)))
            captured = int(labels[order[:selected_n]].sum())
            rows.append(
                {
                    "model": model,
                    "method": METHOD_LABELS[method],
                    "budget_pct": int(round(budget * 100)),
                    "selected_n": selected_n,
                    "total_errors": total_errors,
                    "captured_errors": captured,
                    "recall": captured / total_errors,
                    "precision": captured / selected_n,
                    "lift": (captured / total_errors) / budget,
                }
            )

    # 随机筛选的理论期望：Recall 等于审查比例，lift 等于 1。
    prevalence = total_errors / len(labels)
    for budget in BUDGETS:
        selected_n = max(1, int(round(len(labels) * budget)))
        rows.append(
            {
                "model": model,
                "method": METHOD_LABELS["random"],
                "budget_pct": int(round(budget * 100)),
                "selected_n": selected_n,
                "total_errors": total_errors,
                "captured_errors": np.nan,
                "recall": budget,
                "precision": prevalence,
                "lift": 1.0,
            }
        )
    return rows


def make_figure(detail, macro):
    """绘制三个模型及宏平均的 Recall@K 曲线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Times New Roman"

    colors = {
        "EIR": "#0072B2",
        "Character n-gram": "#D55E00",
        "Category risk": "#009E73",
        "Self-reported confidence": "#CC79A7",
        "Random expected": "#777777",
    }
    panels = [(model.upper(), detail[detail["model"].eq(model)]) for model in MODELS]
    panels.append(("Macro average", macro))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for axis, (title, panel) in zip(axes.flat, panels):
        for method in METHOD_LABELS.values():
            curve = panel[panel["method"].eq(method)].sort_values("budget_pct")
            axis.plot(
                curve["budget_pct"],
                curve["recall"] * 100,
                marker=None if method == "Random expected" else "o",
                markersize=3.5,
                linewidth=1.8,
                linestyle="--" if method == "Random expected" else "-",
                color=colors[method],
                label=method,
            )
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.set_xlim(5, 50)
        axis.set_ylim(0, 100)

    axes[1, 0].set_xlabel("Review budget (%)")
    axes[1, 1].set_xlabel("Review budget (%)")
    axes[0, 0].set_ylabel("Errors captured (%)")
    axes[1, 0].set_ylabel("Errors captured (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Error Recall Across Review Budgets", fontsize=14)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)


def obtain_ngram_scores(eir_data):
    """在含 sklearn 的项目虚拟环境中计算一次 n-gram OOF 分数。"""
    try:
        import sklearn  # noqa: F401

        return pd.concat(
            [
                data.assign(char_ngram=char_ngram_oof(data))[
                    ["model", "sample_id", "char_ngram"]
                ]
                for model in MODELS
                for data in [
                    eir_data.loc[eir_data["model"].eq(model)].reset_index(drop=True)
                ]
            ],
            ignore_index=True,
        )
    except ModuleNotFoundError:
        venv_python = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
        if not venv_python.exists():
            raise RuntimeError("当前 Python 缺少 sklearn，且找不到项目 .venv。")
        temp_path = Path(tempfile.gettempdir()) / "rq3a_char_ngram_oof.csv"
        try:
            subprocess.run(
                [str(venv_python), str(Path(__file__).resolve()), "--ngram-only", str(temp_path)],
                check=True,
            )
            return pd.read_csv(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)


def save_ngram_scores(output_path):
    """供主进程调用：只计算临时 n-gram 分数，不生成正式结果。"""
    data = pd.read_csv(EIR_FILE, encoding="utf-8-sig")
    validate_eir_data(data)
    result = []
    for model in MODELS:
        model_data = data.loc[data["model"].eq(model)].reset_index(drop=True)
        model_data["char_ngram"] = char_ngram_oof(model_data)
        result.append(model_data[["model", "sample_id", "char_ngram"]])
    pd.concat(result, ignore_index=True).to_csv(output_path, index=False)


def main():
    """读取数据、计算曲线，并保存唯一的 Excel 和 PNG。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    eir_data = pd.read_csv(EIR_FILE, encoding="utf-8-sig")
    validate_eir_data(eir_data)
    ngram_scores = obtain_ngram_scores(eir_data)

    all_rows = []
    for model in MODELS:
        data = eir_data.loc[eir_data["model"].eq(model)].reset_index(drop=True)
        merged = load_main_predictions(model, data)
        merged = merged.merge(
            ngram_scores.loc[ngram_scores["model"].eq(model)],
            on=["model", "sample_id"],
            how="left",
            validate="one_to_one",
        )
        if merged["char_ngram"].isna().any():
            raise ValueError(f"{model} 缺少字符 n-gram 分数。")
        scores = {
            "eir": merged["eir"].to_numpy(),
            "char_ngram": merged["char_ngram"].to_numpy(),
            "category": category_risk(model, merged["predicted_label"]),
            "confidence": 1 - merged["confidence"].to_numpy(),
        }
        all_rows.extend(recall_rows(model, merged["error_yn"], scores))

    detail = pd.DataFrame(all_rows)
    macro = (
        detail.groupby(["method", "budget_pct"], as_index=False)
        .agg(recall=("recall", "mean"), precision=("precision", "mean"), lift=("lift", "mean"))
    )

    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        detail.to_excel(writer, sheet_name="recall_at_k", index=False)
        macro.to_excel(writer, sheet_name="macro_average", index=False)
    make_figure(detail, macro)

    print(f"完成：{EXCEL_FILE}")
    print(f"完成：{FIGURE_FILE}")
    print("Excel 工作表：recall_at_k（逐模型）与 macro_average（模型宏平均）")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--ngram-only":
        save_ngram_scores(Path(sys.argv[2]))
    else:
        main()
