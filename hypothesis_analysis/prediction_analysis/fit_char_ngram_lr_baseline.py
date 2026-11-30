"""Fit the standalone character n-gram + logistic-regression risk baseline.

The dependent variable is ``error_yn`` under the fixed 5-shot condition:
1 indicates an incorrect LLM classification and 0 indicates a correct one.
The implementation and hyperparameters are extracted unchanged from
``fit_rq3a_baselines.py``; the category-risk baseline is intentionally omitted.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


warnings.filterwarnings("ignore")

OUT = Path(__file__).resolve().parent / "outputs"
SEED = 42
K = 5
BUDGET = 0.20


METRIC_COLUMNS = ["AUROC", "AUPRC", "RecallAt20", "LiftAt20", "Brier"]
REQUIRED_COLUMNS = {
    "sample_id",
    "menu_name",
    "menu_group",
    "fold",
    "error_yn",
    "model",
}


def metrics(y, score):
    """Calculate the same risk-prediction metrics as the combined script."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score):
        raise ValueError("Labels and scores must be one-dimensional and equally sized.")
    if len(y) == 0 or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be a non-empty binary vector.")
    if not np.isfinite(score).all():
        raise ValueError("Risk scores contain missing or non-finite values.")

    brier = np.mean((y - score) ** 2)
    jitter = np.random.default_rng(SEED).uniform(0, 1e-9, len(score))
    ranked_score = score + jitter
    order = np.argsort(-ranked_score)
    ranked_y = y[order]
    n = len(ranked_y)
    n_positive = int(ranked_y.sum())
    if n_positive == 0 or n_positive == n:
        raise ValueError("Both error and non-error observations are required.")
    k = int(round(n * BUDGET))
    ranks = pd.Series(ranked_score).rank().values
    auroc = (
        ranks[y == 1].sum() - n_positive * (n_positive + 1) / 2
    ) / (n_positive * (n - n_positive))
    cumulative_positive = np.cumsum(ranked_y)
    precision_at_rank = cumulative_positive / np.arange(1, n + 1)
    return {
        "n": n,
        "errors": n_positive,
        "AUROC": auroc,
        "AUPRC": (precision_at_rank * ranked_y).sum() / n_positive,
        "RecallAt20": ranked_y[:k].sum() / n_positive,
        "LiftAt20": ranked_y[:k].sum() / n_positive / BUDGET,
        "Brier": brier,
    }


def validate_scores(scores):
    """Validate the frozen sample, shared folds, and model-specific labels."""
    missing = REQUIRED_COLUMNS.difference(scores.columns)
    if missing:
        raise ValueError(f"EIR score file is missing columns: {sorted(missing)}")
    if set(scores["model"].unique()) != {"gpt", "claude", "gemini"}:
        raise ValueError("EIR score file does not contain the three expected models.")
    if scores.duplicated(["model", "sample_id"]).any():
        raise ValueError("Each model-sample_id pair must be unique.")
    if not set(scores["fold"].dropna().astype(int).unique()).issubset(set(range(K))):
        raise ValueError("Fold values must be integers from 0 to 4.")
    if not set(scores["error_yn"].dropna().astype(int).unique()).issubset({0, 1}):
        raise ValueError("error_yn must contain only 0 and 1.")
    if scores[["sample_id", "menu_name", "menu_group", "fold", "error_yn"]].isna().any().any():
        raise ValueError("Required n-gram analysis fields contain missing values.")

    reference = None
    for model in ("gpt", "claude", "gemini"):
        model_rows = scores.loc[scores["model"].eq(model)].sort_values("sample_id")
        sample_folds = tuple(zip(model_rows["sample_id"], model_rows["fold"].astype(int)))
        if reference is None:
            reference = sample_folds
        elif sample_folds != reference:
            raise ValueError("Models do not share identical sample IDs and folds.")

    group_fold_counts = scores.groupby("menu_group")["fold"].nunique()
    if group_fold_counts.gt(1).any():
        raise ValueError("A normalized menu-name group appears in multiple folds.")


def main():
    scores = pd.read_csv(OUT / "eir_scores_oof_v1.csv", encoding="utf-8-sig")
    validate_scores(scores)
    fold_rows = []
    summary_rows = []
    overall_rows = []

    for model in ["gpt", "claude", "gemini"]:
        data = scores[scores.model == model].reset_index(drop=True)
        y = data.error_yn.values
        menu_names = data.menu_name.astype(str).values
        oof = np.full(len(data), np.nan)
        model_fold_rows = []

        print(f"\n{'=' * 72}")
        print(f"Model: {model.upper()}")
        print(f"{'=' * 72}")

        for fold in range(K):
            train_idx = data.index[data.fold != fold]
            test_idx = data.index[data.fold == fold]
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                min_df=2,
            )
            x_train = vectorizer.fit_transform(menu_names[train_idx])
            x_test = vectorizer.transform(menu_names[test_idx])
            classifier = LogisticRegression(max_iter=2000, C=1.0).fit(
                x_train,
                y[train_idx],
            )
            oof[test_idx] = classifier.predict_proba(x_test)[:, 1]
            fold_result = {
                "model": model,
                "fold": fold + 1,
                **metrics(y[test_idx], oof[test_idx]),
            }
            fold_rows.append(fold_result)
            model_fold_rows.append(fold_result)

            print(f"\nFold {fold + 1}")
            print(f"n = {fold_result['n']}, errors = {fold_result['errors']}")
            print(
                f"AUROC = {fold_result['AUROC']:.4f}, "
                f"AUPRC = {fold_result['AUPRC']:.4f}, "
                f"Recall@20% = {fold_result['RecallAt20']:.4f}, "
                f"Lift@20% = {fold_result['LiftAt20']:.4f}, "
                f"Brier = {fold_result['Brier']:.4f}"
            )

        if np.isnan(oof).any():
            raise ValueError(f"{model}: OOF predictions do not cover every sample.")

        overall_result = {
            "signal": f"{model}:char n-gram(input)",
            **metrics(y, oof),
        }
        overall_rows.append(overall_result)
        print("\nPooled OOF performance")
        print(
            f"AUROC = {overall_result['AUROC']:.4f}, "
            f"AUPRC = {overall_result['AUPRC']:.4f}, "
            f"Recall@20% = {overall_result['RecallAt20']:.4f}, "
            f"Lift@20% = {overall_result['LiftAt20']:.4f}, "
            f"Brier = {overall_result['Brier']:.4f}"
        )

        group = pd.DataFrame(model_fold_rows)
        summary_row = {
            "model": model,
            "folds": len(group),
            "n_total": int(group["n"].sum()),
            "errors_total": int(group["errors"].sum()),
        }
        for column in METRIC_COLUMNS:
            summary_row[f"{column}_mean"] = group[column].mean()
            summary_row[f"{column}_sd"] = group[column].std(ddof=1)
        summary_rows.append(summary_row)

        print(f"\n{model.upper()} five-fold mean ± SD")
        for column in METRIC_COLUMNS:
            print(
                f"{column}: {summary_row[f'{column}_mean']:.4f} "
                f"± {summary_row[f'{column}_sd']:.4f}"
            )

    fold_results = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows)
    overall = pd.DataFrame(overall_rows)

    overall_output_path = OUT / "char_ngram_lr_metrics.csv"
    fold_output_path = OUT / "char_ngram_lr_fold_metrics.csv"
    summary_output_path = OUT / "char_ngram_lr_fold_summary.csv"
    overall.to_csv(overall_output_path, index=False, encoding="utf-8-sig")
    fold_results.to_csv(fold_output_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved pooled OOF results: {overall_output_path}")
    print(f"\nSaved per-fold results: {fold_output_path}")
    print(f"Saved mean/SD summary: {summary_output_path}")


if __name__ == "__main__":
    main()
