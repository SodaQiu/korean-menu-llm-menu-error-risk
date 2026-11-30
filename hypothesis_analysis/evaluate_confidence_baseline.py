"""Evaluate self-reported confidence as a post-inference risk baseline.

The risk score is ``1 - confidence``. No model is fitted and no new OOF
predictions are generated; results are printed to the console only.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = ROOT / "few_shot_exam" / "outputs"
OOF_FILE = (
    ROOT
    / "hypothesis_analysis"
    / "prediction_analysis"
    / "outputs"
    / "eir_scores_oof_v1.csv"
)
MODELS = ("gpt", "claude", "gemini")
BUDGET = 0.20
SEED = 42


def calculate_metrics(labels, risk_scores):
    """Use the same ranking and fixed tie-breaking rule as the existing analysis."""
    labels = np.asarray(labels, dtype=int)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if labels.ndim != 1 or risk_scores.ndim != 1 or len(labels) != len(risk_scores):
        raise ValueError("Labels and scores must be one-dimensional and equally sized.")
    if len(labels) == 0 or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Labels must be a non-empty binary vector.")
    if not np.isfinite(risk_scores).all():
        raise ValueError("Confidence-derived risk scores must be finite.")

    jitter = np.random.default_rng(SEED).uniform(0, 1e-9, len(risk_scores))
    ranked_scores = risk_scores + jitter
    order = np.argsort(-ranked_scores)
    ranked_labels = labels[order]

    n = len(labels)
    errors = int(labels.sum())
    if errors == 0 or errors == n:
        raise ValueError("Both error and non-error observations are required.")
    review_n = int(round(n * BUDGET))

    ranks = pd.Series(ranked_scores).rank().to_numpy()
    auroc = (
        ranks[labels == 1].sum() - errors * (errors + 1) / 2
    ) / (errors * (n - errors))

    cumulative_errors = np.cumsum(ranked_labels)
    precision_at_rank = cumulative_errors / np.arange(1, n + 1)
    auprc = (precision_at_rank * ranked_labels).sum() / errors
    recall_at_20 = ranked_labels[:review_n].sum() / errors
    lift_at_20 = recall_at_20 / BUDGET

    return auroc, auprc, recall_at_20, lift_at_20


def main():
    oof = pd.read_csv(OOF_FILE, encoding="utf-8-sig")
    required = {"sample_id", "error_yn", "model"}
    if missing := required.difference(oof.columns):
        raise ValueError(f"OOF reference file is missing columns: {sorted(missing)}")
    if set(oof["model"].unique()) != set(MODELS):
        raise ValueError("OOF reference file does not contain the expected models.")
    if oof.duplicated(["model", "sample_id"]).any():
        raise ValueError("Each model-sample_id pair must be unique in the OOF reference.")

    print("Confidence risk = 1 - self-reported confidence")
    print("No model fitting or new OOF generation is performed.\n")

    for model in MODELS:
        reference = oof.loc[
            oof["model"].eq(model), ["sample_id", "error_yn"]
        ].copy()
        predictions = pd.read_excel(
            PREDICTION_DIR / f"{model}_few_shot_main_evaluation_results.xlsx",
            sheet_name="predictions",
            usecols=["sample_id", "confidence", "confidence_valid", "error_yn"],
        )

        if predictions["sample_id"].isna().any() or predictions["sample_id"].duplicated().any():
            raise ValueError(f"{model}: prediction sample IDs must be complete and unique")
        predictions["confidence"] = pd.to_numeric(predictions["confidence"], errors="coerce")
        predictions["confidence_valid"] = pd.to_numeric(
            predictions["confidence_valid"], errors="coerce"
        )
        predictions["error_yn"] = pd.to_numeric(predictions["error_yn"], errors="coerce")
        if not predictions["confidence_valid"].eq(1).all():
            raise ValueError(f"{model}: invalid confidence values found")
        if predictions["confidence"].isna().any() or not predictions["confidence"].between(0, 1).all():
            raise ValueError(f"{model}: confidence must be numeric and lie in [0, 1]")
        if not set(predictions["error_yn"].dropna().astype(int).unique()).issubset({0, 1}):
            raise ValueError(f"{model}: error_yn must contain only 0 and 1")

        data = reference.merge(
            predictions,
            on="sample_id",
            how="inner",
            validate="one_to_one",
            suffixes=("_oof", "_prediction"),
        )
        labels_match = np.array_equal(
            data["error_yn_oof"].to_numpy(dtype=int),
            data["error_yn_prediction"].to_numpy(dtype=int),
        )
        if len(data) != len(reference) or not labels_match:
            raise ValueError(f"{model}: evaluation samples or error labels do not match")

        risk = 1.0 - data["confidence"].to_numpy(dtype=float)
        auroc, auprc, recall, lift = calculate_metrics(
            data["error_yn_oof"], risk
        )

        print(f"{model.upper()} (n={len(data)}, errors={int(data['error_yn_oof'].sum())})")
        print(f"  AUROC:     {auroc:.3f}")
        print(f"  AUPRC:     {auprc:.3f}")
        print(f"  Recall@20: {recall:.3f}")
        print(f"  Lift@20:   {lift:.2f}\n")


if __name__ == "__main__":
    main()
