from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parents[1]
SCORES = HERE / "outputs" / "eir_scores_oof_v1.csv"
FLAGS = HERE / "중복노출플래그_통합_sample_ids.csv"
MAIN_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
BUDGET = 0.20
K = 5
DESIGN = (
    "C(h1_level) + dict_oov_yn + dict_oov_ratio + no_valid_token_yn + "
    "menu_char_len + C(industry_group) + C(quarter)"
)
FLAG_COLUMNS = ["pilot_405", "dev_dup_163", "fewshot_dup_43"]
EXPECTED_FLAG_COUNTS = {
    "pilot_405": 405,
    "dev_dup_163": 163,
    "fewshot_dup_43": 43,
}
EXPECTED_UNION = 559


def metrics(y, score, sample_id):
    """Calculate standard ranking metrics with deterministic tie handling.

    AUROC and AUPRC use scikit-learn's standard implementations. Recall@20%
    ranks observations by decreasing risk score and then by increasing
    ``sample_id`` when scores are tied. Lift uses the realized review fraction
    ``k / n``, where ``k = round(n * BUDGET)``.
    """
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    sample_id = np.asarray(sample_id)
    if (
        y.ndim != 1
        or score.ndim != 1
        or sample_id.ndim != 1
        or not (len(y) == len(score) == len(sample_id))
    ):
        raise ValueError(
            "Labels, scores, and sample IDs must be one-dimensional and equally sized."
        )
    if len(y) == 0 or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be a non-empty binary vector.")
    if not np.isfinite(score).all():
        raise ValueError("EIR scores contain missing or non-finite values.")
    if pd.isna(sample_id).any() or pd.Series(sample_id).duplicated().any():
        raise ValueError("Sample IDs must be complete and unique within each subset.")

    n = len(y)
    errors = int(y.sum())
    if errors == 0 or errors == n:
        raise ValueError("Both error and non-error observations are required.")
    k = max(1, min(n, int(round(n * BUDGET))))
    realized_budget = k / n

    ranked = pd.DataFrame(
        {"error_yn": y, "risk_score": score, "sample_id": sample_id}
    ).sort_values(
        ["risk_score", "sample_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    recall = ranked["error_yn"].iloc[:k].sum() / errors
    return {
        "auroc": roc_auc_score(y, score),
        "auprc": average_precision_score(y, score),
        "recall": recall,
        "lift": recall / realized_budget,
        "review_n": k,
        "review_fraction": realized_budget,
    }


def validate_inputs(scores, flags):
    """Check the frozen OOF scores and the prespecified exposure flags."""
    score_required = {"sample_id", "model", "error_yn", "eir"}
    if missing := score_required.difference(scores.columns):
        raise ValueError(f"OOF score file is missing columns: {sorted(missing)}")
    if set(scores["model"].unique()) != {"gpt", "claude", "gemini"}:
        raise ValueError("OOF score file does not contain the expected models.")
    if scores.duplicated(["model", "sample_id"]).any():
        raise ValueError("Each model-sample_id pair must be unique.")

    flag_required = {"sample_id", *FLAG_COLUMNS}
    if missing := flag_required.difference(flags.columns):
        raise ValueError(f"Exposure flag file is missing columns: {sorted(missing)}")
    if flags["sample_id"].isna().any() or flags["sample_id"].duplicated().any():
        raise ValueError("Exposure flag sample IDs must be complete and unique.")
    for column in FLAG_COLUMNS:
        flags[column] = pd.to_numeric(flags[column], errors="coerce")
        if flags[column].isna().any() or not set(flags[column].unique()).issubset({0, 1}):
            raise ValueError(f"{column} must contain only 0 and 1.")
        observed = int(flags[column].sum())
        if observed != EXPECTED_FLAG_COUNTS[column]:
            raise ValueError(
                f"{column} contains {observed} flagged samples; "
                f"expected {EXPECTED_FLAG_COUNTS[column]}."
            )

    if not flags.loc[flags["fewshot_dup_43"].eq(1), "dev_dup_163"].eq(1).all():
        raise ValueError("The 43 few-shot duplicates must be a subset of the 163 development duplicates.")
    union_count = int(flags[FLAG_COLUMNS].max(axis=1).sum())
    if union_count != EXPECTED_UNION:
        raise ValueError(f"Flag union contains {union_count} samples; expected {EXPECTED_UNION}.")

    score_ids = set(scores["sample_id"])
    unknown_ids = set(flags["sample_id"]).difference(score_ids)
    if unknown_ids:
        raise ValueError(f"Exposure flags contain {len(unknown_ids)} unknown sample IDs.")

    model_id_sets = [
        set(scores.loc[scores["model"].eq(model), "sample_id"])
        for model in ("gpt", "claude", "gemini")
    ]
    if not all(ids == model_id_sets[0] for ids in model_id_sets[1:]):
        raise ValueError("Models do not share an identical evaluation sample.")


def eir_oof(scores):
    oof = pd.Series(np.nan, index=scores.index, dtype=float)
    for model in scores["model"].unique():
        data = scores.loc[scores["model"].eq(model)]
        for fold in range(K):
            train = data.loc[data["fold"].ne(fold)]
            test = data.loc[data["fold"].eq(fold)]
            classifier = sm.GLM.from_formula(
                f"error_yn ~ {DESIGN}",
                data=train,
                family=sm.families.Binomial(),
            ).fit()
            oof.loc[test.index] = classifier.predict(test)

    if oof.isna().any():
        raise ValueError("EIR OOF predictions do not cover every sample.")
    return oof


def main():
    scores = pd.read_csv(SCORES, encoding="utf-8-sig")
    flags = pd.read_csv(FLAGS, encoding="utf-8-sig")
    validate_inputs(scores, flags)
    meta = pd.read_excel(MAIN_FILE, sheet_name="data")[[
        "sample_row_id", "industry_group", "quarter"
    ]].rename(columns={"sample_row_id": "sample_id"})
    scores = scores.merge(meta, on="sample_id", how="left", validate="many_to_one")
    scores["menu_char_len"] = scores["menu_name"].astype(str).str.len()
    data = scores.merge(
        flags[["sample_id", *FLAG_COLUMNS]], on="sample_id", how="left",
        validate="many_to_one",
    )
    if len(data) != len(scores):
        raise ValueError("Merging exposure flags changed the number of OOF score rows.")
    data[FLAG_COLUMNS] = data[FLAG_COLUMNS].fillna(0).astype(int)
    data["all_flagged"] = data[FLAG_COLUMNS].max(axis=1)

    subsets = {
        "Full sample": pd.Series(True, index=data.index),
        "Exclude all flagged 559": data["all_flagged"].eq(0),
    }

    print("Tie rule: risk score descending, then sample_id ascending.")
    print("Review size: k = round(n * 0.20); Lift = Recall@20% / (k / n).")

    for model in ("gpt", "claude", "gemini"):
        print(f"\n{model.upper()}")
        for name, keep in subsets.items():
            d = data[data["model"].eq(model) & keep].copy()
            d["eir"] = eir_oof(d)
            result = metrics(d["error_yn"], d["eir"], d["sample_id"])
            print(
                f"{name}: n={len(d)}, AUROC={result['auroc']:.3f}, "
                f"AUPRC={result['auprc']:.3f}, "
                f"Recall@20={result['recall']:.3f}, Lift@20={result['lift']:.2f}"
            )


if __name__ == "__main__":
    main()
