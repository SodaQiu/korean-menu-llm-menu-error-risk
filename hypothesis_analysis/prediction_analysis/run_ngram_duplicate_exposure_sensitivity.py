"""Duplicate/exposure sensitivity analysis for the character n-gram baseline."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from run_duplicate_exposure_sensitivity import (
    FLAGS,
    FLAG_COLUMNS,
    SCORES,
    metrics,
    validate_inputs,
)


K = 5
MODELS = ("gpt", "claude", "gemini")


def validate_ngram_inputs(scores):
    required = {"sample_id", "menu_name", "menu_group", "fold", "error_yn", "model"}
    if missing := required.difference(scores.columns):
        raise ValueError(f"N-gram input is missing columns: {sorted(missing)}")
    if scores[list(required)].isna().any().any():
        raise ValueError("Required n-gram fields contain missing values.")
    if not set(scores["fold"].astype(int).unique()).issubset(set(range(K))):
        raise ValueError("Fold values must be integers from 0 to 4.")
    if scores.groupby("menu_group")["fold"].nunique().gt(1).any():
        raise ValueError("A normalized menu-name group appears in multiple folds.")

    reference = None
    for model in MODELS:
        data = scores.loc[scores["model"].eq(model)].sort_values("sample_id")
        sample_folds = tuple(zip(data["sample_id"], data["fold"].astype(int)))
        if reference is None:
            reference = sample_folds
        elif sample_folds != reference:
            raise ValueError("Models do not share identical sample IDs and folds.")


def char_ngram_oof(scores):
    oof = pd.Series(np.nan, index=scores.index, dtype=float)
    for model in scores["model"].unique():
        data = scores.loc[scores["model"].eq(model)]
        text = data["menu_name"].astype(str).to_numpy()
        y = data["error_yn"].astype(int).to_numpy()
        folds = data["fold"].astype(int).to_numpy()

        for fold in range(K):
            train = folds != fold
            test = folds == fold
            vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), min_df=2
            )
            x_train = vectorizer.fit_transform(text[train])
            x_test = vectorizer.transform(text[test])
            classifier = LogisticRegression(max_iter=2000, C=1.0).fit(
                x_train, y[train]
            )
            oof.loc[data.index[test]] = classifier.predict_proba(x_test)[:, 1]

    if oof.isna().any():
        raise ValueError("N-gram OOF predictions do not cover every sample.")
    return oof


def main():
    scores = pd.read_csv(SCORES, encoding="utf-8-sig")
    flags = pd.read_csv(FLAGS, encoding="utf-8-sig")
    validate_inputs(scores, flags)
    validate_ngram_inputs(scores)

    data = scores.merge(
        flags[["sample_id", *FLAG_COLUMNS]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )
    data[FLAG_COLUMNS] = data[FLAG_COLUMNS].fillna(0).astype(int)
    data["all_flagged"] = data[FLAG_COLUMNS].max(axis=1)
    subsets = {
        "Full sample": pd.Series(True, index=data.index),
        "Exclude all flagged 559": data["all_flagged"].eq(0),
    }

    print("Character n-gram: char_wb (2, 4), min_df=2; logistic regression C=1.0.")
    print("Tie rule: risk score descending, then sample_id ascending.")
    print("Review size: k = round(n * 0.20); Lift = Recall@20% / (k / n).")

    by_subset = {name: [] for name in subsets}
    for model in MODELS:
        print(f"\n{model.upper()}")
        for name, keep in subsets.items():
            sample = data[data["model"].eq(model) & keep].copy()
            sample["char_ngram"] = char_ngram_oof(sample)
            result = metrics(
                sample["error_yn"], sample["char_ngram"], sample["sample_id"]
            )
            by_subset[name].append(result)
            print(
                f"{name}: n={len(sample)}, AUROC={result['auroc']:.4f}, "
                f"AUPRC={result['auprc']:.4f}, Recall@20={result['recall']:.4f}, "
                f"Lift@20={result['lift']:.4f}"
            )

    print("\nTHREE-MODEL AVERAGE")
    for name, results in by_subset.items():
        print(
            f"{name}: AUROC={np.mean([r['auroc'] for r in results]):.4f}, "
            f"AUPRC={np.mean([r['auprc'] for r in results]):.4f}, "
            f"Recall@20={np.mean([r['recall'] for r in results]):.4f}, "
            f"Lift@20={np.mean([r['lift'] for r in results]):.4f}"
        )


if __name__ == "__main__":
    main()
