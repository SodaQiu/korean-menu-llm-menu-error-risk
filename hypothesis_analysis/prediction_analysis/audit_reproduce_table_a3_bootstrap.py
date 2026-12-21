"""Independent audit reproduction for Table A3 and paired bootstrap results.

This script only reads frozen project inputs and writes new files under
``audit_outputs``.  It does not import the original analysis implementations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "audit_outputs"
SCORES_FILE = HERE / "outputs" / "eir_scores_oof_v1.csv"
FLAGS_FILE = HERE / "중복노출플래그_통합_sample_ids.csv"
COMPLETED_TABLE_A3_OOF_FILE = HERE / "outputs" / "tableA3_ngram_sensitivity_oof.csv"
BOOTSTRAP_OUTPUT_FILE = OUT / "ngram_vs_confidence_category_bootstrap_jitter.csv"
BOOTSTRAP_DISPLAY_FILE = OUT / "ngram_vs_confidence_category_bootstrap_jitter_4dp.csv"
PRED_DIR = ROOT / "few_shot_exam" / "outputs"
SEED = 42
FOLDS = 5
BUDGET = 0.20
BOOTSTRAP_REPS = 2000
MODELS = ("gpt", "claude", "gemini")
FLAG_COLUMNS = ("pilot_405", "dev_dup_163", "fewshot_dup_43")


# Same fallback convention as fit_rq3a_baselines.py: read the released copy
# under "outputs" when present, otherwise the maintainer's local
# "previous versions" folder.
_DEV_DIR = ROOT / "development_sampling_shot_experiments" / "final_fewshot_selection_5repeat_3fold"
DEV_FILES = {
    "gpt": _DEV_DIR
    / ("outputs" if (_DEV_DIR / "outputs" / "development_fewshot_selection_results.xlsx").exists() else "previous versions")
    / "development_fewshot_selection_results.xlsx",
    "claude": _DEV_DIR
    / ("outputs" if (_DEV_DIR / "outputs" / "development_fewshot_selection_results_claude.xlsx").exists() else "previous versions")
    / "development_fewshot_selection_results_claude.xlsx",
    "gemini": ROOT
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "gemini_7shot_sensitivity"
    / "gemini_7shot_sensitivity_results.xlsx",
}


def validate_inputs(scores, flags):
    required = {"sample_id", "menu_name", "menu_group", "fold", "error_yn", "model"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")
    if scores.duplicated(["model", "sample_id"]).any():
        raise ValueError("Duplicate model/sample_id pairs")
    if set(scores.model.unique()) != set(MODELS):
        raise ValueError("Unexpected model set")
    reference = None
    for model in MODELS:
        d = scores[scores.model.eq(model)].sort_values("sample_id")
        current = tuple(zip(d.sample_id, d.fold.astype(int)))
        if reference is None:
            reference = current
        elif current != reference:
            raise ValueError("Sample/fold alignment differs across models")
    if scores.groupby("menu_group").fold.nunique().gt(1).any():
        raise ValueError("A menu_group crosses folds")
    if flags.sample_id.duplicated().any():
        raise ValueError("Duplicate flag sample_id")
    expected = {"pilot_405": 405, "dev_dup_163": 163, "fewshot_dup_43": 43}
    for column, count in expected.items():
        if int(flags[column].sum()) != count:
            raise ValueError(f"Unexpected {column} count")
    if int(flags[list(FLAG_COLUMNS)].max(axis=1).sum()) != 559:
        raise ValueError("Unexpected flag union")


def fit_ngram_oof(data):
    text = data.menu_name.astype(str).to_numpy()
    y = data.error_yn.astype(int).to_numpy()
    fold = data.fold.astype(int).to_numpy()
    oof = np.full(len(data), np.nan)
    for held_out in range(FOLDS):
        train = fold != held_out
        test = fold == held_out
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), min_df=2
        )
        x_train = vectorizer.fit_transform(text[train])
        x_test = vectorizer.transform(text[test])
        classifier = LogisticRegression(max_iter=2000, C=1.0)
        classifier.fit(x_train, y[train])
        oof[test] = classifier.predict_proba(x_test)[:, 1]
    if np.isnan(oof).any():
        raise ValueError("Incomplete OOF predictions")
    return oof


def table_a3_metrics(y, score):
    """N-gram metrics using native tie handling and nominal 20% lift."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    ranked_y = y[order]
    n = len(y)
    positives = int(y.sum())
    k = int(round(n * BUDGET))
    auroc = roc_auc_score(y, score)
    auprc = average_precision_score(y, score)
    recall = ranked_y[:k].sum() / positives
    return {
        "n": n,
        "errors": positives,
        "AUROC": auroc,
        "AUPRC": auprc,
        "RecallAt20": recall,
        "LiftAt20": recall / BUDGET,
        "review_n": k,
    }


def make_table_a3(scores, flags):
    flags = flags.copy()
    flags["all_flagged"] = flags[list(FLAG_COLUMNS)].max(axis=1)
    data = scores.merge(
        flags[["sample_id", *FLAG_COLUMNS, "all_flagged"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
    )
    data[[*FLAG_COLUMNS, "all_flagged"]] = data[
        [*FLAG_COLUMNS, "all_flagged"]
    ].fillna(0).astype(int)
    subsets = (
        ("Full sample", None),
        ("Excluding pilot-exposed cases", "pilot_405"),
        ("Excluding development-name duplicates", "dev_dup_163"),
        ("Excluding few-shot-name duplicates", "fewshot_dup_43"),
        ("Excluding all flagged cases", "all_flagged"),
    )
    rows = []
    full_predictions = {}
    for model in MODELS:
        full = data[data.model.eq(model)].copy().reset_index(drop=True)
        full["ngram_oof"] = fit_ngram_oof(full)
        full_predictions[model] = full
        for subset_name, flag in subsets:
            sample = full if flag is None else full[full[flag].eq(0)].copy()
            eval_result = table_a3_metrics(sample.error_yn, sample.ngram_oof)
            rows.append({"method": "Eval-only", "model": model, "subset": subset_name, **eval_result})
            if flag is None:
                refit_score = sample.ngram_oof.to_numpy()
            else:
                refit_score = fit_ngram_oof(sample.reset_index(drop=True))
            refit_result = table_a3_metrics(sample.error_yn, refit_score)
            rows.append({"method": "Refit", "model": model, "subset": subset_name, **refit_result})
    result = pd.DataFrame(rows)
    metric_columns = ["AUROC", "AUPRC", "RecallAt20", "LiftAt20"]
    for method in ("Refit", "Eval-only"):
        for model in MODELS:
            mask = result.method.eq(method) & result.model.eq(model)
            full = result.loc[mask & result.subset.eq("Full sample")].iloc[0]
            for metric in metric_columns:
                result.loc[mask, f"delta_{metric}_vs_full"] = (
                    result.loc[mask, metric] - full[metric]
                )
    return result, full_predictions


def bootstrap_values(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    jitter = np.random.default_rng(SEED).uniform(0, 1e-9, len(score))
    ranked_score = score + jitter
    k = int(round(len(y) * BUDGET))
    order = np.argsort(-ranked_score)
    return np.array(
        [
            roc_auc_score(y, ranked_score),
            average_precision_score(y, ranked_score),
            y[order[:k]].sum() / y.sum(),
        ]
    )


def paired_bootstrap(y, score_a, score_b, groups=None):
    y = np.asarray(y, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    point = bootstrap_values(y, score_a) - bootstrap_values(y, score_b)
    rng = np.random.default_rng(SEED)
    differences = np.full((BOOTSTRAP_REPS, 3), np.nan)
    if groups is None:
        for i in range(BOOTSTRAP_REPS):
            index = rng.integers(0, len(y), len(y))
            differences[i] = bootstrap_values(y[index], score_a[index]) - bootstrap_values(
                y[index], score_b[index]
            )
    else:
        groups = np.asarray(groups)
        unique_groups = pd.unique(groups)
        members = {group: np.flatnonzero(groups == group) for group in unique_groups}
        for i in range(BOOTSTRAP_REPS):
            chosen = rng.integers(0, len(unique_groups), len(unique_groups))
            index = np.concatenate([members[unique_groups[j]] for j in chosen])
            differences[i] = bootstrap_values(y[index], score_a[index]) - bootstrap_values(
                y[index], score_b[index]
            )
    lower, upper = np.percentile(differences, [2.5, 97.5], axis=0)
    return point, lower, upper


def make_bootstrap(full_predictions):
    rows = []
    metric_names = ("AUROC", "AUPRC", "RecallAt20")
    for model in MODELS:
        d = full_predictions[model].copy()
        prediction_file = PRED_DIR / f"{model}_few_shot_main_evaluation_results.xlsx"
        predictions = pd.read_excel(prediction_file, sheet_name="predictions")[
            ["sample_id", "predicted_label", "confidence", "confidence_valid", "error_yn"]
        ]
        d = d.merge(
            predictions,
            on="sample_id",
            how="left",
            validate="one_to_one",
            suffixes=("", "_prediction"),
        )
        if not d.error_yn.eq(d.error_yn_prediction).all():
            raise ValueError(f"{model}: label alignment failure")
        d["confidence"] = pd.to_numeric(d.confidence, errors="coerce")
        if (
            d.predicted_label.isna().any()
            or not d.confidence_valid.eq(1).all()
            or not d.confidence.between(0, 1).all()
        ):
            raise ValueError(f"{model}: invalid confidence")
        dev = pd.read_excel(DEV_FILES[model], sheet_name="predictions")
        dev5 = dev[dev.shot.eq(5)]
        category_error = 1 - dev5.groupby("predicted_label").correct.mean()
        overall_error = 1 - dev5.correct.mean()
        baselines = {
            "Confidence": 1 - pd.to_numeric(d.confidence).to_numpy(),
            "Category Risk": d.predicted_label.map(category_error).fillna(overall_error).to_numpy(),
        }
        y = d.error_yn.to_numpy()
        ngram = d.ngram_oof.to_numpy()
        for baseline, baseline_score in baselines.items():
            for level, groups in (
                ("sample", None),
                ("menu_group_cluster", d.menu_group.to_numpy()),
            ):
                point, lower, upper = paired_bootstrap(y, ngram, baseline_score, groups)
                for metric, estimate, lo, hi in zip(metric_names, point, lower, upper):
                    rows.append(
                        {
                            "model": model,
                            "comparison": f"n-gram vs. {baseline}",
                            "bootstrap_level": level,
                            "metric": metric,
                            "difference": estimate,
                            "ci_lower": lo,
                            "ci_upper": hi,
                            "ci_contains_zero_unrounded": bool(lo <= 0 <= hi),
                            "bootstrap_replicates": BOOTSTRAP_REPS,
                            "ci_method": "percentile",
                            "seed": SEED,
                            "tie_handling": "seed-42 U(0, 1e-9) jitter",
                        }
                    )
    return pd.DataFrame(rows)


def load_completed_full_predictions(scores):
    """Load the completed Table A3 Full-sample Refit OOF without refitting."""
    completed = pd.read_csv(COMPLETED_TABLE_A3_OOF_FILE, encoding="utf-8-sig")
    required = {"sample_id", "Model", "Method", "Condition", "ngram_oof"}
    missing = required.difference(completed.columns)
    if missing:
        raise ValueError(f"Completed Table A3 OOF is missing columns: {sorted(missing)}")
    completed = completed[
        completed.Method.eq("Refit") & completed.Condition.eq("Full sample")
    ].copy()
    completed["model"] = completed.Model.str.lower()

    full_predictions = {}
    for model in MODELS:
        base = scores[scores.model.eq(model)].copy().reset_index(drop=True)
        oof = completed.loc[completed.model.eq(model), ["sample_id", "ngram_oof"]]
        if len(base) != 4574 or len(oof) != 4574 or oof.sample_id.duplicated().any():
            raise ValueError(f"{model}: completed Full-sample OOF does not contain 4,574 unique samples")
        merged = base.merge(oof, on="sample_id", how="left", validate="one_to_one")
        if merged.ngram_oof.isna().any() or not np.isfinite(merged.ngram_oof).all():
            raise ValueError(f"{model}: incomplete completed Full-sample OOF alignment")
        full_predictions[model] = merged
    return full_predictions


def main():
    OUT.mkdir(exist_ok=True)
    scores = pd.read_csv(SCORES_FILE, encoding="utf-8-sig")
    flags = pd.read_csv(FLAGS_FILE, encoding="utf-8-sig")
    validate_inputs(scores, flags)
    full_predictions = load_completed_full_predictions(scores)
    bootstrap = make_bootstrap(full_predictions)
    bootstrap.to_csv(BOOTSTRAP_OUTPUT_FILE, index=False, encoding="utf-8-sig")
    display = bootstrap.copy()
    for column in ("difference", "ci_lower", "ci_upper"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    display.to_csv(BOOTSTRAP_DISPLAY_FILE, index=False, encoding="utf-8-sig")
    print(display.to_string(index=False))
    print("\nGemini n-gram vs. Confidence, Recall@20% (unrounded):")
    print(
        bootstrap[
            bootstrap.model.eq("gemini")
            & bootstrap.comparison.eq("n-gram vs. Confidence")
            & bootstrap.metric.eq("RecallAt20")
        ].to_string(index=False)
    )
    print(f"\nSaved: {BOOTSTRAP_OUTPUT_FILE}")
    print(f"Saved: {BOOTSTRAP_DISPLAY_FILE}")


if __name__ == "__main__":
    main()
