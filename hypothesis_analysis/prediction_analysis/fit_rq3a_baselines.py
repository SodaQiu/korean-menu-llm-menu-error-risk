"""RQ3a risk baselines and the Table A3 character n-gram sensitivity analysis."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parents[2]
PRED_DIR = PROJECT_DIR / "few_shot_exam" / "outputs"
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
SCORES_FILE = OUT / "eir_scores_oof_v1.csv"
FLAGS_FILE = HERE / "중복노출플래그_통합_sample_ids.csv"
SEED = 42
K = 5
BUDGET = 0.20
BOOTSTRAP_REPS = 2000
MODELS = ("gpt", "claude", "gemini")
FLAG_COLUMNS = ("pilot_405", "dev_dup_163", "fewshot_dup_43")
EXPECTED_SUBSET_N = {
    "Full sample": 4574,
    "Excluding pilot-exposed cases": 4169,
    "Excluding development-name duplicates": 4411,
    "Excluding few-shot-name duplicates": 4531,
    "Excluding all flagged cases": 4015,
}
TABLE_A3_METRICS = ("AUROC", "AUPRC", "Recall@20%", "Lift@20%")

DEV_DIR = PROJECT_DIR / "development_sampling_shot_experiments" / "final_fewshot_selection_5repeat_3fold"
DEVFILES = {
    "gpt": DEV_DIR / ("outputs" if (DEV_DIR / "outputs" / "development_fewshot_selection_results.xlsx").exists() else "previous versions") / "development_fewshot_selection_results.xlsx",
    "claude": DEV_DIR / ("outputs" if (DEV_DIR / "outputs" / "development_fewshot_selection_results_claude.xlsx").exists() else "previous versions") / "development_fewshot_selection_results_claude.xlsx",
    "gemini": PROJECT_DIR / "development_sampling_shot_experiments" / "1-7_shot_exam" / "outputs" / "gemini_7shot_sensitivity" / "gemini_7shot_sensitivity_results.xlsx",
}


def ranking_metric_values(y, score):
    """Calculate metrics using the fixed seed-42 tie-breaking jitter."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score):
        raise ValueError("Labels and scores must be one-dimensional and equally sized.")
    if len(y) == 0 or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be a non-empty binary vector.")
    if not np.isfinite(score).all():
        raise ValueError("Risk scores contain missing or non-finite values.")
    n = len(y)
    n_positive = int(y.sum())
    if n_positive == 0 or n_positive == n:
        raise ValueError("Both error and non-error observations are required.")
    brier = np.mean((y - score) ** 2)
    jitter = np.random.default_rng(SEED).uniform(0, 1e-9, n)
    ranked_score = score + jitter
    order = np.argsort(-ranked_score)
    ranked_y = y[order]
    review_n = int(round(n * BUDGET))
    auroc = roc_auc_score(y, ranked_score)
    auprc = average_precision_score(y, ranked_score)
    recall = ranked_y[:review_n].sum() / n_positive
    return {
        "N": n,
        "Errors": n_positive,
        "Review N": review_n,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Recall@20%": recall,
        "Lift@20%": recall / BUDGET,
        "Brier": brier,
    }


def metrics(y, score, tag):
    """Return the original rounded Table 6 representation."""
    values = ranking_metric_values(y, score)
    return {
        "signal": tag,
        "n": values["N"],
        "AUROC": round(values["AUROC"], 3),
        "AUPRC": round(values["AUPRC"], 3),
        "RecallAt20": round(values["Recall@20%"], 3),
        "LiftAt20": round(values["Lift@20%"], 2),
        "Brier": round(values["Brier"], 4),
    }


def paired_bootstrap_ci(y, score_a, score_b):
    def values(labels, scores):
        jitter = np.random.default_rng(SEED).uniform(0, 1e-9, len(scores))
        ranked_scores = scores + jitter
        review_n = int(round(len(labels) * BUDGET))
        order = np.argsort(-ranked_scores)
        return np.array([
            roc_auc_score(labels, ranked_scores),
            average_precision_score(labels, ranked_scores),
            labels[order[:review_n]].sum() / labels.sum(),
        ])

    y = np.asarray(y, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    point = values(y, score_a) - values(y, score_b)
    rng = np.random.default_rng(SEED)
    differences = np.empty((BOOTSTRAP_REPS, 3))
    for i in range(BOOTSTRAP_REPS):
        index = rng.integers(0, len(y), len(y))
        differences[i] = values(y[index], score_a[index]) - values(y[index], score_b[index])
    lower, upper = np.percentile(differences, [2.5, 97.5], axis=0)
    return point, lower, upper


def validate_ngram_source(scores):
    required = {"sample_id", "menu_name", "menu_group", "fold", "error_yn", "model"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"Missing n-gram input columns: {sorted(missing)}")
    if scores[list(required)].isna().any().any():
        raise ValueError("Required n-gram fields contain missing values.")
    if set(scores.model.unique()) != set(MODELS):
        raise ValueError("The score file does not contain the three expected models.")
    if scores.duplicated(["model", "sample_id"]).any():
        raise ValueError("Each model/sample_id pair must be unique.")
    if set(scores.fold.astype(int).unique()) != set(range(K)):
        raise ValueError("Fold values must be the original integers 0 through 4.")
    if scores.groupby("menu_group").fold.nunique().gt(1).any():
        raise ValueError("A menu-name group crosses folds, creating leakage risk.")
    reference = None
    for model in MODELS:
        rows = scores.loc[scores.model.eq(model)].sort_values("sample_id")
        sample_folds = tuple(zip(rows.sample_id, rows.fold.astype(int)))
        if reference is None:
            reference = sample_folds
        elif sample_folds != reference:
            raise ValueError("Models do not share identical sample IDs and folds.")


def validate_flags(flags):
    required = {"sample_id", *FLAG_COLUMNS}
    missing = required.difference(flags.columns)
    if missing:
        raise ValueError(f"Missing flag columns: {sorted(missing)}")
    if flags.sample_id.isna().any() or flags.sample_id.duplicated().any():
        raise ValueError("Flag sample IDs must be complete and unique.")
    expected = {"pilot_405": 405, "dev_dup_163": 163, "fewshot_dup_43": 43}
    for column, expected_count in expected.items():
        values = pd.to_numeric(flags[column], errors="coerce")
        if values.isna().any() or not set(values.unique()).issubset({0, 1}):
            raise ValueError(f"{column} must contain only 0 and 1.")
        if int(values.sum()) != expected_count:
            raise ValueError(f"{column} contains {int(values.sum())} flags; expected {expected_count}.")
    if not flags.loc[flags.fewshot_dup_43.eq(1), "dev_dup_163"].eq(1).all():
        raise ValueError("Few-shot duplicates must be a subset of development duplicates.")
    if int(flags[list(FLAG_COLUMNS)].max(axis=1).sum()) != 559:
        raise ValueError("The union of the three flag columns must contain 559 samples.")


def fit_ngram_oof(data, condition, model):
    """Fit fold-specific TF-IDF/LR models and audit train-validation leakage."""
    data = data.reset_index(drop=True)
    text = data.menu_name.astype(str).to_numpy()
    y = data.error_yn.astype(int).to_numpy()
    folds = data.fold.astype(int).to_numpy()
    oof = np.full(len(data), np.nan)
    audit_rows = []
    for fold in range(K):
        train = folds != fold
        test = folds == fold
        sample_overlap = len(set(data.loc[train, "sample_id"]) & set(data.loc[test, "sample_id"]))
        group_overlap = len(set(data.loc[train, "menu_group"]) & set(data.loc[test, "menu_group"]))
        if sample_overlap or group_overlap:
            raise ValueError(
                f"Leakage detected for {model}, {condition}, fold {fold}: "
                f"sample overlap={sample_overlap}, menu-group overlap={group_overlap}."
            )
        if not train.any() or not test.any():
            raise ValueError(f"Empty train or validation split in fold {fold}.")
        if len(np.unique(y[train])) != 2:
            raise ValueError(f"Training fold {fold} does not contain both outcome classes.")
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
        x_train = vectorizer.fit_transform(text[train])
        x_test = vectorizer.transform(text[test])
        classifier = LogisticRegression(max_iter=2000, C=1.0).fit(x_train, y[train])
        oof[test] = classifier.predict_proba(x_test)[:, 1]
        audit_rows.append({
            "Model": model.upper(),
            "Condition": condition,
            "Fold": fold,
            "Train N": int(train.sum()),
            "Validation N": int(test.sum()),
            "Train-validation sample overlap": sample_overlap,
            "Train-validation menu-group overlap": group_overlap,
            "Vocabulary size": len(vectorizer.vocabulary_),
        })
    if np.isnan(oof).any():
        raise ValueError(f"Incomplete OOF predictions for {model}, {condition}.")
    return oof, audit_rows


def run_table6(scores):
    """Run the original Table 6 analysis and preserve its historical filenames."""
    rows, ci_rows = [], []
    for model in MODELS:
        data = scores[scores.model.eq(model)].reset_index(drop=True)
        y = data.error_yn.to_numpy()
        rows.append(metrics(y, data.eir.to_numpy(), f"{model}:EIR"))
        oof, _ = fit_ngram_oof(data, "Full sample", model)
        rows.append(metrics(y, oof, f"{model}:Character n-gram"))
        point, lower, upper = paired_bootstrap_ci(y, oof, data.eir.to_numpy())
        for metric_name, estimate, ci_lower, ci_upper in zip(
            ["AUROC", "AUPRC", "Recall@20%"], point, lower, upper
        ):
            ci_rows.append({
                "Model": model.upper(),
                "Comparison": "Character n-gram - EIR",
                "Metric": metric_name,
                "Difference": estimate,
                "95% CI lower": ci_lower,
                "95% CI upper": ci_upper,
                "Bootstrap replicates": BOOTSTRAP_REPS,
            })
        dev = pd.read_excel(DEVFILES[model], sheet_name="predictions")
        dev5 = dev[dev.shot.eq(5)]
        category_error = 1 - dev5.groupby("predicted_label").correct.mean()
        overall_error = 1 - dev5.correct.mean()
        predictions = pd.read_excel(
            PRED_DIR / f"{model}_few_shot_main_evaluation_results.xlsx",
            sheet_name="predictions",
        )[["sample_id", "predicted_label", "confidence", "confidence_valid"]]
        merged = data.merge(predictions, on="sample_id", how="left", validate="one_to_one", indicator="_pred_merge")
        if not merged._pred_merge.eq("both").all() or merged.predicted_label.isna().any():
            raise ValueError(f"Missing predicted labels for {model}")
        merged = merged.drop(columns="_pred_merge")
        category_risk = merged.predicted_label.map(category_error).fillna(overall_error)
        rows.append(metrics(y, category_risk.to_numpy(), f"{model}:Category risk"))
        merged["confidence"] = pd.to_numeric(merged.confidence, errors="coerce")
        if not merged.confidence_valid.eq(1).all() or not merged.confidence.between(0, 1).all():
            raise ValueError(f"Invalid confidence values for {model}")
        rows.append(metrics(y, 1 - merged.confidence.to_numpy(), f"{model}:Self-reported confidence"))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "rq3a_baseline_metrics.csv", index=False, encoding="utf-8-sig")
    table6 = result.assign(
        Model=result.signal.str.split(":").str[0].str.upper(),
        **{"Risk method": result.signal.str.split(":", n=1).str[1]},
    ).rename(columns={"RecallAt20": "Recall@20%", "LiftAt20": "Lift@20%"})
    table6[["Model", "Risk method", "AUROC", "AUPRC", "Recall@20%", "Lift@20%"]].to_excel(
        OUT / "table6_error_risk_performance.xlsx", index=False
    )
    pd.DataFrame(ci_rows).to_excel(OUT / "table6_paired_bootstrap_ci.xlsx", index=False)
    print(result.to_string(index=False))


def run_table_a3(scores):
    """Run five-condition Refit and Eval-only n-gram sensitivity analyses."""
    flags = pd.read_csv(FLAGS_FILE, encoding="utf-8-sig")
    validate_flags(flags)
    unknown_ids = set(flags.sample_id).difference(scores.sample_id)
    if unknown_ids:
        raise ValueError(f"Flag file contains {len(unknown_ids)} unknown sample IDs.")
    flags = flags.copy()
    flags["all_flagged"] = flags[list(FLAG_COLUMNS)].max(axis=1)
    data = scores.merge(
        flags[["sample_id", *FLAG_COLUMNS, "all_flagged"]],
        on="sample_id", how="left", validate="many_to_one",
    )
    data[[*FLAG_COLUMNS, "all_flagged"]] = data[[*FLAG_COLUMNS, "all_flagged"]].fillna(0).astype(int)
    subset_flags = {
        "Full sample": None,
        "Excluding pilot-exposed cases": "pilot_405",
        "Excluding development-name duplicates": "dev_dup_163",
        "Excluding few-shot-name duplicates": "fewshot_dup_43",
        "Excluding all flagged cases": "all_flagged",
    }
    result_rows, prediction_rows, validation_rows = [], [], []
    for model in MODELS:
        full = data[data.model.eq(model)].copy().reset_index(drop=True)
        full_oof, full_audit = fit_ngram_oof(full, "Full sample", model)
        full["full_oof"] = full_oof
        for condition, flag_column in subset_flags.items():
            sample = full.copy() if flag_column is None else full.loc[full[flag_column].eq(0)].copy().reset_index(drop=True)
            expected_n = EXPECTED_SUBSET_N[condition]
            if len(sample) != expected_n:
                raise ValueError(f"{model}, {condition}: observed N={len(sample)}, expected {expected_n}.")
            if sample.sample_id.duplicated().any():
                raise ValueError(f"Duplicate sample IDs in {model}, {condition}.")

            eval_score = sample.full_oof.to_numpy()
            result_rows.append({
                "Model": model.upper(), "Method": "Eval-only", "Condition": condition,
                **ranking_metric_values(sample.error_yn, eval_score),
            })
            prediction_rows.append(
                sample[["sample_id", "menu_name", "menu_group", "fold", "error_yn"]]
                .assign(Model=model.upper(), Method="Eval-only", Condition=condition, ngram_oof=eval_score)
            )
            validation_rows.append(_validation_summary(model, "Eval-only", condition, sample, expected_n, full_audit, "Full sample fold-specific models"))

            if condition == "Full sample":
                refit_score, refit_audit = eval_score.copy(), full_audit
            else:
                refit_score, refit_audit = fit_ngram_oof(sample, condition, model)
            result_rows.append({
                "Model": model.upper(), "Method": "Refit", "Condition": condition,
                **ranking_metric_values(sample.error_yn, refit_score),
            })
            prediction_rows.append(
                sample[["sample_id", "menu_name", "menu_group", "fold", "error_yn"]]
                .assign(Model=model.upper(), Method="Refit", Condition=condition, ngram_oof=refit_score)
            )
            validation_rows.append(_validation_summary(model, "Refit", condition, sample, expected_n, refit_audit, "Subset-specific fold refit"))

    result = pd.DataFrame(result_rows)
    for metric_name in TABLE_A3_METRICS:
        result[f"Delta {metric_name} vs Full"] = np.nan
        for (model, method), group in result.groupby(["Model", "Method"], sort=False):
            full_value = group.loc[group.Condition.eq("Full sample"), metric_name]
            if len(full_value) != 1:
                raise ValueError(f"Missing unique Full sample row for {model}, {method}.")
            result.loc[group.index, f"Delta {metric_name} vs Full"] = group[metric_name] - full_value.iloc[0]
    result["Model"] = pd.Categorical(result.Model, [m.upper() for m in MODELS], ordered=True)
    result["Method"] = pd.Categorical(result.Method, ["Refit", "Eval-only"], ordered=True)
    result["Condition"] = pd.Categorical(result.Condition, list(EXPECTED_SUBSET_N), ordered=True)
    result = result.sort_values(["Model", "Method", "Condition"]).reset_index(drop=True)

    summary_file = OUT / "tableA3_ngram_sensitivity_refit_eval_only.csv"
    prediction_file = OUT / "tableA3_ngram_sensitivity_oof.csv"
    validation_file = OUT / "tableA3_ngram_sensitivity_validation.csv"
    result.to_csv(summary_file, index=False, encoding="utf-8-sig")
    pd.concat(prediction_rows, ignore_index=True).to_csv(prediction_file, index=False, encoding="utf-8-sig")
    pd.DataFrame(validation_rows).to_csv(validation_file, index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
    print(f"\nSaved Table A3 summary: {summary_file}")
    print(f"Saved Table A3 OOF predictions: {prediction_file}")
    print(f"Saved Table A3 validation audit: {validation_file}")


def _validation_summary(model, method, condition, sample, expected_n, audit_rows, source):
    return {
        "Model": model.upper(),
        "Method": method,
        "Condition": condition,
        "Observed N": len(sample),
        "Expected N": expected_n,
        "N verified": len(sample) == expected_n,
        "OOF source": source,
        "Train-validation sample overlap max": max(row["Train-validation sample overlap"] for row in audit_rows),
        "Train-validation menu-group overlap max": max(row["Train-validation menu-group overlap"] for row in audit_rows),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--table-a3-only", action="store_true",
        help="Run only Table A3 and preserve the existing Table 6 output files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scores = pd.read_csv(SCORES_FILE, encoding="utf-8-sig")
    validate_ngram_source(scores)
    if args.table_a3_only:
        run_table_a3(scores)
    else:
        run_table6(scores)


if __name__ == "__main__":
    main()
