# ⑤ Risk-score generation and evaluation code

All scripts below are offline analyses of frozen evaluation outputs; none calls
an LLM API.

## Risk scores compared in the paper

| Score | Definition | Script |
|---|---|---|
| EIR (input-based) | Error-risk model over category-cue configuration and dictionary-unregistered-word features | `hypothesis_analysis/prediction_analysis/fit_eir_riskmodel.py` (features from `hypothesis_analysis/build_h1_cue_features_longest_match.py`, `build_h2_oov_features_kiwi.py`) |
| Character n-gram (input-based) | TF-IDF `char_wb`, n-gram range (2, 4), `min_df=2`; logistic regression `C=1.0`, `max_iter=2000`; 5-fold out-of-fold prediction | `hypothesis_analysis/prediction_analysis/fit_rq3a_baselines.py` |
| Confidence (output-based) | `1 - confidence`, where `confidence` is the model-reported field in the structured classification output | `fit_rq3a_baselines.py`, `hypothesis_analysis/evaluate_confidence_baseline.py` |
| Category risk (output-based) | Per-category error rate of the predicted label, estimated on development cross-validation 5-shot runs; unseen labels receive the overall development error rate | `fit_rq3a_baselines.py` |

## Shared evaluation conventions

- Fold assignments are fixed in the frozen OOF file (`eir_scores_oof_v1.csv`):
  5 folds, items sharing a `menu_group` (identical normalized menu name) never
  cross folds; seed 42.
- Metrics: AUROC, AUPRC, Recall@20% (review budget 20%), Lift@20% =
  Recall@20% / 0.20.
- Tie handling for ranking metrics: a fixed jitter `U(0, 1e-9)` drawn with
  `numpy.random.default_rng(42)` is added to scores before ranking.

## Tables

- Table 6 and Table A2: `fit_rq3a_baselines.py` (paired bootstrap: 2,000
  replicates, percentile 95% CIs, seed 42).
- Table A3 (n-gram exposure/duplication sensitivity):
  `fit_rq3a_baselines.py --table-a3-only`. Produces both variants for the five
  prespecified exclusion conditions: Eval-only (flagged items removed from
  evaluation only) and Refit (flagged items removed from training and
  evaluation, folds refit), with sample-size and train/validation-separation
  validation.
- n-gram vs. confidence and category risk (paired bootstrap, item-level and
  menu-group cluster resampling):
  `hypothesis_analysis/prediction_analysis/audit_reproduce_table_a3_bootstrap.py`.
- Recall-at-budget figure:
  `hypothesis_analysis/prediction_analysis/plot_recall_at_k.py`.

## Hypothesis tests (for completeness)

- H1 (category-cue configuration): `hypothesis_analysis/run_h1_logistic_hypothesis_test.py`
- H2 (dictionary-unregistered words): `hypothesis_analysis/run_h2_simple_logistic_hypothesis_test.py`
- H1/H2 joint and overlap analysis: `hypothesis_analysis/run_rq2_h1_h2_overlap_analysis.py`
