# ⑥ Data split and reproduction procedure

## Gold-standard set and split

`data/goldset_5000.csv` releases the 5,000-item gold-standard set (version v1,
2026-09-06) with the following columns:

| Column | Meaning |
|---|---|
| `sample_row_id` | Item identifier (stable across all analysis files) |
| `menu_name` | Menu name (the only model input) |
| `split_initial` | Initial split: `development_300` / `main_eval_4700` |
| `split_final` | Final split used in the paper: `development` (426) / `evaluation` (4,574) |
| `gold_main_category_orig` | Label before adjudication |
| `gold_main_category_final` | Final gold label (after adjudication of the 332 double-annotated disagreements) |
| `adjudicated_yn` | Whether the item went through adjudication |
| `label_changed_yn` | Whether adjudication changed the label |

The final split is the initial split plus a one-time move of 126 items from the
evaluation pool into the development pool (random seed 42; the moved items were
permanently excluded from evaluation so that all three models share the same
4,574-item evaluation set). `split_final` already reflects this move.

Within the 426-item development set, every one of the 24 categories has at
least 12 items.

## Exposure and duplication flags

Three prespecified flag sets over the 4,574 evaluation items are used in the
sensitivity analyses (Table A1, Table A3): pilot-exposed items (n = 405),
development-name duplicates (n = 163), few-shot-demonstration-name duplicates
(n = 43); union n = 559. Evaluation subsets: 4,574 / 4,169 / 4,411 / 4,531 /
4,015.

## Reproduction order

1. **Classification runs (external API calls).** Zero-shot and five-shot main
   evaluations per model (`zero_shot_exam/`, `few_shot_exam/`; settings in
   `docs/04_api_settings.md`, prompts in `docs/01`/`02`). The five-shot runs
   require `data/locked_5shot_demonstrations.xlsx` at the path described in
   `docs/03_demonstrations.md`. Note that LLM APIs do not guarantee bitwise
   reproducibility; the frozen outputs used in the paper are the reference.
2. **Feature construction.** H1 cue features and H2 dictionary features from
   menu names (`hypothesis_analysis/build_*.py`).
3. **Hypothesis tests and risk-score analyses.** Scripts and conventions in
   `docs/05_risk_scoring.md`; these are deterministic given the frozen inputs
   (fixed folds, fixed seeds).

## What is released and what is not

- Released: the 5,000-item gold-standard set (menu names and labels), the 120
  locked demonstrations, the complete Korean prompts, and all experiment and
  analysis code.
- Not released: the raw crawled corpus (~3.8 million menu records) from which
  the gold set was sampled. Redistribution of platform-collected data is not
  clearly permitted by the platform's terms, the platform holds
  database-producer rights over the collection, and the records carry
  store-level business information. For the same reason, store-level fields
  (store name, store identifier, price, collection date) are not included in
  the released gold set. The gold labels themselves were produced by the
  authors and are released with the menu names, which are publicly displayed
  menu information.
- Frozen model outputs (per-item predictions, OOF score files) are not part of
  this commit; they may be added separately by the maintainers.
