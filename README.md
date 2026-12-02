# Korean Menu LLM Error-Risk Analysis

This repository contains the Python code for Korean menu-category classification experiments and downstream error-risk analyses. The initial commit was code-only; prompts, the locked demonstrations, and the gold-standard labels are now included under `docs/` and `data/`.

## Repository contents

```text
new_dataset_analysis/                   Data-cleaning code
new_exam/                              Sampling and annotation-preparation code
development_sampling_shot_experiments/ Development-set and demonstration-selection code
zero_shot_exam/                        Zero-shot evaluation and stability code
few_shot_exam/                         Five-shot evaluation and stability code
hypothesis_analysis/                   H1/H2 and error-risk analyses
```

The scripts retained from the earlier repository are included without changes to their experimental logic. Local absolute project paths in active experiment scripts were replaced with paths derived from each script's location so that the repository can be cloned elsewhere.

## Prompts, demonstrations, and gold labels

```text
docs/01_zero_shot_prompt.md     Exact Korean zero-shot prompt (system + user template)
docs/02_five_shot_prompt.md     Exact Korean five-shot prompt with the fully rendered 120-line demonstration block
docs/03_demonstrations.md       The 120 locked demonstrations: provenance, columns, order
docs/04_api_settings.md         Model identifiers, request parameters, structured-output schema, environment
docs/05_risk_scoring.md         Risk-score definitions and the script for each table
docs/06_reproduction.md         Data split (426 development / 4,574 evaluation) and reproduction procedure
docs/07_category_distribution.md  Category-level Gold/Development/Evaluation counts for the 24 categories
data/goldset_5000.csv           5,000-item gold-standard set (menu names and labels; store-level fields removed)
data/locked_5shot_demonstrations.xlsx  The 120 locked demonstrations (drop-in format for the evaluation scripts)
```

The raw crawled corpus is not redistributed; see `docs/06_reproduction.md` for
the release policy.

## Environment

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

API experiments read credentials from environment variables. Do not commit API keys.

```powershell
$env:OPENAI_API_KEY = "..."
$env:ANTHROPIC_API_KEY = "..."
$env:GEMINI_API_KEY = "..."
```

## Data and frozen-input policy

Data and historical outputs must be restored separately at the relative paths referenced by the scripts. In particular, the downstream risk analyses expect frozen inputs under directories such as:

```text
analysis_dataset/
new_exam/goldset_5000_split/Completed form/
development_sampling_shot_experiments/**/outputs/
zero_shot_exam/outputs/
few_shot_exam/outputs/
hypothesis_analysis/outputs/
hypothesis_analysis/prediction_analysis/outputs/
```

Generated `outputs/`, `audit_outputs/`, logs, local environments, and credentials are ignored by Git. Dataset files can be added later in a separate, deliberate commit; if a required frozen input belongs in an `outputs/` directory, review the ignore rule before adding it.

## Main experiment workflow

Run commands from the repository root.

### Sampling and development-set construction

```powershell
python .\new_exam\02_sample_by_industry_quarter.py
python .\new_exam\04_goldset_5000.py
python .\development_sampling_shot_experiments\final_fewshot_selection_5repeat_3fold\build_development_supplementation_sets.py
python .\development_sampling_shot_experiments\1-7_shot_exam\build_7shot_development_set.py
python .\development_sampling_shot_experiments\1-7_shot_exam\lock_final_5shot_demonstrations.py
```

### Main LLM evaluations

```powershell
python .\zero_shot_exam\run_gpt_zero_shot_main_evaluation_gpt.py
python .\zero_shot_exam\run_claude_zero_shot_main_evaluation_claude.py
python .\zero_shot_exam\run_gemini_zero_shot_main_evaluation_gemini.py

python .\few_shot_exam\run_gpt_few_shot_main_evaluation_gpt.py
python .\few_shot_exam\run_claude_few_shot_main_evaluation_claude.py
python .\few_shot_exam\run_gemini_few_shot_main_evaluation_gemini.py
```

These scripts make external API calls. The downstream analysis scripts below do not call LLM APIs.

### Table 6 and Table A2

```powershell
python .\hypothesis_analysis\prediction_analysis\fit_eir_riskmodel.py
python .\hypothesis_analysis\prediction_analysis\fit_rq3a_baselines.py
```

The baseline script uses the fixed folds in `eir_scores_oof_v1.csv`, character `char_wb` TF-IDF with n-grams `(2, 4)` and `min_df=2`, logistic regression with `C=1.0`, and seed-42 tie-breaking jitter. Its paired bootstrap uses 2,000 replicates and percentile confidence intervals.

### Table A3 sensitivity analysis

```powershell
python .\hypothesis_analysis\prediction_analysis\fit_rq3a_baselines.py --table-a3-only
```

This produces both Refit and Eval-only results for the five prespecified exclusion conditions and validates the expected sample sizes and train-validation separation.

### n-gram versus confidence and category risk

After the completed full-sample Table A3 OOF file has been restored or generated:

```powershell
python .\hypothesis_analysis\prediction_analysis\audit_reproduce_table_a3_bootstrap.py
```

This performs item-level and menu-name-cluster paired bootstrap comparisons for GPT, Claude, and Gemini using 2,000 replicates, seed 42, percentile intervals, and the same seed-42 jitter rule. It writes both unrounded and four-decimal CSV versions under `audit_outputs/`.

### Recall-at-budget figure

```powershell
python .\hypothesis_analysis\prediction_analysis\plot_recall_at_k.py
```

The plotting script uses the same ranking convention and writes generated files under `hypothesis_analysis/prediction_analysis/outputs/`.

## Reproducibility notes

- The configured model identifiers are `gpt-4.1-mini`, `claude-haiku-4-5`, and `gemini-3.5-flash-lite`.
- API scripts request `temperature=0`; provider-side enforcement cannot be inferred solely from the request code.
- Model responses, run logs, figures, and result tables are not included. The gold-standard labels and locked demonstrations are under `data/`; the exact prompts are under `docs/`.
- No project-wide software or data license has been declared yet.
