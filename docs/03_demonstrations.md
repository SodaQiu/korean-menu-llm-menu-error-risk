# ③ The 120 locked demonstrations: list and order

## Files

- `data/locked_5shot_demonstrations.csv` (reference copy)
- `data/locked_5shot_demonstrations.xlsx` (sheet `locked_5shot_demos`; the
  format expected by the evaluation scripts)

## Contents

120 rows: exactly 5 demonstrations for each of the 24 official categories.
Columns:

| Column | Meaning |
|---|---|
| `category` | Official category the demonstration belongs to (equals `gold_label`) |
| `demo_rank` | Rank 1 to 5 within the category; together with `category` it fixes the presentation order |
| `sample_row_id` | Identifier of the source development item |
| `menu_name` | Menu name shown in the prompt |
| `gold_label` | Gold category label shown in the prompt |
| `demo_random_seed` | Random seed used for selection (42) |
| `source_pool` | Development pool the demonstration was drawn from |

The prompt uses only `menu_name` and `gold_label`; the other columns document
provenance and ordering. The platform-sourced free-text description column of
the internal file is not included in this release because it is not used in any
prompt and consists of store-authored marketing text.

## Selection and locking

Demonstrations were selected from the development pool with random seed 42 and
locked on 2026-09-14 by
`development_sampling_shot_experiments/1-7_shot_exam/lock_final_5shot_demonstrations.py`.
They do not overlap with the 4,574 main evaluation items; the few-shot
evaluation scripts re-verify this at run time
(`read_locked_demonstrations` in `few_shot_exam/run_*_few_shot_main_evaluation_*.py`),
together with the 24 x 5 coverage and the category/gold_label consistency.

## Order used in the prompt

Rows sorted by `(category, demo_rank)` with a stable sort; each row rendered as
`- {menu_name} -> {gold_label}`. The fully rendered 120-line block is given in
`docs/02_five_shot_prompt.md`.

## Using the file with the evaluation scripts

The few-shot scripts read the file from the path constant `DEMO_FILE`
(`development_sampling_shot_experiments/1-7_shot_exam/outputs/final_main_evaluation_demo_lock/locked_5shot_demonstrations.xlsx`).
To run them with this release, copy `data/locked_5shot_demonstrations.xlsx` to
that path (or adjust `DEMO_FILE`).
