# ④ Model API settings and execution environment

## Models and request parameters

| | GPT | Claude | Gemini |
|---|---|---|---|
| Model identifier | `gpt-4.1-mini` | `claude-haiku-4-5` | `gemini-3.5-flash-lite` |
| Temperature (requested) | 0.0 | 0.0 | 0.0 |
| Max output tokens | API default | 120 | API default |
| Structured output | Forced function call `classify_menu` | Forced tool call `classify_menu` | Forced tool call `classify_menu` |
| Script (zero-shot) | `zero_shot_exam/run_gpt_zero_shot_main_evaluation_gpt.py` | `zero_shot_exam/run_claude_zero_shot_main_evaluation_claude.py` | `zero_shot_exam/run_gemini_zero_shot_main_evaluation_gemini.py` |
| Script (five-shot) | `few_shot_exam/run_gpt_few_shot_main_evaluation_gpt.py` | `few_shot_exam/run_claude_few_shot_main_evaluation_claude.py` | `few_shot_exam/run_gemini_few_shot_main_evaluation_gemini.py` |

Notes:

- `temperature=0` is what the request code asks for; provider-side enforcement
  cannot be inferred solely from the request code.
- The `classify_menu` tool schema restricts `main_category` to the 24 official
  category labels (enum) and requires `confidence` as a number in [0, 1]. The
  exact schema is defined in each script
  (`structured_output_parameters` / `make_*_classification_tool`).
- The `confidence` value analyzed in the paper is the field returned in the
  same structured tool output as the classification itself; no separate
  confidence-elicitation call is made.
- The few-shot scripts import the corresponding zero-shot module and reuse its
  prompt, schema, and client code, overriding only the demonstration block and
  run configuration.

## Execution environment

- Python 3.10 or later; dependencies in `requirements.txt` (anthropic,
  google-genai, kiwipiepy, matplotlib, numpy, openai, openpyxl, pandas,
  scikit-learn, statsmodels).
- API credentials are read from environment variables (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). No key is stored in the repository.
- Each evaluation script writes a `config` sheet in its results workbook
  recording the parameters actually used for that run.
