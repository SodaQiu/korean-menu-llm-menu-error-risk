"""Regenerate and verify the duplicate-exposure flag file.

The sensitivity analyses (Appendix Tables A1 and A3) exclude evaluation
items flagged in ``중복노출플래그_통합_sample_ids.csv``. The three flags are:

- ``pilot_405``   : items exposed during early tool development (historical
                    record; cannot be regenerated from the released data and
                    is carried over verbatim from the frozen flag file).
- ``dev_dup_163`` : evaluation items whose *duplicate-normalized* menu name
                    also occurs in the 426-item development set.
- ``fewshot_dup_43``: evaluation items whose duplicate-normalized menu name
                    also occurs among the 120 locked few-shot demonstrations.

Duplicate normalization (used ONLY for these flags; it is intentionally
looser than ``normalize_menu_group`` in ``fit_eir_riskmodel.py``, which is
the grouping key for cross-fitting and group-based resampling and removes
whitespace only):

    1. Unicode NFKC normalization, lowercase.
    2. Repeatedly remove parenthesized segments whose content contains no
       further parentheses or square brackets, until no such segment
       remains (nested parentheses are peeled from the inside out).
    3. Remove square-bracketed segments ``[...]`` in a single pass.
    4. Remove every remaining character except Korean syllables, Latin
       letters, and digits (this drops symbols and whitespace).

Keys that come out empty (the name consisted entirely of bracketed or
parenthesized decorations) still participate in matching: the development
set contains one such all-decoration name, so all-decoration evaluation
items are flagged as development-name duplicates (19 of the 163 cases).

Under this rule the released ``data/goldset_5000.csv`` and
``data/locked_5shot_demonstrations.csv`` reproduce the flag file exactly:
163 development-name duplicates and 43 demonstration-name duplicates
(sample-ID level match). Because the 120 demonstrations are drawn from
the development set, the 43 are a subset of the 163. The union of the
three flags covers 559 items; the subsets overlap, so the counts do not
sum.

Usage:
    python make_duplicate_exposure_flags.py           # verify shipped file
    python make_duplicate_exposure_flags.py --write   # rewrite dev/fewshot
                                                      # flags from data
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parents[1]
GOLDSET = PROJECT_DIR / "data" / "goldset_5000.csv"
DEMOS = PROJECT_DIR / "data" / "locked_5shot_demonstrations.csv"
FLAGS = HERE / "중복노출플래그_통합_sample_ids.csv"


def duplicate_norm(value: str) -> str:
    """Duplicate-flag normalization (see module docstring)."""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\([^()\[\]]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    return re.sub(r"[^가-힣a-z0-9]", "", text)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite dev_dup_163/fewshot_dup_43 columns from released data "
        "(pilot_405 rows are preserved from the existing flag file)",
    )
    args = parser.parse_args()

    gold = read_rows(GOLDSET)
    demos = read_rows(DEMOS)
    evaluation = [r for r in gold if r["split_final"] == "evaluation"]
    development = [r for r in gold if r["split_final"] == "development"]

    dev_keys = {duplicate_norm(r["menu_name"]) for r in development}
    demo_keys = {duplicate_norm(r["menu_name"]) for r in demos}

    dev_dup = {
        r["sample_row_id"]
        for r in evaluation
        if duplicate_norm(r["menu_name"]) in dev_keys
    }
    fewshot_dup = {
        r["sample_row_id"]
        for r in evaluation
        if duplicate_norm(r["menu_name"]) in demo_keys
    }
    print(f"recomputed: dev_dup={len(dev_dup)} fewshot_dup={len(fewshot_dup)}")

    flags = read_rows(FLAGS)
    pilot = {f["sample_id"] for f in flags if f["pilot_405"] == "1"}
    shipped_dev = {f["sample_id"] for f in flags if f["dev_dup_163"] == "1"}
    shipped_fs = {f["sample_id"] for f in flags if f["fewshot_dup_43"] == "1"}
    print(
        f"shipped:    pilot={len(pilot)} dev_dup={len(shipped_dev)} "
        f"fewshot_dup={len(shipped_fs)} union_rows={len(flags)}"
    )

    ok = dev_dup == shipped_dev and fewshot_dup == shipped_fs
    if ok:
        print("verification OK: recomputed flags match the shipped file "
              "at the sample-ID level.")
    else:
        print(
            "MISMATCH: dev +{}/-{} fewshot +{}/-{}".format(
                len(dev_dup - shipped_dev),
                len(shipped_dev - dev_dup),
                len(fewshot_dup - shipped_fs),
                len(shipped_fs - fewshot_dup),
            ),
            file=sys.stderr,
        )

    if args.write:
        name_by_id = {r["sample_row_id"]: r["menu_name"] for r in gold}
        union = sorted(pilot | dev_dup | fewshot_dup, key=int)
        with FLAGS.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["sample_id", "menu_name", "pilot_405", "dev_dup_163", "fewshot_dup_43"]
            )
            for sid in union:
                writer.writerow(
                    [
                        sid,
                        name_by_id.get(sid, ""),
                        int(sid in pilot),
                        int(sid in dev_dup),
                        int(sid in fewshot_dup),
                    ]
                )
        print(f"wrote {FLAGS.name} with {len(union)} rows")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
