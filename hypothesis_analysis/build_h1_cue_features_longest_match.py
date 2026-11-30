from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = THIS_DIR / "outputs"
INPUT_MENU_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
OUTPUT_XLSX = OUTPUT_DIR / "h1_cue_features_longest_match_audit.xlsx"
DICTIONARY_FILE = THIS_DIR / "H1H2_측정사전.xlsx"

SAMPLE_ID_COL = "sample_row_id"
MENU_NAME_COL = "menu_name"
GOLD_LABEL_COL = "final_main_category"

SETMARK_PATTERNS = ["+", "/", "&", "세트", "set", "or", "반반", "모듬", "모둠", "콤보"]


@dataclass(frozen=True)
class CueEntry:
    """保存一个 H1 cue token 及其所属类别。"""

    token: str
    token_norm: str
    category: str
    token_len: int


def find_measurement_dictionary() -> Path:
    """找到固定的 H1/H2 测量词典文件。"""
    if DICTIONARY_FILE.exists():
        return DICTIONARY_FILE

    raise FileNotFoundError(f"H1/H2 measurement dictionary file was not found: {DICTIONARY_FILE}")


def normalize_text(value: Any) -> str:
    """把文本转为 NFC，并去掉首尾空白。"""
    if pd.isna(value):
        return ""
    return unicodedata.normalize("NFC", str(value)).strip()


def normalize_for_matching(value: Any) -> str:
    """生成 longest-match 用的规范化字符串：保留韩文/英文/数字/汉字，删除空白和符号。"""
    text = normalize_text(value).lower()
    text = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ一-龥]", "", text)
    return text


def detect_setmark(menu_name: str) -> tuple[int, list[str]]:
    """检测菜单名是否含有并列或组合标记，用于辅助判断 복합 구성。"""
    raw = normalize_text(menu_name)
    raw_lower = raw.lower()
    found: list[str] = []
    for pattern in SETMARK_PATTERNS:
        if pattern.lower() in raw_lower:
            found.append(pattern)
    return int(len(found) > 0), found


def read_h1_dictionary(file_path: Path) -> pd.DataFrame:
    """读取冻结的 H1 단서사전，并生成 matching 用的规范化 token。"""
    xl = pd.ExcelFile(file_path)
    sheet_name = "H1_단서사전" if "H1_단서사전" in xl.sheet_names else xl.sheet_names[1]
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    required = {"token", "category"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"H1 cue dictionary misses required columns: {sorted(missing)}")

    out = df.copy()
    out["token"] = out["token"].map(normalize_text)
    out["category"] = out["category"].map(normalize_text)
    out["token_norm"] = out["token"].map(normalize_for_matching)
    out = out[(out["token_norm"] != "") & (out["category"] != "")].copy()
    out["token_len"] = out["token_norm"].str.len()
    out = out.drop_duplicates(subset=["token_norm", "category"], keep="first")
    return out.sort_values(["token_len", "token_norm"], ascending=[False, True]).reset_index(drop=True)


def build_cue_index(dictionary: pd.DataFrame) -> dict[str, list[CueEntry]]:
    """按规范化 token 的首字符建立索引，减少 longest-match 扫描时的候选数量。"""
    index: dict[str, list[CueEntry]] = {}
    for row in dictionary.itertuples(index=False):
        entry = CueEntry(
            token=getattr(row, "token"),
            token_norm=getattr(row, "token_norm"),
            category=getattr(row, "category"),
            token_len=int(getattr(row, "token_len")),
        )
        index.setdefault(entry.token_norm[0], []).append(entry)

    for first_char in index:
        index[first_char].sort(key=lambda item: (-item.token_len, item.token_norm))
    return index


def longest_match_cues(menu_name: str, cue_index: dict[str, list[CueEntry]]) -> tuple[str, list[dict[str, Any]]]:
    """从左到右扫描菜单名；同一位置有多个 cue 时，只保留最长 cue。"""
    text = normalize_for_matching(menu_name)
    matches: list[dict[str, Any]] = []
    pos = 0

    while pos < len(text):
        candidates = cue_index.get(text[pos], [])
        selected: CueEntry | None = None

        for candidate in candidates:
            if text.startswith(candidate.token_norm, pos):
                selected = candidate
                break

        if selected is None:
            pos += 1
            continue

        start = pos
        end = pos + selected.token_len
        matches.append(
            {
                "token": selected.token,
                "token_norm": selected.token_norm,
                "category": selected.category,
                "start_norm": start,
                "end_norm": end,
            }
        )
        pos = end

    return text, matches


def classify_h1_level(cue_categories: list[str], setmark_yn: int) -> tuple[int, str]:
    """只根据 menu_name 中检测到的 cue 结构和 setmark 生成 H1 level。"""
    unique_categories = sorted(set(cue_categories))

    if not unique_categories:
        return 0, "cue_not_detected"

    if len(unique_categories) == 1:
        return 1, "single_category_cue"

    if setmark_yn == 1:
        return 3, "complex_composition"

    return 2, "multi_category_conflict"


def analyze_menu(row: pd.Series, cue_index: dict[str, list[CueEntry]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """为单条菜单生成 H1 longest-match cue 变量和 match 明细。"""
    sample_id = row["sample_id"]
    menu_name = normalize_text(row[MENU_NAME_COL])
    gold_label = normalize_text(row[GOLD_LABEL_COL])
    setmark_yn, setmark_tokens = detect_setmark(menu_name)
    normalized_menu, matches = longest_match_cues(menu_name, cue_index)

    cue_tokens = [item["token"] for item in matches]
    cue_categories = [item["category"] for item in matches]
    unique_categories = sorted(set(cue_categories))
    h1_level, h1_label = classify_h1_level(cue_categories, setmark_yn)

    feature_row = {
        "sample_id": sample_id,
        "menu_name": menu_name,
        "gold_label": gold_label,
        "normalized_menu": normalized_menu,
        "matched_cues": " | ".join(cue_tokens),
        "matched_cue_categories": " | ".join(cue_categories),
        "unique_cue_categories": " | ".join(unique_categories),
        "cue_count": len(cue_tokens),
        "cue_category_n": len(unique_categories),
        "setmark_yn": setmark_yn,
        "setmark_tokens": " | ".join(setmark_tokens),
        "h1_level": h1_level,
        "h1_label": h1_label,
        "h1a_no_cue_vs_match": "0_vs_1_target" if h1_level in {0, 1} else "outside_h1a",
        "cue_match_json": json.dumps(matches, ensure_ascii=False),
    }

    match_rows: list[dict[str, Any]] = []
    for order, item in enumerate(matches, start=1):
        match_rows.append(
            {
                "sample_id": sample_id,
                "menu_name": menu_name,
                "gold_label": gold_label,
                "match_order": order,
                "token": item["token"],
                "token_norm": item["token_norm"],
                "category": item["category"],
                "start_norm": item["start_norm"],
                "end_norm": item["end_norm"],
                "category_matches_gold": int(item["category"] == gold_label),
            }
        )

    return feature_row, match_rows


def read_menu_data(file_path: Path) -> pd.DataFrame:
    """读取 main evaluation 菜单数据，并整理 sample_id 和 gold label。"""
    if not file_path.exists():
        raise FileNotFoundError(f"Menu file not found: {file_path}")
    df = pd.read_excel(file_path)
    required = {SAMPLE_ID_COL, MENU_NAME_COL, GOLD_LABEL_COL}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Menu data misses required columns: {sorted(missing)}")

    out = df.copy()
    out["sample_id"] = out[SAMPLE_ID_COL]
    out[MENU_NAME_COL] = out[MENU_NAME_COL].map(normalize_text)
    out[GOLD_LABEL_COL] = out[GOLD_LABEL_COL].map(normalize_text)
    return out


def make_audit_summary(features: pd.DataFrame, dictionary: pd.DataFrame) -> pd.DataFrame:
    """汇总 H1 cue 变量生成结果，方便检查覆盖率和 level 分布。"""
    level_counts = features["h1_level"].value_counts().sort_index()
    rows: list[dict[str, Any]] = [
        {"metric": "menu_n", "value": int(len(features))},
        {"metric": "cue_dictionary_row_n", "value": int(len(dictionary))},
        {"metric": "cue_detected_menu_n", "value": int((features["cue_count"] > 0).sum())},
        {"metric": "cue_not_detected_menu_n", "value": int((features["cue_count"] == 0).sum())},
        {"metric": "setmark_menu_n", "value": int(features["setmark_yn"].sum())},
        {"metric": "multi_category_menu_n", "value": int((features["cue_category_n"] >= 2).sum())},
    ]
    for level, count in level_counts.items():
        rows.append({"metric": f"h1_level_{int(level)}_n", "value": int(count)})
        rows.append({"metric": f"h1_level_{int(level)}_rate", "value": float(count / len(features))})
    return pd.DataFrame(rows)


def make_sanity_check_samples(features: pd.DataFrame, sample_per_level: int = 10) -> pd.DataFrame:
    """从 level 1/2/3 各抽样若干条，便于人工快速检查规则是否合理。"""
    sample_frames: list[pd.DataFrame] = []
    check_cols = [
        "sample_id",
        "menu_name",
        "gold_label",
        "matched_cues",
        "matched_cue_categories",
        "unique_cue_categories",
        "cue_count",
        "cue_category_n",
        "setmark_yn",
        "setmark_tokens",
        "h1_level",
        "h1_label",
    ]

    for level in [1, 2, 3]:
        level_df = features[features["h1_level"] == level].copy()
        if level_df.empty:
            continue
        n = min(sample_per_level, len(level_df))
        sample_frames.append(level_df.sample(n=n, random_state=20261001)[check_cols])

    if not sample_frames:
        return pd.DataFrame(columns=check_cols)
    return pd.concat(sample_frames, ignore_index=True)


def main() -> None:
    """执行 H1 dictionary longest-match 变量生成，并保存审计结果。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dictionary_file = find_measurement_dictionary()
    dictionary = read_h1_dictionary(dictionary_file)
    cue_index = build_cue_index(dictionary)
    menu_df = read_menu_data(INPUT_MENU_FILE)

    feature_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    for _, row in menu_df.iterrows():
        feature_row, row_matches = analyze_menu(row, cue_index)
        feature_rows.append(feature_row)
        match_rows.extend(row_matches)

    features = pd.DataFrame(feature_rows)
    matches = pd.DataFrame(match_rows)

    context_cols = [col for col in ["sample_id", "industry_group", "quarter"] if col in menu_df.columns]
    if context_cols:
        context = menu_df[context_cols].drop_duplicates("sample_id")
        features = features.merge(context, on="sample_id", how="left")

    summary = make_audit_summary(features, dictionary)
    sanity_samples = make_sanity_check_samples(features)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        features.to_excel(writer, sheet_name="menu_h1_features", index=False)
        matches.to_excel(writer, sheet_name="cue_match_audit", index=False)
        summary.to_excel(writer, sheet_name="audit_summary", index=False)
        sanity_samples.to_excel(writer, sheet_name="sanity_check_samples", index=False)
        dictionary.to_excel(writer, sheet_name="cue_dictionary_used", index=False)

    print("H1 cue feature audit saved.")
    print(f"Dictionary file: {dictionary_file}")
    print(f"Excel output: {OUTPUT_XLSX}")
    print(summary.to_string(index=False))
    print("")
    print("Sanity check samples")
    print(sanity_samples.to_string(index=False))


if __name__ == "__main__":
    main()
