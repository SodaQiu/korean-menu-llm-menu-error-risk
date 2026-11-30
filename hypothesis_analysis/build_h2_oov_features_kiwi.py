from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from kiwipiepy import Kiwi


PROJECT_DIR = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
INPUT_MENU_FILE = (
    PROJECT_DIR
    / "development_sampling_shot_experiments"
    / "1-7_shot_exam"
    / "outputs"
    / "final_main_analysis_set_7shot_sensitivity.xlsx"
)
DICTIONARY_FILE = THIS_DIR / "H1H2_측정사전.xlsx"
OUTPUT_DIR = THIS_DIR / "outputs"
OUTPUT_XLSX = OUTPUT_DIR / "h2_oov_features_kiwi_audit.xlsx"

SAMPLE_ID_COL = "sample_row_id"
MENU_NAME_COL = "menu_name"

# H2에서 실제 어휘 의미를 가진 토큰으로 볼 POS만 보수적으로 유지한다.
# H2 分析只保留较可能具有实际词汇意义的 Kiwi 词性，避免把助词、词尾、数字、单位等算进“有效词”。
# NNG=普通名词, NNP=专有名词, SL=外语/拉丁字母词, SH=汉字词, XR=词根。
KEEP_POS = {"NNG", "NNP", "SL", "SH", "XR"}

# 숫자, 수사, 의존명사/단위, 조사, 어미, 접사, 부호류 등은 H2 유효어휘에서 제외한다.
# 以下词性不作为 H2 的有效内容词：数字/数量词、单位/依存名词、冠形词、副词、感叹词、符号等。
# 前缀排除：J*=助词, E*=语尾, X*=接辞, V*=谓词。它们不符合“菜单名中的有效内容词”定义。
EXCLUDED_POS_PREFIXES = ("J", "E", "X", "V")
EXCLUDED_POS = {
    "SN",  # 숫자 / 数字
    "NR",  # 수사 / 数词
    "NNB",  # 의존명사·단위성 명사 / 依存名词、单位类名词
    "MM",  # 관형사 / 冠形词
    "MAG",  # 일반 부사 / 一般副词
    "MAJ",  # 접속 부사 / 连接副词
    "IC",  # 감탄사 / 感叹词
    "SF",  # 마침표·물음표·느낌표 / 句末标点
    "SP",  # 쉼표·가운뎃점 등 / 逗号、中点等
    "SS",  # 따옴표·괄호 등 / 引号、括号等
    "SSO",  # 여는 괄호류 / 左括号类
    "SSC",  # 닫는 괄호류 / 右括号类
    "SE",  # 줄임표 / 省略号
    "SO",  # 붙임표 등 기타 기호 / 连字符等符号
    "SW",  # 기타 외국어/특수 기호 / 其他特殊符号
}

# 메뉴 규격·가격·수량 단위는 미등재어 여부와 직접 관련이 약하므로 제외한다.
# 菜单规格、价格、数量单位不作为 H2 的有效内容词。
UNIT_TOKENS = {
    "g",
    "kg",
    "mg",
    "ml",
    "l",
    "cc",
    "그램",
    "킬로",
    "키로",
    "미리",
    "리터",
    "원",
    "개",
    "개입",
    "봉",
    "팩",
    "병",
    "캔",
    "잔",
    "장",
    "줄",
    "알",
    "마리",
    "조각",
    "인",
    "인분",
    "분",
    "호",
    "p",
    "pc",
    "pcs",
}

# 세트/신제품/영문 접속 표지는 메뉴 구조 표지에 가까워 H2 OOV 토큰에서 제외한다.
# set/new/or/and 更像菜单标记或连接词，不作为未登记内容词。
NON_CONTENT_MARKER_TOKENS = {"set", "new", "or", "and", "세트"}

# 크기 표기 단독 token은 메뉴 어휘라기보다 규격 표시이므로 H2 유효어휘에서 제외한다.
# 单独出现的 소/중/대/특/반 更像大小或规格标记，不作为 H2 的有效内容词。
SIZE_MARKER_TOKENS = {"소", "중", "대", "특", "반"}

# 숫자, 가격, 규격, 단일 영문자, 순수 기호를 제외하기 위한 보조 정규식이다.
# 以下正则用于排除纯数字、价格/规格、单个英文字母、纯标点符号。
PRICE_OR_QUANTITY_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:원|g|kg|mg|ml|l|cc|개|개입|인분|인|마리|팩|봉|병|캔|잔|조각|호|p|pc|pcs)?$")
PURE_NUMBER_RE = re.compile(r"^\d+(?:[.,]\d+)?$")
SPEC_WITH_UNIT_RE = re.compile(r"^(?=.*\d)(?=.*(?:원|g|kg|mg|ml|l|cc)).+$")
PURE_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
SINGLE_LATIN_LETTER_RE = re.compile(r"^[a-z]$")


@dataclass(frozen=True)
class DictionaryEntry:
    """H2 lookup table에서 정규화 token별 최종 판정을 담는 작은 자료구조다.

    中文：保存每个规范化 token 在 H2 词典中的最终状态，以及原始词典记录，方便审计。
    """

    status: str
    raw_tokens: tuple[str, ...]
    decisions: tuple[str, ...]
    registered_flags: tuple[str, ...]


def normalize_token(value: Any) -> str:
    """토큰을 NFC 정규화하고 앞뒤 공백/일반 괄호 문자를 제거해 exact matching 기준을 통일한다.

    中文：把 token 统一成可比较的形式；后续只做 exact matching，不做 substring matching。
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    token = unicodedata.normalize("NFC", str(value)).strip().lower()
    token = token.strip(" \t\r\n()[]{}<>〈〉《》「」『』“”\"'`.,，·ㆍ:;!！?？")
    return token


def find_measurement_dictionary() -> Path:
    """고정된 H1H2 측정사전 Excel 파일을 찾는다.

    中文：读取固定的 H1H2 测量词典文件，避免误读旧版本或备份文件。
    """
    if DICTIONARY_FILE.exists():
        return DICTIONARY_FILE

    raise FileNotFoundError(f"H2 measurement dictionary Excel file was not found: {DICTIONARY_FILE}")


def load_dictionary(path: Path) -> tuple[dict[str, DictionaryEntry], pd.DataFrame]:
    """H1H2 측정사전의 세 번째 sheet를 읽고 exact matching용 token 사전을 만든다.

    中文：读取 H2 词典并生成查找表。判断规则为：
    - 등재YN=Y 或 판정=등재 -> registered
    - 판정=미등재 -> oov
    - 판정=합성 -> compound
    - 不符合以上规则 -> unmatched
    """
    if not path.exists():
        raise FileNotFoundError(f"Dictionary file not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        raw = pd.read_excel(path, sheet_name=2)
    else:
        raise RuntimeError(f"H2 dictionary must be an Excel file, not: {path}")

    required = {"token", "등재YN", "판정"}
    missing = required - set(raw.columns)
    if missing:
        raise RuntimeError(f"H2 dictionary misses required columns: {sorted(missing)}")

    df = raw.copy()
    df["normalized_token"] = df["token"].map(normalize_token)
    df = df[df["normalized_token"] != ""].copy()

    dictionary: dict[str, DictionaryEntry] = {}
    for normalized, group in df.groupby("normalized_token", sort=False):
        decisions = tuple(group["판정"].fillna("").astype(str).str.strip())
        registered_flags = tuple(group["등재YN"].fillna("").astype(str).str.strip())

        if any(flag.upper() == "Y" for flag in registered_flags) or any(decision == "등재" for decision in decisions):
            status = "registered"
        elif any(decision == "미등재" for decision in decisions):
            status = "oov"
        elif any(decision == "합성" for decision in decisions):
            status = "compound"
        else:
            status = "unmatched"

        dictionary[normalized] = DictionaryEntry(
            status=status,
            raw_tokens=tuple(group["token"].astype(str)),
            decisions=decisions,
            registered_flags=registered_flags,
        )

    return dictionary, df


def load_menu_data(path: Path) -> pd.DataFrame:
    """main evaluation용 메뉴 파일을 읽고 H2 변수 생성에 필요한 기본 컬럼을 정리한다.

    中文：读取 4,574 条主评估菜单，并整理 sample_id 和 menu_name。
    """
    if not path.exists():
        raise FileNotFoundError(f"Menu data file not found: {path}")

    df = pd.read_excel(path)
    required = {SAMPLE_ID_COL, MENU_NAME_COL}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Menu data misses required columns: {sorted(missing)}")

    out = df.copy()
    out["sample_id"] = out[SAMPLE_ID_COL]
    out[MENU_NAME_COL] = out[MENU_NAME_COL].fillna("").astype(str)
    return out


def token_to_dict(token: Any) -> dict[str, Any]:
    """Kiwi Token 객체를 사람이 확인하기 쉬운 dict로 바꾼다.

    中文：把 Kiwi 输出的 token 对象转成字典，方便写入 Excel 后人工审计。
    """
    return {
        "form": getattr(token, "form", ""),
        "tag": getattr(token, "tag", ""),
        "start": getattr(token, "start", None),
        "len": getattr(token, "len", None),
        "lemma": getattr(token, "lemma", ""),
        "raw_form": getattr(token, "raw_form", ""),
        "oov": getattr(token, "oov", None),
    }


def is_empty_menu(menu_name: str) -> bool:
    """공백과 기호를 제거했을 때 비어 있는 메뉴명인지 확인한다.

    中文：判断菜单名是否为空，或是否只由符号构成。
    """
    normalized = normalize_token(menu_name)
    return normalized == "" or PURE_PUNCT_RE.match(normalized) is not None


def is_content_token(form: str, pos: str) -> bool:
    """Kiwi token이 H2 분석에 사용할 유효 내용어인지 판정한다.

    中文：判断一个 Kiwi token 是否进入 H2 的“有效内容词”集合。
    只有通过这里筛选的 token 才会继续和 우리말샘 词典做 exact matching。
    """
    token = normalize_token(form)
    if token == "":
        return False
    if pos in EXCLUDED_POS:
        return False
    if pos.startswith(EXCLUDED_POS_PREFIXES):
        return False
    if pos not in KEEP_POS:
        return False
    if token in UNIT_TOKENS:
        return False
    if token in NON_CONTENT_MARKER_TOKENS:
        return False
    if token in SIZE_MARKER_TOKENS:
        return False
    if SINGLE_LATIN_LETTER_RE.match(token):
        return False
    if PURE_NUMBER_RE.match(token):
        return False
    if SPEC_WITH_UNIT_RE.match(token):
        return False
    if PRICE_OR_QUANTITY_RE.match(token):
        return False
    if PURE_PUNCT_RE.match(token):
        return False
    return True


def classify_token(normalized_token: str, dictionary: dict[str, DictionaryEntry]) -> tuple[str, DictionaryEntry | None]:
    """정규화 token을 H2 측정사전과 exact matching해 registered/oov/compound/unmatched로 분류한다.

    中文：把规范化后的 token 与词典精确匹配，并分为：
    registered=已登记, oov=未登记, compound=合成词, unmatched=词典中找不到。
    """
    entry = dictionary.get(normalized_token)
    if entry is None:
        return "unmatched", None
    return entry.status, entry


def make_pipe_text(values: list[str]) -> str:
    """리스트 값을 엑셀에서 읽기 쉬운 파이프 구분 문자열로 만든다.

    中文：把列表合并成 `a | b | c` 形式，方便在 Excel 中查看。
    """
    return " | ".join(values)


def analyze_menu(row: pd.Series, kiwi: Kiwi, dictionary: dict[str, DictionaryEntry]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """메뉴 1건을 Kiwi로 분석하고 H2 OOV 변수와 token 단위 감사 기록을 생성한다.

    中文：对单条菜单做 Kiwi 分词，筛选有效内容词，匹配 H2 词典，并生成菜单级变量和 token 级审计记录。
    """
    sample_id = row["sample_id"]
    menu_name = str(row[MENU_NAME_COL])
    empty_menu = is_empty_menu(menu_name)

    kiwi_tokens = kiwi.tokenize(menu_name) if not empty_menu else []
    kiwi_raw = [token_to_dict(token) for token in kiwi_tokens]

    valid_tokens: list[str] = []
    registered_tokens: list[str] = []
    oov_tokens: list[str] = []
    compound_tokens: list[str] = []
    unmatched_tokens: list[str] = []
    token_rows: list[dict[str, Any]] = []

    for position, token in enumerate(kiwi_tokens, start=1):
        form = getattr(token, "form", "")
        pos = getattr(token, "tag", "")
        normalized = normalize_token(form)
        kept = is_content_token(form, pos)

        status = "excluded"
        entry: DictionaryEntry | None = None
        compound_note = ""

        if kept:
            status, entry = classify_token(normalized, dictionary)
            valid_tokens.append(normalized)
            if status == "registered":
                registered_tokens.append(normalized)
            elif status == "oov":
                # 판정=미등재인 token만 H2의 OOV로 계산한다.
                # 只有词典明确判定为“미등재”的 token 才计入 H2 OOV。
                oov_tokens.append(normalized)
            elif status == "compound":
                # 합성어는 별도로 기록하되 자동으로 OOV로 계산하지 않는다.
                # 合成词单独记录，但不自动视为 OOV。
                compound_tokens.append(normalized)
                compound_note = "compound_not_counted_as_oov"
            elif status == "unmatched":
                # 사전에 없는 token은 감사 대상으로 남기지만 OOV로 직접 계산하지 않는다.
                # unmatched 表示词典中找不到，需要人工审计；它不等于 OOV。
                unmatched_tokens.append(normalized)

        token_rows.append(
            {
                "sample_id": sample_id,
                "menu_name": menu_name,
                "token_position": position,
                "raw_form": form,
                "normalized_token": normalized,
                "pos": pos,
                "kept_for_h2": int(kept),
                "token_status": status,
                "dictionary_raw_tokens": make_pipe_text(list(entry.raw_tokens)) if entry else "",
                "dictionary_decisions": make_pipe_text(list(entry.decisions)) if entry else "",
                "dictionary_registered_flags": make_pipe_text(list(entry.registered_flags)) if entry else "",
                "compound_note": compound_note,
            }
        )

    valid_vocab_n = len(valid_tokens)
    dict_oov_n = len(oov_tokens)
    dict_oov_ratio = np.nan if valid_vocab_n == 0 else dict_oov_n / valid_vocab_n

    feature_row = {
        "sample_id": sample_id,
        "menu_name": menu_name,
        "kiwi_raw_analysis": json.dumps(kiwi_raw, ensure_ascii=False),
        "valid_tokens": make_pipe_text(valid_tokens),
        "registered_tokens": make_pipe_text(registered_tokens),
        "oov_tokens": make_pipe_text(oov_tokens),
        "compound_tokens": make_pipe_text(compound_tokens),
        "unmatched_tokens": make_pipe_text(unmatched_tokens),
        "valid_vocab_n": valid_vocab_n,
        "dict_oov_n": dict_oov_n,
        "dict_oov_yn": int(dict_oov_n > 0),
        "dict_oov_ratio": dict_oov_ratio,
        "empty_menu_yn": int(empty_menu),
        "no_valid_token_yn": int(valid_vocab_n == 0),
        "has_unmatched_token_yn": int(len(unmatched_tokens) > 0),
        "has_compound_token_yn": int(len(compound_tokens) > 0),
    }

    return feature_row, token_rows


def build_audit_summary(features: pd.DataFrame, token_audit: pd.DataFrame, dictionary_df: pd.DataFrame) -> pd.DataFrame:
    """메뉴/토큰/사전 기준의 기본 감사 통계를 한 표로 정리한다.

    中文：生成审计摘要，用来检查有效词、OOV、compound、unmatched 的总体规模。
    """
    rows = [
        ("menu_n", len(features)),
        ("empty_menu_n", int(features["empty_menu_yn"].sum())),
        ("no_valid_token_n", int(features["no_valid_token_yn"].sum())),
        ("menu_with_unmatched_token_n", int(features["has_unmatched_token_yn"].sum())),
        ("menu_with_compound_token_n", int(features["has_compound_token_yn"].sum())),
        ("menu_with_oov_token_n", int(features["dict_oov_yn"].sum())),
        ("valid_token_n", int(token_audit["kept_for_h2"].sum())),
        ("registered_token_n", int((token_audit["token_status"] == "registered").sum())),
        ("oov_token_n", int((token_audit["token_status"] == "oov").sum())),
        ("compound_token_n", int((token_audit["token_status"] == "compound").sum())),
        ("unmatched_token_n", int((token_audit["token_status"] == "unmatched").sum())),
        ("dictionary_row_n", len(dictionary_df)),
        ("dictionary_unique_normalized_token_n", int(dictionary_df["normalized_token"].nunique())),
        ("kept_pos", ", ".join(sorted(KEEP_POS))),
        ("excluded_pos", ", ".join(sorted(EXCLUDED_POS))),
        ("excluded_pos_prefixes", ", ".join(EXCLUDED_POS_PREFIXES)),
        ("excluded_non_content_marker_tokens", ", ".join(sorted(NON_CONTENT_MARKER_TOKENS))),
        ("excluded_size_marker_tokens", ", ".join(sorted(SIZE_MARKER_TOKENS))),
        ("excluded_single_latin_letter", "true"),
        ("excluded_pure_number", "true"),
        ("excluded_numeric_unit_spec", "contains digit and one of 원/g/kg/mg/ml/l/cc"),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def main() -> None:
    """H2 OOV 변수 생성 전체 절차를 실행하고 Excel 감사 결과를 저장한다.

    中文：执行完整 H2 变量生成流程，并输出一个包含菜单级变量、token 审计、摘要和词典表的 Excel 文件。
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dictionary_file = find_measurement_dictionary()
    dictionary, dictionary_df = load_dictionary(dictionary_file)
    menu_df = load_menu_data(INPUT_MENU_FILE)
    kiwi = Kiwi()

    feature_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []

    for _, row in menu_df.iterrows():
        feature_row, menu_token_rows = analyze_menu(row, kiwi, dictionary)
        feature_rows.append(feature_row)
        token_rows.extend(menu_token_rows)

    features = pd.DataFrame(feature_rows)
    token_audit = pd.DataFrame(token_rows)
    audit_summary = build_audit_summary(features, token_audit, dictionary_df)

    context_cols = [
        col
        for col in ["sample_id", "final_main_category", "industry_group", "quarter"]
        if col in menu_df.columns
    ]
    if context_cols:
        # 회귀나 후속 분석에서 사용할 수 있도록 기본 층화/라벨 정보를 함께 붙인다.
        # 为后续回归或审计保留 gold label、行业、季度等背景变量；它们不参与 OOV 变量构造。
        context = menu_df[context_cols].drop_duplicates("sample_id")
        features = features.merge(context, on="sample_id", how="left")

    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        features.to_excel(writer, sheet_name="menu_oov_features", index=False)
        token_audit.to_excel(writer, sheet_name="token_audit", index=False)
        audit_summary.to_excel(writer, sheet_name="audit_summary", index=False)
        dictionary_df.to_excel(writer, sheet_name="dictionary_normalized", index=False)

    print("H2 OOV feature audit saved.")
    print(f"Dictionary file: {dictionary_file}")
    print(f"Menu features: {OUTPUT_XLSX}")
    print(audit_summary.to_string(index=False))


if __name__ == "__main__":
    main()
