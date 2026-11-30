from pathlib import Path
import re
import pandas as pd
import os

# ============================================================
# 0. Settings
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_FILE = PROJECT_ROOT / "merged_dedup_final_with_source_info.csv"

OUTPUT_DIR = PROJECT_ROOT / "analysis_dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAIN_OUTPUT_FILE = OUTPUT_DIR / "main_clean_dataset_rule_based.csv"
FULL_EXCLUSION_OUTPUT_FILE = OUTPUT_DIR / "main_dataset_with_rule_based_exclusion_flags.csv"

# ============================================================
# 1. Category mapping
# ============================================================
INDUSTRY_GROUP_MAP = {
    "한식": "Korean_Snack",
    "분식": "Korean_Snack",
    "중식": "Chinese",
    "서양식": "Western",
    "피자": "Pizza_Fastfood_Chicken",
    "패스트푸드": "Pizza_Fastfood_Chicken",
    "치킨": "Pizza_Fastfood_Chicken",
    "일식": "Japanese",
}

KEEP_COLS = [
    "no",
    "collect_date",
    "clos_ym",
    "clos_yy",
    "brand_name",
    "brand_category",
    "industry_group",
    "registration_num",
    "store_name",
    "store_id",
    "menu_count",
    "menu_name",
    "menu_id",
    "new_menu",
    "price",
    "description",
    "image_1",
    "hasnpay",
    "baemin",
    "visitorreviewstotal",
    "menu_list_url",
    "if_date",
    "source_file",
    "source_file_count",
    "source_file_list",
]

# ============================================================
# 2. Rule-based exclusion dictionaries
#    不包含 manual_421 menu_id 删除
# ============================================================

SIDE_RICE_EXACT = {
    "밥", "공기밥", "공깃밥", "추가밥", "추가공기밥", "쌀밥", "백미밥",
    "면", "소면", "냉면사리", "라면사리", "우동사리", "당면사리",
    "국물", "육수", "추가국물", "추가",
    "칼국수사리", "떡사리", "면사리", "수제비사리", "쫄면사리",
}

BANCHAN_EXACT = {
    "김치", "깍두기", "배추김치", "총각김치", "갓김치", "열무김치",
    "파김치", "백김치", "나박김치", "깻잎김치",
    "단무지", "무생채", "깻잎", "깻잎장아찌", "양파", "양파장아찌",
    "쌈채소", "상추", "깻잎쌈", "오이", "오이무침", "미역", "미역무침",
    "콩나물", "콩나물무침", "시금치", "시금치무침", "도라지", "도라지무침",
    "계란후라이", "계란말이", "계란찜", "나물", "나물무침",
    "간장", "고추장", "된장", "쌈장", "소스", "양념", "드레싱",
    "머스타드", "케찹", "와사비", "간장소스", "초고추장",
    "김", "구운김", "조미김", "김자반",
    "치킨무", "피클", "스리라차마요", "스리라차", "마요", "마요네즈",
    "파마산치즈", "파마산", "콩가루", "편마늘", "갈릭", "갈릭칩",
    "살사", "망고살사", "치즈가루", "요거트소스", "비엔나",
    "달걀후라이", "달걀", "고추", "청양고추", "양배추", "양배추샐러드",
    "미니반찬", "반찬", "먹태", "치즈",
}

BEVERAGE_KEYWORDS = {
    "콜라", "사이다", "환타", "펩시", "칠성사이다", "코카콜라", "탐스",
    "제로콜라", "제로사이다", "탄산음료",
    "생수", "정수", "미네랄워터", "아이시스", "삼다수", "에비앙",
    "오미자", "식혜", "수정과", "매실차", "유자차", "레몬차", "오렌지주스",
    "소주", "맥주", "막걸리", "와인", "청주", "하이볼", "칵테일",
    "카스", "하이트", "테라", "클라우드", "진로", "참이슬",
    "에이드", "아메리카노", "카페라떼", "카페 라떼", "라떼", "라테",
    "카푸치노", "카페모카", "모카", "에스프레소", "플랫화이트",
    "아이스티", "아이스 티", "스무디", "쉐이크", "셰이크",
    "프라푸치노", "버블티", "밀크티", "핫초코", "코코아",
    "빙홍차", "녹차라떼", "그린티라떼", "녹차", "홍차",
    "아샷추", "바닐라라떼", "카라멜라떼",
    "스프라이트", "트레비", "웰치스", "마운틴듀", "닥터페퍼",
    "봉봉", "초록매실", "갈아만든", "포카리", "게토레이", "파워에이드",
    "비타500", "박카스",
    "주스", "쥬스", "딸기주스", "오렌지쥬스", "캐플주스",
    "백세주", "화요", "별빛청하", "청하", "고량주", "연태", "연태고량주",
    "산사춘", "처음처럼", "새로", "좋은데이", "잎새주",
}

BEVERAGE_EXACT = {"물"}

SERVICE_EXACT = {
    "배달비", "배달료", "포장비", "포장료", "서비스료", "봉사료", "팁",
    "일회용 수저", "일회용 그릇", "포장용기", "봉투", "비닐봉투",
    "서비스", "무료서비스",
    "배달팁", "추가배달팁", "배달료추가",
}

INFANT_KEYWORDS = {
    "이유식", "미취학", "미취학아동", "아동용", "키즈"
}

META_KEYWORDS = {
    "선물박스", "기프트", "기프트박스", "패키지",
    "리뷰이벤트", "리뷰 이벤트", "이벤트", "무한리필",
}

OPTION_MARKER_PAT = re.compile(
    r"^\+|^\+\+|^\+\s|^[\-\+~]\s|\+공기|\+공깃|\+밥"
    r"|추가$|extra$|add-on\s|^옵션|^OPT|^Option\s"
    r"|^\(추가|^\[추가|^\(옵션|^\[옵션"
    r"|^\[옵션\]|^\(옵션\)|^옵션\s|^\[세트\]|^\(세트\)"
    r"|^[Ss]et\s?\d+$|^[A-D]\s?[Ss]et$|^[Ff]amily\s[Ss]et$"
    r"|^추천\s|^오늘의|^금주의"
    r"|^세트\s?\d+$|^[Ss]et\s?[A-Z]$"
    r"|주문시.*무료|선택.*가능|선택.*불가"
)

SIDE_PAT = re.compile(
    r"^공기밥|^공깃밥|^추가밥|^밥\s|밥\s추가$|밥\(|밥 추가"
    r"|사리\s추가|^사리|사리추가|사리\("
    r"|국물\s추가|^국물추가"
)

SERVICE_PAT = re.compile(
    r"^배달비|^포장비|^서비스|일회용\s|용기\s추가|봉투|배달팁|배달료"
)

DELIVERY_AREA_PAT = re.compile(
    r"배달팁|배달료|배달지역|배달가능|배달가능지역"
    r"|지역.*추가|^.*?지역.*?(아파트|빌라|단지|마을|동)"
)

META_PAT = re.compile(
    r"무한리필|리뷰\s?이벤트|이벤트.*리뷰|증정"
    r"|애정.*마음|고객님.*양해|선물박스|기프트박스"
)

ADD_UNIT_PAT = re.compile(
    r"\(\d+\s*개\)|\(\d+\s*개당\)|\(개당\)|\(1개\)"
    r"|^\s*\d+\s*개\s*$"
)

DIGIT_ONLY_PAT = re.compile(r"^[\d\s\-\+,\.,]+$")
REPEAT_CHAR_PAT = re.compile(r"^(.)\1{2,}$")
BANCHAN_SUFFIX_PAT = re.compile(r"\s*(\(\d+\s*개\)|\(\d+\)|추가|추가선택|추가옵션)$")

# ============================================================
# 3. Functions
# ============================================================

def check_required_columns(df, cols):
    missing_cols = [col for col in cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


def is_banchan_variant(name):
    normalized = BANCHAN_SUFFIX_PAT.sub("", name.strip())
    normalized = normalized.strip()
    return len(normalized) <= 8 and normalized in BANCHAN_EXACT


def should_exclude(menu_name):
    """
    Rule-based menu-level exclusion.
    不包含 manual_421 menu_id 删除。
    """
    if not menu_name or not isinstance(menu_name, str):
        return True, "empty"

    name = menu_name.strip()

    if len(name) <= 2:
        return True, "too_short"

    if DIGIT_ONLY_PAT.fullmatch(name):
        return True, "digit_only"

    if REPEAT_CHAR_PAT.fullmatch(name):
        return True, "repeat_char"

    if OPTION_MARKER_PAT.search(name):
        return True, "option_marker"

    if name in SIDE_RICE_EXACT or SIDE_PAT.search(name):
        return True, "side_rice"

    if name in BANCHAN_EXACT:
        return True, "banchan"

    if is_banchan_variant(name):
        return True, "banchan_variant"

    if len(name) <= 6 and any(keyword in name for keyword in BANCHAN_EXACT):
        return True, "banchan_partial"

    if name in BEVERAGE_EXACT or any(keyword in name for keyword in BEVERAGE_KEYWORDS):
        return True, "beverage"

    if name in SERVICE_EXACT or SERVICE_PAT.search(name):
        return True, "service"

    if any(keyword in name for keyword in INFANT_KEYWORDS):
        return True, "infant"

    if any(keyword in name for keyword in META_KEYWORDS) or META_PAT.search(name):
        return True, "meta_info"

    if DELIVERY_AREA_PAT.search(name):
        return True, "delivery_area"

    if ADD_UNIT_PAT.search(name) and len(name) <= 12:
        return True, "add_unit_short"

    return False, "keep"


def apply_exclusion_rules(df):
    df_out = df.copy()

    result = df_out["menu_name"].apply(should_exclude)
    df_out["exclude_flag"] = result.map(lambda x: x[0])
    df_out["exclude_reason"] = result.map(lambda x: x[1])

    return df_out


def save_exclusion_summary(df_with_exclusion):
    reason_counts = df_with_exclusion["exclude_reason"].value_counts(dropna=False)

    reason_summary = pd.DataFrame({
        "exclude_reason": reason_counts.index,
        "n": reason_counts.values,
        "percent": (reason_counts.values / len(df_with_exclusion) * 100).round(2),
    })

    before_counts = df_with_exclusion["industry_group"].value_counts().sort_index()
    excluded_counts = (
        df_with_exclusion[df_with_exclusion["exclude_flag"]]["industry_group"]
        .value_counts()
        .reindex(before_counts.index, fill_value=0)
    )
    after_counts = before_counts - excluded_counts

    industry_summary = pd.DataFrame({
        "industry_group": before_counts.index,
        "before_clean": before_counts.values,
        "excluded": excluded_counts.values,
        "after_clean": after_counts.values,
        "excluded_percent": (excluded_counts.values / before_counts.values * 100).round(2),
    })

    print("\n=== Rule-based exclusion reason summary ===")
    print(reason_summary)

    print("\n=== Industry group before / after rule-based cleaning ===")
    print(industry_summary)

    return reason_summary, industry_summary


# ============================================================
# 4. Main cleaning pipeline
# ============================================================

print("=== Rule-based clean dataset generation started ===")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original final deduplicated dataset shape:", df.shape)

check_required_columns(
    df,
    [
        "brand_name",
        "brand_category",
        "store_name",
        "store_id",
        "menu_name",
        "menu_id",
        "price",
        "description",
    ]
)

# 4.1 Normalize brand_category
df["brand_category"] = df["brand_category"].astype("string").str.strip()

print("\n=== Original brand_category distribution ===")
print(df["brand_category"].value_counts(dropna=False))

# 4.2 Map to 5 industry groups
df["industry_group"] = df["brand_category"].map(INDUSTRY_GROUP_MAP)

# 4.3 Save categories outside the main task
excluded_category_df = df[df["industry_group"].isna()].copy()
included_category_df = df.dropna(subset=["industry_group"]).copy()

print("\nExcluded category dataset shape:", excluded_category_df.shape)
print("Included category dataset shape:", included_category_df.shape)

print("\n=== Excluded brand_category distribution ===")
print(excluded_category_df["brand_category"].value_counts(dropna=False))

print("\n=== Included industry_group distribution ===")
print(included_category_df["industry_group"].value_counts(dropna=False))

# 4.4 Apply rule-based exclusion
df_with_exclusion = apply_exclusion_rules(included_category_df)

# 保存带 exclude_flag / exclude_reason 的完整版本，方便检查
df_with_exclusion.to_csv(FULL_EXCLUSION_OUTPUT_FILE, index=False, encoding="utf-8-sig")

# 4.5 Save exclusion summaries
reason_summary, industry_summary = save_exclusion_summary(df_with_exclusion)

# 4.6 Keep only clean records
df_clean = df_with_exclusion[~df_with_exclusion["exclude_flag"]].copy()

print("\nClean main analysis dataset shape:", df_clean.shape)

# 4.7 Save clean dataset
existing_keep_cols = [col for col in KEEP_COLS if col in df_clean.columns]
df_clean_output = df_clean[existing_keep_cols].reset_index(drop=True)

df_clean_output.to_csv(MAIN_OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n=== Final outputs ===")
print("Clean main dataset:", MAIN_OUTPUT_FILE)
print("Dataset with exclusion flags:", FULL_EXCLUSION_OUTPUT_FILE)
