import pandas as pd
import numpy as np
import os
import re
from pathlib import Path

# =========================
# 1. 读取项目根目录下 fixed_output 里的 fixed csv 文件
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "fixed_output"

fixed_files = [
    f for f in os.listdir(INPUT_DIR)
    if f.endswith("_fixed.csv")
]

print("检测到的 fixed CSV 文件：")
for f in fixed_files:
    print(f)


# =========================
# 2. 菜单名标准化函数
# =========================
def normalize_menu_name(x):
    if pd.isna(x):
        return ""

    x = str(x)
    x = x.lower()
    x = x.strip()

    # 去掉所有空格
    x = re.sub(r"\s+", "", x)

    # 去掉括号及括号内容
    x = re.sub(r"\([^)]*\)", "", x)
    x = re.sub(r"\[[^\]]*\]", "", x)
    x = re.sub(r"\{[^}]*\}", "", x)

    # 去掉常见营销/状态词
    remove_words = [
        "대표", "인기", "추천", "베스트", "best",
        "new", "신메뉴", "히트", "hot",
        "단품", "세트", "set",
        "포장", "배달", "행사", "이벤트"
    ]

    for w in remove_words:
        x = x.replace(w, "")

    # 去掉特殊符号，只保留韩文、英文、数字
    x = re.sub(r"[^가-힣a-z0-9]", "", x)

    return x


# =========================
# 3. 对每个 fixed 文件做变体检查
# =========================
all_variant_results = []
summary_list = []

for file_name in fixed_files:
    print("=" * 80)
    print("正在分析 fixed CSV 文件：", file_name)

    file_path = INPUT_DIR / file_name
    df = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)

    # 基础字段处理
    df["store_id"] = df["store_id"].astype(str)
    df["menu_name"] = df["menu_name"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    original_rows = len(df)

    # =========================
    # A. 严格重复检查
    # 不删除，只统计
    # =========================
    strict_duplicate_count = df.duplicated(
      subset=["store_id", "menu_name", "price", "description"],
      keep="first"
    ).sum()

    strict_duplicate_percent = strict_duplicate_count / original_rows * 100

    print("原始行数:", original_rows)
    print("严格重复行数:", strict_duplicate_count)
    print("严格重复比例: {:.2f}%".format(strict_duplicate_percent))


    # =========================
    # A-2. 生成并保存严格去重后的数据集
    # =========================
    df_dedup = df.drop_duplicates(
        subset=["store_id", "menu_name", "price", "description"],
        keep="first"
    ).copy()

    output_dir = PROJECT_ROOT / "dedup_files"
    os.makedirs(output_dir, exist_ok=True)

    output_name = file_name.replace("_fixed.csv", "_dedup.csv")
    output_path = output_dir / output_name

    df_dedup.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("去重后行数:", len(df_dedup))
    print("已保存去重数据集:", output_path)


    # =========================
    # B. 为了检查表达变体，先生成标准化菜单名
    # =========================
    df["menu_name_normalized"] = df["menu_name"].apply(normalize_menu_name)

    # 去掉标准化后为空的记录
    df_valid = df[df["menu_name_normalized"] != ""].copy()

    # =========================
    # C. 按 同一家店 + 标准化菜单名 分组
    # =========================
    variant_check = (
        df_valid
        .groupby(["store_id", "menu_name_normalized"])
        .agg(
            n_records=("menu_name", "count"),
            n_unique_original_names=("menu_name", "nunique"),
            n_unique_prices=("price", "nunique"),
            example_original_names=(
                "menu_name",
                lambda x: " | ".join(pd.Series(x).dropna().astype(str).unique()[:8])
            ),
            example_prices=(
                "price",
                lambda x: " | ".join(pd.Series(x).dropna().astype(str).unique()[:8])
            ),
            brand_category=(
                "brand_category",
                lambda x: pd.Series(x).dropna().astype(str).iloc[0]
                if len(pd.Series(x).dropna()) > 0 else ""
            ),
            store_name=(
                "store_name",
                lambda x: pd.Series(x).dropna().astype(str).iloc[0]
                if len(pd.Series(x).dropna()) > 0 else ""
            )
        )
        .reset_index()
    )

    # =========================
    # D. 只看同一个标准化名下，有多个原始表达的情况
    # =========================
    variant_cases = variant_check[
        variant_check["n_unique_original_names"] >= 2
    ].copy()

    variant_cases["source_file"] = file_name

    variant_cases = variant_cases.sort_values(
        ["n_unique_original_names", "n_records"],
        ascending=False
    )

    # =========================
    # E. 汇总统计
    # =========================
    summary = {
        "source_file": file_name,
        "original_rows_fixed": original_rows,
        "strict_duplicate_rows": strict_duplicate_count,
        "strict_duplicate_percent": strict_duplicate_percent,
        "valid_normalized_rows": len(df_valid),
        "n_store_normalized_groups": len(variant_check),
        "n_variant_groups": len(variant_cases),
        "variant_group_percent": len(variant_cases) / len(variant_check) * 100
        if len(variant_check) > 0 else np.nan,
        "rows_in_variant_groups": variant_cases["n_records"].sum(),
        "rows_in_variant_groups_percent": variant_cases["n_records"].sum() / len(df_valid) * 100
        if len(df_valid) > 0 else np.nan
    }

    summary_list.append(summary)
    all_variant_results.append(variant_cases)

    print("标准化菜单组数量:", len(variant_check))
    print("存在表达变体的组数量:", len(variant_cases))
    print("表达变体组比例: {:.2f}%".format(summary["variant_group_percent"]))
    print("涉及菜单记录比例: {:.2f}%".format(summary["rows_in_variant_groups_percent"]))

    print(variant_cases.head(20))
