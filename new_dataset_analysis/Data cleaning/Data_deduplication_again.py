import os
from pathlib import Path

import pandas as pd

# =========================
# 1. 输入和输出路径
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_FILE = PROJECT_ROOT / "merged_dedup_all.csv"
OUTPUT_DIR = PROJECT_ROOT

# 读取合并后的数据
merged_df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)

# =========================
# 3. 合并后再次严格去重
# 去重规则：同一家店 + 同一菜单名 + 同一价格 + 同一描述
# =========================
merged_df["store_id"] = merged_df["store_id"].astype(str)
merged_df["menu_name"] = merged_df["menu_name"].fillna("").astype(str)
merged_df["description"] = merged_df["description"].fillna("").astype(str)
merged_df["price"] = pd.to_numeric(merged_df["price"], errors="coerce")

dedup_keys = ["store_id", "menu_name", "price", "description"]

# 检查合并后重复数量
cross_duplicate_count = merged_df.duplicated(
    subset=dedup_keys,
    keep="first"
).sum()

print("=" * 80)
print("合并后跨文件严格重复数量:", cross_duplicate_count)

# 保存 source_file 信息：看同一条菜单来自几个时间文件
source_info = (
    merged_df
    .groupby(dedup_keys)
    .agg(
        source_file_count=("source_file", "nunique"),
        source_file_list=(
            "source_file",
            lambda x: " | ".join(
                sorted(pd.Series(x).dropna().astype(str).unique())
            )
        )
    )
    .reset_index()
)

# 跨文件再次去重
merged_final = merged_df.drop_duplicates(
    subset=dedup_keys,
    keep="first"
).copy()

# 把 source_file_count / source_file_list 合并回来
merged_final = merged_final.merge(
    source_info,
    on=dedup_keys,
    how="left"
)

# =========================
# 4. 输出去重结果
# =========================
original_rows = len(merged_df)
final_rows = len(merged_final)
removed_rows = original_rows - final_rows
removed_percent = removed_rows / original_rows * 100 if original_rows > 0 else 0

print("=" * 80)
print("跨文件去重结果")
print("合并后原始行数:", original_rows)
print("最终去重后行数:", final_rows)
print("跨文件删除重复行数:", removed_rows)
print("跨文件删除比例: {:.2f}%".format(removed_percent))

print("\n最终数据维度:", merged_final.shape)

# =========================
# 5. 看最终样本
# =========================
print("=" * 80)
print("最终去重数据预览:")
print(merged_final.head(20))

print("=" * 80)
print("随机抽样 30 条查看:")
sample_check = merged_final.sample(
    n=min(30, len(merged_final)),
    random_state=42
)

print(sample_check[
    [
        "store_id",
        "store_name",
        "brand_category",
        "menu_name",
        "price",
        "description",
        "new_menu",
        "source_file_count",
        "source_file_list"
    ]
])

# =========================
# 6. 保存最终去重数据
# =========================
output_file = os.path.join(
    OUTPUT_DIR,
    "merged_dedup_final_with_source_info.csv"
)

merged_final.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 80)
print("最终合并去重数据已保存:")
print(output_file)

# =========================
# 7. 保存最终汇总表
# =========================
summary_df = pd.DataFrame([{
    "merged_rows_before_cross_dedup": original_rows,
    "final_rows_after_cross_dedup": final_rows,
    "removed_rows_cross_file": removed_rows,
    "removed_percent_cross_file": removed_percent,
    "n_unique_store": merged_final["store_id"].nunique(),
    "n_unique_menu_name": merged_final["menu_name"].nunique(),
    "dedup_rule": "store_id + menu_name + price + description"
}])

summary_path = os.path.join(
    OUTPUT_DIR,
    "merged_dedup_final_summary.csv"
)

summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

print("最终汇总表已保存:")
print(summary_path)

print(summary_df)
