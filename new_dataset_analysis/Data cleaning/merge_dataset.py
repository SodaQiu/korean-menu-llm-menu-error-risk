import pandas as pd
import os
from pathlib import Path

# =========================
# 1. 输入和输出路径
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = PROJECT_ROOT / "dedup_files"
OUTPUT_FILE = PROJECT_ROOT / "merged_dedup_all.csv"

# 找到所有 dedup 文件
dedup_files = sorted(
    f for f in os.listdir(INPUT_DIR)
    if f.endswith("_dedup.csv")
)

print("检测到的 dedup 文件：")
for f in dedup_files:
    print(f)

if not dedup_files:
    raise FileNotFoundError(f"未在 {INPUT_DIR} 中找到任何 _dedup.csv 文件。")

# =========================
# 2. 逐个读取并合并
# =========================
df_list = []

for file_name in dedup_files:
    print("=" * 80)
    print("正在读取：", file_name)

    file_path = INPUT_DIR / file_name
    df_temp = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)

    # 添加来源文件名，方便后续追踪来自哪个时间段
    df_temp["source_file"] = file_name

    print("数据维度:", df_temp.shape)

    df_list.append(df_temp)

# 合并
merged_df = pd.concat(df_list, ignore_index=True)

print("=" * 80)
print("合并后数据维度:", merged_df.shape)
print(merged_df.head())

# =========================
# 3. 保存合并后的 CSV
# =========================
merged_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("已保存合并后的去重数据集:")
print(OUTPUT_FILE)
