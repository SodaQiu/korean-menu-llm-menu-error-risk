from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "analysis_dataset" / "main_clean_dataset_rule_based.csv"
OUTPUT_FILE = Path(__file__).resolve().parent / "sample_industry_quarter_5000.csv"

SAMPLE_N = 5_000
RANDOM_STATE = 42


def allocate_proportionally(counts, sample_n):
    """使用最大余数法按比例分配精确的抽样数量。"""
    # 只保留有样本的分层，并固定索引顺序，保证抽样结果可复现。
    counts = counts[counts > 0].sort_index()
    if counts.sum() < sample_n:
        raise ValueError("Sample size exceeds the available population.")

    # 先按总体占比计算理论抽样数，再取整数部分。
    raw = counts / counts.sum() * sample_n
    allocation = raw.astype(int)
    remainder_n = sample_n - int(allocation.sum())

    # 将取整后剩余的名额分配给小数余数最大的分层。
    if remainder_n:
        remainder_order = (raw - allocation).sort_values(ascending=False).index
        for stratum in remainder_order[:remainder_n]:
            allocation.loc[stratum] += 1

    return allocation


def industry_comparison(population, sample):
    """比较样本与可抽样总体的行业分布差异。"""
    # 分别统计总体和样本中各行业的数量。
    population_n = population["industry_group"].value_counts().sort_index()
    sample_n = sample["industry_group"].value_counts().sort_index()

    # 合并数量、计算占比，并给出样本相对总体的百分点差异。
    comparison = pd.concat(
        [population_n.rename("population_n"), sample_n.rename("sample_n")],
        axis=1,
    ).fillna(0)
    comparison["population_n"] = comparison["population_n"].astype(int)
    comparison["sample_n"] = comparison["sample_n"].astype(int)
    comparison["population_percent"] = (
        comparison["population_n"] / comparison["population_n"].sum() * 100
    ).round(2)
    comparison["sample_percent"] = (
        comparison["sample_n"] / comparison["sample_n"].sum() * 100
    ).round(2)
    comparison["percentage_point_diff"] = (
        comparison["sample_percent"] - comparison["population_percent"]
    ).round(2)
    return comparison.reset_index().rename(columns={"index": "industry_group"})


def main():
    """读取清洗后的数据，按行业和季度分层抽取样本并输出结果。"""
    # 读取数据并将采集日期转换为日期格式，无法解析的日期记为缺失。
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)
    df["collect_date"] = pd.to_datetime(
        df["collect_date"].astype("string").str.replace("/", "-", regex=False),
        errors="coerce",
    )

    # 去除缺少行业或有效采集日期的记录，并生成季度分层字段。
    invalid_date_n = int(df["collect_date"].isna().sum())
    population = df.dropna(subset=["industry_group", "collect_date"]).copy()
    population["quarter"] = population["collect_date"].dt.to_period("Q").astype(str)

    # 统计每个“行业-季度”分层的总体数量，并按比例分配抽样名额。
    stratum_counts = population.groupby(["industry_group", "quarter"]).size()
    allocation = allocate_proportionally(stratum_counts, SAMPLE_N)

    # 在每个分层内独立随机抽样。
    sampled_parts = []
    for i, ((industry, quarter), n) in enumerate(allocation.items()):
        group = population[
            (population["industry_group"] == industry)
            & (population["quarter"] == quarter)
        ]
        sampled_parts.append(group.sample(n=int(n), random_state=RANDOM_STATE + i))

    # 合并所有分层样本后再次打乱顺序，并生成样本行编号。
    sample = (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    sample.insert(0, "sample_row_id", range(len(sample)))
    sample.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # 打印抽样过程摘要和行业占比对比，便于检查样本代表性。
    print(f"Original input rows: {len(df):,}")
    print(f"Rows excluded for invalid collect_date: {invalid_date_n:,}")
    print(f"Eligible population rows: {len(population):,}")
    print(f"Sample rows: {len(sample):,}")
    print(f"Saved: {OUTPUT_FILE}")
    print("\nIndustry proportions: sample versus eligible original population")
    print(industry_comparison(population, sample).to_string(index=False))


if __name__ == "__main__":
    main()
