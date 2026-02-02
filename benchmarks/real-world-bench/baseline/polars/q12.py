import polars as pl
import numpy as np
from scipy.stats import f, f_oneway, kruskal

teeth_df = pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/bioinformatics/datasets/ToothGrowth.csv")
print(teeth_df.head())

print(teeth_df.describe())

GM = teeth_df.select("len").mean().item()
print(f"Global mean = {GM}")

groupped_by_dose = (
    teeth_df.group_by("dose").agg(mean=pl.mean("len"), count=pl.count()).sort("dose")
)
print(groupped_by_dose)

SS_between = (
    groupped_by_dose.with_columns(
        ss_between=pl.col("count") * ((pl.col("mean") - GM) ** 2)
    )
    .select("ss_between")
    .sum()
    .item()
)
print(f"Sum of Squares between groups = {SS_between}")

teeth_df_with_mean = teeth_df.join(groupped_by_dose, on="dose", how="left")
SS_within = (
    teeth_df_with_mean.with_columns(
        ss_within=(pl.col("len") - pl.col("mean")) ** 2
    )
    .select("ss_within")
    .sum()
    .item()
)
print(f"Sum of Squares within groups = {SS_within}")

SS_total = (
    teeth_df.with_columns(ss_total=(pl.col("len") - GM) ** 2)
    .select("ss_total")
    .sum()
    .item()
)
print(f"Sum of Squares total = {SS_total}")

DF_between = groupped_by_dose.shape[0] - 1
DF_total = teeth_df.shape[0] - 1
DF_within = DF_total - DF_between
print(f"DF between = {DF_between}")
print(f"DF within = {DF_within}")
print(f"DF total = {DF_total}")

MS_between = SS_between / DF_between
MS_within = SS_within / DF_within
print(f"MS between = {MS_between}")
print(f"MS within = {MS_within}")

f_value = MS_between / MS_within
print(f"F-value = {f_value}")

x = np.arange(0, 25, 0.001)
critical_value = f.ppf(0.95, DF_between, DF_within)
p_value = f.sf(f_value, DF_between, DF_within)
print(
    f"Critical value: {critical_value:.2f}, Value: {f_value:.2f}, p_value: {p_value:.2e}"
)

group_df = (
    teeth_df.with_columns(row_nr=pl.int_range(0, pl.count()).over("dose"))
    .pivot(index="row_nr", columns="dose", values="len", aggregate_function=None)
    .drop("row_nr")
)
anova_result = f_oneway(
    *[group_df.select(pl.col(column)) for column in group_df.columns]
)

print("F-value:", anova_result.statistic)
print("P-value:", anova_result.pvalue)

ohe_df = teeth_df.to_dummies(columns=["dose"])

Y = ohe_df.select(pl.col("len")).to_pandas()
X = ohe_df.select(
    [col for col in ohe_df.columns if col.startswith("dose_")]
).to_pandas()

unique_doses = teeth_df.select("dose").unique().sort("dose").to_numpy().flatten()
data = [
    teeth_df.filter(pl.col("dose") == dose).select(pl.col("len")).to_numpy()
    for dose in unique_doses
]
kruskal_result = kruskal(*data)