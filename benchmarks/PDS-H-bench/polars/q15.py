from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)

revenue = (
    lineitem.filter(pl.col("L_SHIPDATE").is_between(date(1996, 1, 1), date(1996, 4, 1), closed="left"))
    .group_by("L_SUPPKEY")
    .agg(
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT")))
        .sum()
        .alias("TOTAL_REVENUE")
    )
    .select(pl.col("L_SUPPKEY").alias("SUPPLIER_NO"), pl.col("TOTAL_REVENUE"))
)

q_final = (
    supplier.join(revenue, left_on="S_SUPPKEY", right_on="SUPPLIER_NO")
    .filter(pl.col("TOTAL_REVENUE") == pl.col("TOTAL_REVENUE").max())
    .with_columns(pl.col("TOTAL_REVENUE").round(2))
    .select("S_SUPPKEY", "S_NAME", "S_ADDRESS", "S_PHONE", "TOTAL_REVENUE")
    .sort("S_SUPPKEY")
)
print(q_final)
