import polars as pl

partsupp = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)

supplier = supplier.filter(
    pl.col("S_COMMENT").str.contains(".*Customer.*Complaints.*")
).select(pl.col("S_SUPPKEY"), pl.col("S_SUPPKEY").alias("PS_SUPPKEY"))

q_final = (
    part.join(partsupp, left_on="P_PARTKEY", right_on="PS_PARTKEY")
    .filter(pl.col("P_BRAND") != "Brand#45")
    .filter(pl.col("P_TYPE").str.contains("MEDIUM POLISHED*").not_())
    .filter(pl.col("P_SIZE").is_in([49, 14, 23, 45, 19, 3, 36, 9]))
    .join(supplier, left_on="PS_SUPPKEY", right_on="S_SUPPKEY", how="left")
    .filter(pl.col("PS_SUPPKEY_right").is_null())
    .group_by("P_BRAND", "P_TYPE", "P_SIZE")
    .agg(pl.col("PS_SUPPKEY").n_unique().alias("SUPPLIER_CNT"))
    .sort(
        by=["SUPPLIER_CNT", "P_BRAND", "P_TYPE", "P_SIZE"],
        descending=[True, False, False, False],
    )
)
print(q_final)
