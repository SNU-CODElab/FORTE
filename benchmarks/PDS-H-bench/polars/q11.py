import polars as pl

partsupp = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)

q1 = (
    partsupp.join(supplier, left_on="PS_SUPPKEY", right_on="S_SUPPKEY")
    .join(nation, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .filter(pl.col("N_NAME") == "GERMANY")
)
q2 = q1.select(
    (pl.col("PS_SUPPLYCOST") * pl.col("PS_AVAILQTY")).sum().round(2).alias("TMP") * 0.0001
)

q_final = (
    q1.group_by("PS_PARTKEY")
    .agg(
        (pl.col("PS_SUPPLYCOST") * pl.col("PS_AVAILQTY"))
        .sum()
        .round(2)
        .alias("VALUE")
    )
    .join(q2, how="cross")
    .filter(pl.col("VALUE") > pl.col("TMP"))
    .select("PS_PARTKEY", "VALUE")
    .sort("VALUE", descending=True)
)
print(q_final)
