import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)
partsupp = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)

q_final = (
    part.join(partsupp, left_on="P_PARTKEY", right_on="PS_PARTKEY")
    .join(supplier, left_on="PS_SUPPKEY", right_on="S_SUPPKEY")
    .join(
        lineitem,
        left_on=["P_PARTKEY", "PS_SUPPKEY"],
        right_on=["L_PARTKEY", "L_SUPPKEY"],
    )
    .join(orders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")
    .join(nation, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .filter(pl.col("P_NAME").str.contains("green"))
    .select(
        pl.col("N_NAME").alias("nation"),
        pl.col("O_ORDERDATE").dt.year().alias("O_YEAR"),
        (
            pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))
            - pl.col("PS_SUPPLYCOST") * pl.col("L_QUANTITY")
        ).alias("amount"),
    )
    .group_by("nation", "O_YEAR")
    .agg(pl.sum("amount").round(2).alias("SUM_PROFIT"))
    .sort(by=["nation", "O_YEAR"], descending=[False, True])
)
print(q_final)
