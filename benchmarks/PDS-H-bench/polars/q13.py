import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)

orders = orders.filter(pl.col("O_COMMENT").str.contains("special.*requests").not_())
q_final = (
    customer.join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY", how="left")
    .group_by("C_CUSTKEY")
    .agg(pl.col("O_ORDERKEY").count().alias("C_COUNT"))
    .group_by("C_COUNT")
    .len()
    .select(pl.col("C_COUNT"), pl.col("len").alias("CUSTDIST"))
    .sort(by=["CUSTDIST", "C_COUNT"], descending=[True, True])
)
print(q_final)
