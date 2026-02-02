import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)

q1 = (
    lineitem.group_by("L_ORDERKEY")
    .agg(pl.col("L_QUANTITY").sum().alias("SUM_QUANTITY"))
    .filter(pl.col("SUM_QUANTITY") > 300)
)

q_final = (
    orders.join(q1, left_on="O_ORDERKEY", right_on="L_ORDERKEY", how="semi")
    .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .join(customer, left_on="O_CUSTKEY", right_on="C_CUSTKEY")
    .group_by("C_NAME", "O_CUSTKEY", "O_ORDERKEY", "O_ORDERDATE", "O_TOTALPRICE")
    .agg(pl.col("L_QUANTITY").sum().alias("COL6"))
    .select(
        pl.col("C_NAME"),
        pl.col("O_CUSTKEY").alias("C_CUSTKEY"),
        pl.col("O_ORDERKEY"),
        pl.col("O_ORDERDATE").alias("O_ORDERDAT"),
        pl.col("O_TOTALPRICE"),
        pl.col("COL6"),
    )
    .sort(by=["O_TOTALPRICE", "O_ORDERDAT"], descending=[True, False])
    .head(100)
)
print(q_final)
