import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)

q1 = (
    customer.with_columns(pl.col("C_PHONE").str.slice(0, 2).alias("cntrycode"))
    .filter(pl.col("cntrycode").is_in(["13","31","23","29","30","18","17"]))
    .select("C_ACCTBAL", "C_CUSTKEY", "cntrycode")
)

q2 = q1.filter(pl.col("C_ACCTBAL") > 0.0).select(
    pl.col("C_ACCTBAL").mean().alias("avg_acctbal")
)

q3 = orders.select(pl.col("O_CUSTKEY").unique()).with_columns(
    pl.col("O_CUSTKEY").alias("C_CUSTKEY")
)

q_final = (
    q1.join(q3, on="C_CUSTKEY", how="left")
    .filter(pl.col("O_CUSTKEY").is_null())
    .join(q2, how="cross")
    .filter(pl.col("C_ACCTBAL") > pl.col("avg_acctbal"))
    .group_by("cntrycode")
    .agg(
        pl.col("C_ACCTBAL").count().alias("numcust"),
        pl.col("C_ACCTBAL").sum().round(2).alias("totacctbal"),
    )
    .sort("cntrycode")
)
print(q_final)
