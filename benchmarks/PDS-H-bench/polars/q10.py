from datetime import date
import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)

q_final = (
    customer.join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
    .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .join(nation, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
    .filter(pl.col("O_ORDERDATE").is_between(date(1993, 10, 1), date(1994, 1, 1), closed="left"))
    .filter(pl.col("L_RETURNFLAG") == "R")
    .group_by(
        "C_CUSTKEY",
        "C_NAME",
        "C_ACCTBAL",
        "C_PHONE",
        "N_NAME",
        "C_ADDRESS",
        "C_COMMENT",
    )
    .agg(
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT")))
        .sum()
        .round(2)
        .alias("revenue")
    )
    .select(
        "C_CUSTKEY",
        "C_NAME",
        "revenue",
        "C_ACCTBAL",
        "N_NAME",
        "C_ADDRESS",
        "C_PHONE",
        "C_COMMENT",
    )
    .sort(by="revenue", descending=True)
    .head(20)
)
print(q_final)
