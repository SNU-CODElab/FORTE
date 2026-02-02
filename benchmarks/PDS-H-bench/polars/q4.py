from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)    

q_final = (
    orders.join(
        (lineitem.filter(pl.col("L_COMMITDATE") < pl.col("L_RECEIPTDATE"))),
        left_on="O_ORDERKEY",
        right_on="L_ORDERKEY",
        how="semi",
    )
    .filter(pl.col("O_ORDERDATE").is_between(date(1993, 7, 1), date(1993, 10, 1), closed="left"))
    .group_by("O_ORDERPRIORITY")
    .agg(pl.len().alias("ORDER_COUNT"))
    .sort("O_ORDERPRIORITY")
)
print(q_final)
