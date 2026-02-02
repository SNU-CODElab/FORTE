from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)

q_final = (
    orders.join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .filter(pl.col("L_SHIPMODE").is_in(["MAIL", "SHIP"]))
    .filter(pl.col("L_COMMITDATE") < pl.col("L_RECEIPTDATE"))
    .filter(pl.col("L_SHIPDATE") < pl.col("L_COMMITDATE"))
    .filter(pl.col("L_RECEIPTDATE").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"))
    .with_columns(
        pl.when(pl.col("O_ORDERPRIORITY").is_in(["1-URGENT", "2-HIGH"]))
        .then(1)
        .otherwise(0)
        .alias("HIGH_LINE_COUNT"),
        pl.when(pl.col("O_ORDERPRIORITY").is_in(["1-URGENT", "2-HIGH"]).not_())
        .then(1)
        .otherwise(0)
        .alias("LOW_LINE_COUNT"),
    )
    .group_by("L_SHIPMODE")
    .agg(pl.col("HIGH_LINE_COUNT").sum(), pl.col("LOW_LINE_COUNT").sum())
    .sort("L_SHIPMODE")
)
print(q_final)
