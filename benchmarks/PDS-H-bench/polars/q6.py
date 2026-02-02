from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)    

q_final = (
    lineitem.filter(pl.col("L_SHIPDATE").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"))
    .filter(pl.col("L_DISCOUNT").is_between(0.05, 0.07))
    .filter(pl.col("L_QUANTITY") < 24)
    .with_columns(
        (pl.col("L_EXTENDEDPRICE") * pl.col("L_DISCOUNT")).alias("REVENUE")
    )
    .select(pl.sum("REVENUE"))
)
print(q_final)
