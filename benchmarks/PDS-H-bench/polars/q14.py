from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)

q_final = (
    lineitem.join(part, left_on="L_PARTKEY", right_on="P_PARTKEY")
    .filter(pl.col("L_SHIPDATE").is_between(date(1995, 9, 1), date(1995, 10, 1), closed="left"))
    .select(
        (
            100.00
            * pl.when(pl.col("P_TYPE").str.contains("PROMO*"))
            .then(pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT")))
            .otherwise(0)
            .sum()
            / (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))).sum()
        )
        .round(2)
        .alias("PROMO_REVENUE")
    )
)
print(q_final)
