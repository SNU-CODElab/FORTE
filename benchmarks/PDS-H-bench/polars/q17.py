import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)

q1 = (
    part.filter(pl.col("P_BRAND") == "Brand#23")
    .filter(pl.col("P_CONTAINER") == "MED BOX")
    .join(lineitem, how="left", left_on="P_PARTKEY", right_on="L_PARTKEY")
)

q_final = (
    q1.group_by("P_PARTKEY")
    .agg((0.2 * pl.col("L_QUANTITY").mean()).alias("AVG_QUANTITY"))
    .select(pl.col("P_PARTKEY").alias("KEY"), pl.col("AVG_QUANTITY"))
    .join(q1, left_on="KEY", right_on="P_PARTKEY")
    .filter(pl.col("L_QUANTITY") < pl.col("AVG_QUANTITY"))
    .select((pl.col("L_EXTENDEDPRICE").sum() / 7.0).round(2).alias("AVG_YEARLY"))
)
print(q_final)
