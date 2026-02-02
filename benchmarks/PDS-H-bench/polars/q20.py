from datetime import date
import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)
partsupp = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv',try_parse_dates=True)

q1 = (
    lineitem.filter(pl.col("L_SHIPDATE").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"))
    .group_by("L_PARTKEY", "L_SUPPKEY")
    .agg((pl.col("L_QUANTITY").sum() * 0.5).alias("SUM_QUANTITY"))
)
q2 = nation.filter(pl.col("N_NAME") == "CANADA")
q3 = supplier.join(q2, left_on="S_NATIONKEY", right_on="N_NATIONKEY")

q_final = (
    part.filter(pl.col("P_NAME").str.starts_with("forest"))
    .select(pl.col('P_PARTKEY').unique())
    .join(partsupp, left_on="P_PARTKEY", right_on="PS_PARTKEY")
    .join(
        q1,
        left_on=["PS_SUPPKEY", "P_PARTKEY"],
        right_on=["L_SUPPKEY", "L_PARTKEY"],
    )
    .filter(pl.col("PS_AVAILQTY") > pl.col("SUM_QUANTITY"))
    .select(pl.col("PS_SUPPKEY").unique())
    .join(q3, left_on="PS_SUPPKEY", right_on="S_SUPPKEY")
    .select("S_NAME", "S_ADDRESS")
    .sort("S_NAME")
)
print(q_final)
