from datetime import date
import polars as pl

line_item_ds = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)

result = line_item_ds.filter(pl.col("L_SHIPDATE") <= date(1998,9,2)) \
    .group_by("L_RETURNFLAG", "L_LINESTATUS") \
    .agg(
        pl.sum("L_QUANTITY").alias("SUM_QTY"),
        pl.sum("L_EXTENDEDPRICE").alias("SUM_BASE_PRICE"),
        (pl.col("L_EXTENDEDPRICE") * (1.0 - pl.col("L_DISCOUNT"))).sum().alias("SUM_DISC_PRICE"),
        (pl.col("L_EXTENDEDPRICE")
            * (1.0 - pl.col("L_DISCOUNT"))
            * (1.0 + pl.col("L_TAX"))).sum().alias("SUM_CHARGE"),
        pl.mean("L_QUANTITY").alias("AVG_QTY"),
        pl.mean("L_EXTENDEDPRICE").alias("AVG_PRICE"),
        pl.mean("L_DISCOUNT").alias("AVG_DISC"),
        pl.len().alias("COUNT_ORDER"),
    ) \
    .sort("L_RETURNFLAG", "L_LINESTATUS")
print(result)
