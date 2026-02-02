import pandas as pd
import pyspark.pandas as ps
from pyspark.sql import SparkSession
spark = (
    SparkSession.builder
    .master("local[16]")
    .config("spark.sql.ansi.enabled", "false")
    .config("spark.log.level", "OFF")
    .config("spark.sql.codegen.cache.maxEntries", "0")
    .config("spark.driver.memory", "240g")
    .config("spark.executor.memory", "240g")
    .getOrCreate()
)

line_item_ds = ps.read_csv('/root/data/yoonhochoi/tpch/S1/csvs/lineitem.csv')

line_item_ds["L_SHIPDATE"] = ps.to_datetime(line_item_ds["L_SHIPDATE"], format='%Y-%m-%d')
var1 = pd.Timestamp("1998-09-02")
filt = line_item_ds[line_item_ds["L_SHIPDATE"] <= var1]

# filt["DISC_PRICE"] = filt.L_EXTENDEDPRICE * (1.0 - filt.L_DISCOUNT)
# filt["CHARGE"] = (
#     filt.L_EXTENDEDPRICE * (1.0 - filt.L_DISCOUNT) * (1.0 + filt.L_TAX)
# )

# gb = filt.groupby(["L_RETURNFLAG", "L_LINESTATUS"], as_index=False)
# agg = gb.agg(
#     SUM_QTY=ps.NamedAgg(column="L_QUANTITY", aggfunc="sum"),
#     SUM_BASE_PRICE=ps.NamedAgg(column="L_EXTENDEDPRICE", aggfunc="sum"),
#     SUM_DISC_PRICE=ps.NamedAgg(column="DISC_PRICE", aggfunc="sum"),
#     SUM_CHARGE=ps.NamedAgg(column="CHARGE", aggfunc="sum"),
#     AVG_QTY=ps.NamedAgg(column="L_QUANTITY", aggfunc="mean"),
#     AVG_PRICE=ps.NamedAgg(column="L_EXTENDEDPRICE", aggfunc="mean"),
#     AVG_DISC=ps.NamedAgg(column="L_DISCOUNT", aggfunc="mean"),
#     COUNT_ORDER=ps.NamedAgg(column="L_ORDERKEY", aggfunc="count"),
# )

# result_df = agg.sort_values(["L_RETURNFLAG", "L_LINESTATUS"])
import time
result_df = filt.to_spark()
t0 = time.time()
result_df.explain("extended")
t1 = time.time()
print(f"Time taken: {t1 - t0} seconds")
t2 = time.time()
result_df.collect()
t3 = time.time()
print(f"Time taken: {t3 - t2} seconds")