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

lineitem = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

date1 = "1994-01-01"
date2 = "1995-01-01"
sel = (
    (lineitem.L_RECEIPTDATE < date2)
    & (lineitem.L_COMMITDATE < date2)
    & (lineitem.L_SHIPDATE < date2)
    & (lineitem.L_SHIPDATE < lineitem.L_COMMITDATE)
    & (lineitem.L_COMMITDATE < lineitem.L_RECEIPTDATE)
    & (lineitem.L_RECEIPTDATE >= date1)
    & ((lineitem.L_SHIPMODE == "MAIL") | (lineitem.L_SHIPMODE == "SHIP"))
)
flineitem = lineitem[sel]
jn = flineitem.merge(orders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")

def count_by_priority(pdf):
    high = ((pdf["O_ORDERPRIORITY"] == "1-URGENT") | (pdf["O_ORDERPRIORITY"] == "2-HIGH")).sum()
    low  = ((pdf["O_ORDERPRIORITY"] != "1-URGENT") & (pdf["O_ORDERPRIORITY"] != "2-HIGH")).sum()
    return pd.Series({"HIGH_LINE_COUNT": int(high), "LOW_LINE_COUNT": int(low)})

total = jn.groupby("L_SHIPMODE").apply(count_by_priority).reset_index()
print(total)
