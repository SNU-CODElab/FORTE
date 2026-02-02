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

line_item_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
orders_ds["O_ORDERDATE"] = ps.to_datetime(orders_ds["O_ORDERDATE"], format='%Y-%m-%d')

var1 = pd.Timestamp("1993-07-01")
var2 = pd.Timestamp("1993-10-01")

jn = line_item_ds.merge(orders_ds, left_on="L_ORDERKEY", right_on="O_ORDERKEY")

jn = jn[(jn["O_ORDERDATE"] >= var1) & (jn["O_ORDERDATE"] < var2)]
jn = jn[jn["L_COMMITDATE"] < jn["L_RECEIPTDATE"]]

jn = jn.drop_duplicates(subset=["O_ORDERPRIORITY", "L_ORDERKEY"])

gb = jn.groupby("O_ORDERPRIORITY", as_index=False)
agg = gb.agg(order_count=ps.NamedAgg(column="O_ORDERKEY", aggfunc="count"))

result_df = agg.sort_values(["O_ORDERPRIORITY"])
print(result_df)
