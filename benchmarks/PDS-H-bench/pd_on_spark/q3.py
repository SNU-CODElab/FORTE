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

customer_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
line_item_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

orders_ds["O_ORDERDATE"] = ps.to_datetime(orders_ds["O_ORDERDATE"], format='%Y-%m-%d')
line_item_ds["L_SHIPDATE"] = ps.to_datetime(line_item_ds["L_SHIPDATE"], format='%Y-%m-%d')

var1 = "BUILDING"
var2 = pd.Timestamp("1995-03-15")

fcustomer = customer_ds[customer_ds["C_MKTSEGMENT"] == var1]

jn1 = fcustomer.merge(orders_ds, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
jn2 = jn1.merge(line_item_ds, left_on="O_ORDERKEY", right_on="L_ORDERKEY")

jn2 = jn2[jn2["O_ORDERDATE"] < var2]
jn2 = jn2[jn2["L_SHIPDATE"] > var2]
jn2["revenue"] = jn2.L_EXTENDEDPRICE * (1 - jn2.L_DISCOUNT)

gb = jn2.groupby(
    ["O_ORDERKEY", "O_ORDERDATE", "O_SHIPPRIORITY"], as_index=False
)
agg = gb["revenue"].sum()

sel = agg.loc[:, ["O_ORDERKEY", "revenue", "O_ORDERDATE", "O_SHIPPRIORITY"]]
sel = sel.rename(columns={"O_ORDERKEY": "L_ORDERKEY"})

sorted_df = sel.sort_values(by=["revenue", "O_ORDERDATE"], ascending=[False, True])
result_df = sorted_df.head(10)
print(result_df)
