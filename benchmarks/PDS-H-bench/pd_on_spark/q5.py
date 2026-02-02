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

region_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv')
nation_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
customer_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
line_item_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
supplier_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

var1 = "ASIA"
var2 = pd.Timestamp("1994-01-01")
var3 = pd.Timestamp("1995-01-01")
orders_ds["O_ORDERDATE"] = ps.to_datetime(orders_ds["O_ORDERDATE"], format='%Y-%m-%d')

jn1 = region_ds.merge(nation_ds, left_on="R_REGIONKEY", right_on="N_REGIONKEY")
jn2 = jn1.merge(customer_ds, left_on="N_NATIONKEY", right_on="C_NATIONKEY")
jn3 = jn2.merge(orders_ds, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
jn4 = jn3.merge(line_item_ds, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
jn5 = jn4.merge(
    supplier_ds,
    left_on=["L_SUPPKEY", "N_NATIONKEY"],
    right_on=["S_SUPPKEY", "S_NATIONKEY"],
)

jn5 = jn5[jn5["R_NAME"] == var1]
jn5 = jn5[(jn5["O_ORDERDATE"] >= var2) & (jn5["O_ORDERDATE"] < var3)]
jn5["revenue"] = jn5.L_EXTENDEDPRICE * (1.0 - jn5.L_DISCOUNT)

gb = jn5.groupby("N_NAME", as_index=False)["revenue"].sum()
result_df = gb.sort_values("revenue", ascending=False)
print(result_df)
