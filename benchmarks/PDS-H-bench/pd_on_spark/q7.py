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

nation_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
customer_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
line_item_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
supplier_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

var1 = "FRANCE"
var2 = "GERMANY"
var3 = pd.Timestamp("1995-01-01")
var4 = pd.Timestamp("1996-12-31")

line_item_ds["L_SHIPDATE"] = ps.to_datetime(line_item_ds["L_SHIPDATE"], format='%Y-%m-%d')

n1 = nation_ds[(nation_ds["N_NAME"] == var1)]
n2 = nation_ds[(nation_ds["N_NAME"] == var2)]

jn1 = customer_ds.merge(n1, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
jn2 = jn1.merge(orders_ds, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
jn2 = jn2.rename(columns={"N_NAME": "CUST_NATION"})
jn3 = jn2.merge(line_item_ds, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
jn4 = jn3.merge(supplier_ds, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
jn5 = jn4.merge(n2, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
df1 = jn5.rename(columns={"N_NAME": "SUPP_NATION"})

jn1 = customer_ds.merge(n2, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
jn2 = jn1.merge(orders_ds, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
jn2 = jn2.rename(columns={"N_NAME": "CUST_NATION"})
jn3 = jn2.merge(line_item_ds, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
jn4 = jn3.merge(supplier_ds, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
jn5 = jn4.merge(n1, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
df2 = jn5.rename(columns={"N_NAME": "SUPP_NATION"})

total = ps.concat([df1, df2])

total = total[(total["L_SHIPDATE"] >= var3) & (total["L_SHIPDATE"] <= var4)]
total["VOLUME"] = total["L_EXTENDEDPRICE"] * (1.0 - total["L_DISCOUNT"])
total["L_YEAR"] = total["L_SHIPDATE"].dt.year

gb = total.groupby(["SUPP_NATION", "CUST_NATION", "L_YEAR"], as_index=False)
agg = gb.agg(REVENUE=ps.NamedAgg(column="VOLUME", aggfunc="sum"))

result_df = agg.sort_values(by=["SUPP_NATION", "CUST_NATION", "L_YEAR"])
print(result_df)
