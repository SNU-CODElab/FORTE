import pandas as pd
import pyspark.pandas as ps
from pyspark.sql import types as T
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
nation_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
orders_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
part_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv')
region_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv')
supplier_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

var1 = "BRAZIL"
var2 = "AMERICA"
var3 = "ECONOMY ANODIZED STEEL"
var4 = pd.Timestamp("1995-01-01")
var5 = pd.Timestamp("1996-12-31")
orders_ds["O_ORDERDATE"] = ps.to_datetime(orders_ds["O_ORDERDATE"], format='%Y-%m-%d')

n1 = nation_ds.loc[:, ["N_NATIONKEY", "N_REGIONKEY"]]
n2 = nation_ds.loc[:, ["N_NATIONKEY", "N_NAME"]]
    
jn1 = part_ds.merge(line_item_ds, left_on="P_PARTKEY", right_on="L_PARTKEY")
jn2 = jn1.merge(supplier_ds, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
jn3 = jn2.merge(orders_ds, left_on="L_ORDERKEY", right_on="O_ORDERKEY")
jn4 = jn3.merge(customer_ds, left_on="O_CUSTKEY", right_on="C_CUSTKEY")
jn5 = jn4.merge(n1, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
jn6 = jn5.merge(region_ds, left_on="N_REGIONKEY", right_on="R_REGIONKEY")
jn6 = jn6[(jn6["R_NAME"] == var2)]

jn7 = jn6.merge(n2, left_on="S_NATIONKEY", right_on="N_NATIONKEY")

jn7 = jn7[(jn7["O_ORDERDATE"] >= var4) & (jn7["O_ORDERDATE"] <= var5)]
jn7 = jn7[jn7["P_TYPE"] == var3]

jn7["O_YEAR"] = jn7["O_ORDERDATE"].dt.year
jn7["VOLUME"] = jn7["L_EXTENDEDPRICE"] * (1.0 - jn7["L_DISCOUNT"])
jn7 = jn7.rename(columns={"N_NAME": "NATION"})

schema = T.StructType([
    T.StructField("O_YEAR", T.IntegerType(), False),
    T.StructField("MKT_SHARE", T.DoubleType(), True),
])

def mkt_share_udf(pdf: pd.DataFrame) -> pd.DataFrame:
    denom = float(pdf["VOLUME"].sum())
    mkt = float("nan")
    if denom != 0:
        num = float(pdf.loc[pdf["NATION"].eq(var1), "VOLUME"].sum())
        mkt = round(num / denom, 2)
    return pd.DataFrame({"O_YEAR": [int(pdf["O_YEAR"].iloc[0])], "MKT_SHARE": [mkt]})

agg_spark = (
    jn7.to_spark()
    .groupBy("O_YEAR")
    .applyInPandas(mkt_share_udf, schema)
    .orderBy("O_YEAR")
)

result_df = agg_spark.toPandas()

print(result_df)
