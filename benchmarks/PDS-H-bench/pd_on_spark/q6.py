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

line_item_ds["L_SHIPDATE"] = ps.to_datetime(line_item_ds["L_SHIPDATE"], format='%Y-%m-%d')

var1 = pd.Timestamp("1994-01-01")
var2 = pd.Timestamp("1995-01-01")
var3 = 0.05
var4 = 0.07
var5 = 24    
filt = line_item_ds[
    (line_item_ds["L_SHIPDATE"] >= var1) & (line_item_ds["L_SHIPDATE"] < var2)
]
filt = filt[(filt["L_DISCOUNT"] >= var3) & (filt["L_DISCOUNT"] <= var4)]
filt = filt[filt["L_QUANTITY"] < var5]    
result_value = (filt["L_EXTENDEDPRICE"] * filt["L_DISCOUNT"]).sum()
result_df = ps.DataFrame({"revenue": [result_value]})
print(result_df)
