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
part = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv')

left = lineitem.loc[:, ["L_PARTKEY", "L_QUANTITY", "L_EXTENDEDPRICE"]]
right = part[((part["P_BRAND"] == "Brand#23") & (part["P_CONTAINER"] == "MED BOX"))]
right = right.loc[:, ["P_PARTKEY"]]
line_part_merge = left.merge(
    right, left_on="L_PARTKEY", right_on="P_PARTKEY", how="inner"
)
line_part_merge = line_part_merge.loc[
    :, ["L_QUANTITY", "L_EXTENDEDPRICE", "P_PARTKEY"]
]
lineitem_filtered = lineitem.loc[:, ["L_PARTKEY", "L_QUANTITY"]]
lineitem_avg = lineitem_filtered.groupby(
    ["L_PARTKEY"], as_index=False
).agg(avg=ps.NamedAgg(column="L_QUANTITY", aggfunc="mean"))
lineitem_avg["avg"] = 0.2 * lineitem_avg["avg"]
lineitem_avg = lineitem_avg.loc[:, ["L_PARTKEY", "avg"]]
total = line_part_merge.merge(
    lineitem_avg, left_on="P_PARTKEY", right_on="L_PARTKEY", how="inner"
)
total = total[total["L_QUANTITY"] < total["avg"]]
total = ps.DataFrame({"avg_yearly": [total["L_EXTENDEDPRICE"].sum() / 7.0]})
print(total)
