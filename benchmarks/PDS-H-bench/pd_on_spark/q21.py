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
nation = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
orders = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
supplier = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

lineitem_filtered = lineitem.loc[
    :, ["L_ORDERKEY", "L_SUPPKEY", "L_RECEIPTDATE", "L_COMMITDATE"]
]

lineitem_orderkeys = (
    lineitem_filtered.loc[:, ["L_ORDERKEY", "L_SUPPKEY"]]
    .groupby("L_ORDERKEY", as_index=False)["L_SUPPKEY"]
    .nunique()
)
lineitem_orderkeys.columns = ["L_ORDERKEY", "nunique_col"]
lineitem_orderkeys = lineitem_orderkeys[lineitem_orderkeys["nunique_col"] > 1]
lineitem_orderkeys = lineitem_orderkeys.loc[:, ["L_ORDERKEY"]]

lineitem_filtered = lineitem_filtered[
    lineitem_filtered["L_RECEIPTDATE"] > lineitem_filtered["L_COMMITDATE"]
]
lineitem_filtered = lineitem_filtered.loc[:, ["L_ORDERKEY", "L_SUPPKEY"]]

lineitem_filtered = lineitem_filtered.merge(
    lineitem_orderkeys, on="L_ORDERKEY", how="inner"
)

lineitem_orderkeys = lineitem_filtered.groupby(
    "L_ORDERKEY", as_index=False
)["L_SUPPKEY"].nunique()
lineitem_orderkeys.columns = ["L_ORDERKEY", "nunique_col"]
lineitem_orderkeys = lineitem_orderkeys[lineitem_orderkeys["nunique_col"] == 1]
lineitem_orderkeys = lineitem_orderkeys.loc[:, ["L_ORDERKEY"]]

lineitem_filtered = lineitem_filtered.merge(
    lineitem_orderkeys, on="L_ORDERKEY", how="inner"
)

orders_filtered = orders.loc[:, ["O_ORDERSTATUS", "O_ORDERKEY"]]
orders_filtered = orders_filtered[orders_filtered["O_ORDERSTATUS"] == "F"]
orders_filtered = orders_filtered.loc[:, ["O_ORDERKEY"]]
total = lineitem_filtered.merge(
    orders_filtered, left_on="L_ORDERKEY", right_on="O_ORDERKEY", how="inner"
)
total = total.loc[:, ["L_SUPPKEY"]]

supplier_filtered = supplier.loc[:, ["S_SUPPKEY", "S_NATIONKEY", "S_NAME"]]
total = total.merge(
    supplier_filtered, left_on="L_SUPPKEY", right_on="S_SUPPKEY", how="inner"
)
total = total.loc[:, ["S_NATIONKEY", "S_NAME"]]
nation_filtered = nation.loc[:, ["N_NAME", "N_NATIONKEY"]]
nation_filtered = nation_filtered[nation_filtered["N_NAME"] == "SAUDI ARABIA"]
total = total.merge(
    nation_filtered, left_on="S_NATIONKEY", right_on="N_NATIONKEY", how="inner"
)
total = total.loc[:, ["S_NAME"]]
total = total.groupby("S_NAME", as_index=False).size().reset_index()
total.columns = ["S_NAME", "NUMWAIT"]
total = total.sort_values(["NUMWAIT", "S_NAME"], ascending=[False, True])
print(total)
