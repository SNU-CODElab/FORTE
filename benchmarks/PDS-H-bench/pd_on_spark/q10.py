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

customer = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
lineitem = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
nation = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
orders = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

osel = (orders.O_ORDERDATE >= "1994-11-01") & (orders.O_ORDERDATE < "1995-02-01")
lsel = lineitem.L_RETURNFLAG == "R"
forders = orders[osel]
flineitem = lineitem[lsel]
jn1 = flineitem.merge(forders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")
jn2 = jn1.merge(customer, left_on="O_CUSTKEY", right_on="C_CUSTKEY")
jn3 = jn2.merge(nation, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
jn3["TMP"] = jn3.L_EXTENDEDPRICE * (1.0 - jn3.L_DISCOUNT)
gb = jn3.groupby(
    [
        "C_CUSTKEY",
        "C_NAME",
        "C_ACCTBAL",
        "C_PHONE",
        "N_NAME",
        "C_ADDRESS",
        "C_COMMENT",
    ],
    as_index=False
)[["TMP"]].sum().reset_index()
total = gb.sort_values("TMP", ascending=False)
total = total.head(20)
print(total)
