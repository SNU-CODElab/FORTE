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
orders = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

customer_filtered = customer.loc[:, ["C_ACCTBAL", "C_CUSTKEY"]]
customer_filtered["CNTRYCODE"] = customer["C_PHONE"].str.slice(0, 2)
customer_filtered = customer_filtered[
    (customer["C_ACCTBAL"] > 0.00)
    & customer_filtered["CNTRYCODE"].isin(
        ["13", "31", "23", "29", "30", "18", "17"]
    )
]
avg_value = customer_filtered["C_ACCTBAL"].mean()
customer_filtered = customer_filtered[customer_filtered["C_ACCTBAL"] > avg_value]

orders_filtered = orders.loc[:, ["O_CUSTKEY"]].drop_duplicates()
customer_keys = customer_filtered.loc[:, ["C_CUSTKEY"]].drop_duplicates()
customer_selected = customer_keys.merge(
    orders_filtered, left_on="C_CUSTKEY", right_on="O_CUSTKEY", how="left"
)
customer_selected = customer_selected[customer_selected["O_CUSTKEY"].isna()]
customer_selected = customer_selected.loc[:, ["C_CUSTKEY"]]
customer_selected = customer_selected.merge(
    customer_filtered, on="C_CUSTKEY", how="inner"
)
customer_selected = customer_selected.loc[:, ["CNTRYCODE", "C_ACCTBAL"]]
agg1 = customer_selected.groupby(["CNTRYCODE"]).size().reset_index(name="NUMCUST")

agg2 = customer_selected.groupby(["CNTRYCODE"]).agg(
    TOTACCTBAL=ps.NamedAgg(column="C_ACCTBAL", aggfunc="sum")
).reset_index()
total = agg1.merge(agg2, on="CNTRYCODE", how="inner")
total = total.sort_values(by=["CNTRYCODE"], ascending=[True])
print(total)
