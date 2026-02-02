import modin.pandas as pd

customer_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
line_item_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

var1 = "BUILDING"
var2 = "1995-03-15"

fcustomer = customer_ds[customer_ds["C_MKTSEGMENT"] == var1]

jn1 = fcustomer.merge(orders_ds, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
jn2 = jn1.merge(line_item_ds, left_on="O_ORDERKEY", right_on="L_ORDERKEY")

jn2 = jn2[jn2["O_ORDERDATE"] < var2]
jn2 = jn2[jn2["L_SHIPDATE"] > var2]
jn2["REVENUE"] = jn2.L_EXTENDEDPRICE * (1 - jn2.L_DISCOUNT)

gb = jn2.groupby(
    ["O_ORDERKEY", "O_ORDERDATE", "O_SHIPPRIORITY"], as_index=False
)
agg = gb["REVENUE"].sum()

sel = agg.loc[:, ["O_ORDERKEY", "REVENUE", "O_ORDERDATE", "O_SHIPPRIORITY"]]
sel = sel.rename(columns={"O_ORDERKEY": "L_ORDERKEY"})

sorted = sel.sort_values(by=["REVENUE", "O_ORDERDATE"], ascending=[False, True])
result_df = sorted.head(10)

print(result_df)
