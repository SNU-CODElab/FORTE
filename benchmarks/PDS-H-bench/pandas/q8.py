import pandas as pd

customer_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv')
line_item_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
nation_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
orders_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')
part_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv')
region_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv')
supplier_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

var1 = "BRAZIL"
var2 = "AMERICA"
var3 = "ECONOMY ANODIZED STEEL"
# var4 = date(1995, 1, 1)
# var5 = date(1996, 12, 31)
var4 = pd.Timestamp("1995-01-01")
var5 = pd.Timestamp("1996-12-31")
orders_ds["O_ORDERDATE"] = pd.to_datetime(orders_ds["O_ORDERDATE"], format='%Y-%m-%d')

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

def udf(df: pd.DataFrame) -> float:
    demonimator: float = df["VOLUME"].sum()
    df = df[df["NATION"] == var1]
    numerator: float = df["VOLUME"].sum()
    return round(numerator / demonimator, 2)

gb = jn7.groupby("O_YEAR", as_index=False)
agg = gb.apply(udf, include_groups=False)
agg.columns = ["O_YEAR", "MKT_SHARE"]
result_df = agg.sort_values("O_YEAR")
print(result_df)
