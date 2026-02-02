import modin.pandas as pd

line_item_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

jn = line_item_ds.merge(orders_ds, left_on="L_ORDERKEY", right_on="O_ORDERKEY")

jn = jn[(jn["O_ORDERDATE"] >= "1993-07-01") & (jn["O_ORDERDATE"] < "1993-10-01")]
jn = jn[jn["L_COMMITDATE"] < jn["L_RECEIPTDATE"]]

jn = jn.drop_duplicates(subset=["O_ORDERPRIORITY", "L_ORDERKEY"])

gb = jn.groupby("O_ORDERPRIORITY", as_index=False)
agg = gb.agg(ORDER_COUNT=pd.NamedAgg(column="O_ORDERKEY", aggfunc="count"))

result_df = agg.sort_values(["O_ORDERPRIORITY"])

print(result_df)
