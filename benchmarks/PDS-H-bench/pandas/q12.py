import pandas as pd

lineitem = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
orders = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv')

date1 = "1994-01-01"
date2 = "1995-01-01"
sel = (
    (lineitem.L_RECEIPTDATE < date2)
    & (lineitem.L_COMMITDATE < date2)
    & (lineitem.L_SHIPDATE < date2)
    & (lineitem.L_SHIPDATE < lineitem.L_COMMITDATE)
    & (lineitem.L_COMMITDATE < lineitem.L_RECEIPTDATE)
    & (lineitem.L_RECEIPTDATE >= date1)
    & ((lineitem.L_SHIPMODE == "MAIL") | (lineitem.L_SHIPMODE == "SHIP"))
)
flineitem = lineitem[sel]
jn = flineitem.merge(orders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")

def g1(x):
    return ((x == "1-URGENT") | (x == "2-HIGH")).sum()

def g2(x):
    return ((x != "1-URGENT") & (x != "2-HIGH")).sum()

total = jn.groupby("L_SHIPMODE", as_index=False)["O_ORDERPRIORITY"].agg((g1, g2))
total = total.reset_index()  # reset index to keep consistency with pandas
print(total)
