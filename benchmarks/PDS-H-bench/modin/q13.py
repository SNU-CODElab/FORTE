import modin.pandas as pd

customer = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',parse_dates=True)
orders = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',parse_dates=True)

customer_filtered = customer.loc[:, ["C_CUSTKEY"]]
orders_filtered = orders[
    ~orders["O_COMMENT"].str.contains(r"special[\S|\s]*requests")
]
orders_filtered = orders_filtered.loc[:, ["O_ORDERKEY", "O_CUSTKEY"]]
c_o_merged = customer_filtered.merge(
    orders_filtered, left_on="C_CUSTKEY", right_on="O_CUSTKEY", how="left"
)
c_o_merged = c_o_merged.loc[:, ["C_CUSTKEY", "O_ORDERKEY"]]
count_df = c_o_merged.groupby(["C_CUSTKEY"], as_index=False, sort=False).agg(
    C_COUNT=pd.NamedAgg(column="O_ORDERKEY", aggfunc="count")
)
total = count_df.groupby(["C_COUNT"], as_index=False, sort=False).size()
total.columns = ["C_COUNT", "CUSTDIST"]
total = total.sort_values(by=["CUSTDIST", "C_COUNT"], ascending=[False, False])
print(total)
