import modin.pandas as pd

lineitem = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')
supplier = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')

lineitem_filtered = lineitem[
        (lineitem["L_SHIPDATE"] >= "1996-01-01")
        & (
            lineitem["L_SHIPDATE"]
            < "1996-04-01"
        )
]
lineitem_filtered["REVENUE_PARTS"] = lineitem_filtered["L_EXTENDEDPRICE"] * (
    1.0 - lineitem_filtered["L_DISCOUNT"]
)
lineitem_filtered = lineitem_filtered.loc[:, ["L_SUPPKEY", "REVENUE_PARTS"]]
revenue_table = (
    lineitem_filtered.groupby("L_SUPPKEY", as_index=False, sort=False)
    .agg(TOTAL_REVENUE=pd.NamedAgg(column="REVENUE_PARTS", aggfunc="sum"))
    .rename(columns={"L_SUPPKEY": "SUPPLIER_NO"})
)
max_revenue = revenue_table["TOTAL_REVENUE"].max()
revenue_table = revenue_table[revenue_table["TOTAL_REVENUE"] == max_revenue]
supplier_filtered = supplier.loc[:, ["S_SUPPKEY", "S_NAME", "S_ADDRESS", "S_PHONE"]]
total = supplier_filtered.merge(
    revenue_table, left_on="S_SUPPKEY", right_on="SUPPLIER_NO", how="inner"
)
total = total.loc[
    :, ["S_SUPPKEY", "S_NAME", "S_ADDRESS", "S_PHONE", "TOTAL_REVENUE"]
]
print(total)
