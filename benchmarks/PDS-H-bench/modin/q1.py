import modin.pandas as pd

line_item_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')

filt = line_item_ds[line_item_ds["L_SHIPDATE"] <= "1998-09-02"]

filt["DISC_PRICE"] = filt.L_EXTENDEDPRICE * (1.0 - filt.L_DISCOUNT)
filt["CHARGE"] = (
    filt.L_EXTENDEDPRICE * (1.0 - filt.L_DISCOUNT) * (1.0 + filt.L_TAX)
)

gb = filt.groupby(["L_RETURNFLAG", "L_LINESTATUS"], as_index=False)

agg = gb.agg(
    sum_qty=pd.NamedAgg(column="L_QUANTITY", aggfunc="sum"),
    sum_base_price=pd.NamedAgg(column="L_EXTENDEDPRICE", aggfunc="sum"),
    sum_disc_price=pd.NamedAgg(column="DISC_PRICE", aggfunc="sum"),
    sum_charge=pd.NamedAgg(column="CHARGE", aggfunc="sum"),
    avg_qty=pd.NamedAgg(column="L_QUANTITY", aggfunc="mean"),
    avg_price=pd.NamedAgg(column="L_EXTENDEDPRICE", aggfunc="mean"),
    avg_disc=pd.NamedAgg(column="L_DISCOUNT", aggfunc="mean"),
    count_order=pd.NamedAgg(column="L_ORDERKEY", aggfunc="size"),
)

result_df = agg.sort_values(["L_RETURNFLAG", "L_LINESTATUS"])
print(result_df)
