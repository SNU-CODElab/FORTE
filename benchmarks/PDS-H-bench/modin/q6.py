import modin.pandas as pd

var1 = "1994-01-01"
var2 = "1995-01-01"
var3 = 0.05
var4 = 0.07
var5 = 24
line_item_ds = pd.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv')

filt = line_item_ds[
    (line_item_ds["L_SHIPDATE"] >= var1) & (line_item_ds["L_SHIPDATE"] < var2)
]
filt = filt[(filt["L_DISCOUNT"] >= var3) & (filt["L_DISCOUNT"] <= var4)]
filt = filt[filt["L_QUANTITY"] < var5]
result_value = (filt["L_EXTENDEDPRICE"] * filt["L_DISCOUNT"]).sum()
result_df = pd.DataFrame({"revenue": [result_value]})

print(result_df)
