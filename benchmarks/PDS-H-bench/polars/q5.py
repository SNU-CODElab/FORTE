from datetime import date
import polars as pl

region= pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)    

q_final = (
    region.join(nation, left_on="R_REGIONKEY", right_on="N_REGIONKEY")
    .join(customer, left_on="N_NATIONKEY", right_on="C_NATIONKEY")
    .join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
    .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .join(
        supplier,
        left_on=["L_SUPPKEY", "N_NATIONKEY"],
        right_on=["S_SUPPKEY", "S_NATIONKEY"],
    )
    .filter(pl.col("R_NAME") == "ASIA")
    .filter(pl.col("O_ORDERDATE").is_between(date(1994, 1, 1), date(1995, 1, 1), closed="left"))
    .with_columns(
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))).alias("revenue")
    )
    .group_by("N_NAME")
    .agg(pl.sum("revenue"))
    .sort(by="revenue", descending=True)
)
print(q_final)
