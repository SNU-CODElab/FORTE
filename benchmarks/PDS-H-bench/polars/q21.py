import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)

q1 = (
    lineitem.group_by("L_ORDERKEY")
    .agg(pl.col("L_SUPPKEY").len().alias("N_SUPP_BY_ORDER"))
    .filter(pl.col("N_SUPP_BY_ORDER") > 1)
    .join(
        lineitem.filter(pl.col("L_RECEIPTDATE") > pl.col("L_COMMITDATE")),
        on="L_ORDERKEY",
    )
)

q_final = (
    q1.group_by("L_ORDERKEY")
    .agg(pl.col("L_SUPPKEY").len().alias("N_SUPP_BY_ORDER"))
    .join(q1, on="L_ORDERKEY")
    .join(supplier, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
    .join(nation, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .join(orders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")
    .filter(pl.col("N_SUPP_BY_ORDER") == 1)
    .filter(pl.col("N_NAME") == "SAUDI ARABIA")
    .filter(pl.col("O_ORDERSTATUS") == "F")
    .group_by("S_NAME")
    .agg(pl.len().alias("NUMWAIT"))
    .sort(by=["NUMWAIT", "S_NAME"], descending=[True, False])
    .head(100)
)
print(q_final)
