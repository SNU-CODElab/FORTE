from datetime import date
import polars as pl

nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)    

n1 = nation.filter(pl.col("N_NAME") == "FRANCE")
n2 = nation.filter(pl.col("N_NAME") == "GERMANY")

q1 = (
    customer.join(n1, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
    .join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
    .rename({"N_NAME": "CUST_NATION"})
    .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .join(supplier, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
    .join(n2, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .rename({"N_NAME": "SUPP_NATION"})
)

q2 = (
    customer.join(n2, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
    .join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
    .rename({"N_NAME": "CUST_NATION"})
    .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
    .join(supplier, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
    .join(n1, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .rename({"N_NAME": "SUPP_NATION"})
)

q_final = (
    pl.concat([q1, q2])
    .filter(pl.col("L_SHIPDATE").is_between(date(1995, 1, 1), date(1996, 12, 31)))
    .with_columns(
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))).alias("VOLUME"),
        pl.col("L_SHIPDATE").dt.year().alias("L_YEAR"),
    )
    .group_by("SUPP_NATION", "CUST_NATION", "L_YEAR")
    .agg(pl.sum("VOLUME").alias("REVENUE"))
    .sort(by=["SUPP_NATION", "CUST_NATION", "L_YEAR"])
)
print(q_final)
