from datetime import date
import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)
region = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)    

n1 = nation.select("N_NATIONKEY", "N_REGIONKEY")
n2 = nation.select("N_NATIONKEY", "N_NAME")

q_final = (
    part.join(lineitem, left_on="P_PARTKEY", right_on="L_PARTKEY")
    .join(supplier, left_on="L_SUPPKEY", right_on="S_SUPPKEY")
    .join(orders, left_on="L_ORDERKEY", right_on="O_ORDERKEY")
    .join(customer, left_on="O_CUSTKEY", right_on="C_CUSTKEY")
    .join(n1, left_on="C_NATIONKEY", right_on="N_NATIONKEY")
    .join(region, left_on="N_REGIONKEY", right_on="R_REGIONKEY")
    .filter(pl.col("R_NAME") == "AMERICA")
    .join(n2, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .filter(pl.col("O_ORDERDATE").is_between(date(1995, 1, 1), date(1996, 12, 31)))
    .filter(pl.col("P_TYPE") == "ECONOMY ANODIZED STEEL")
    .select(
        pl.col("O_ORDERDATE").dt.year().alias("o_year"),
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))).alias("volume"),
        pl.col("N_NAME").alias("nation"),
    )
    .with_columns(
        pl.when(pl.col("nation") == "BRAZIL")
        .then(pl.col("volume"))
        .otherwise(0)
        .alias("_tmp")
    )
    .group_by("o_year")
    .agg((pl.sum("_tmp") / pl.sum("volume")).round(2).alias("mkt_share"))
    .sort("o_year")
)
print(q_final)
