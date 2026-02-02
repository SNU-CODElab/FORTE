from datetime import date
import polars as pl

customer = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/customer.csv',try_parse_dates=True)
lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
orders = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/orders.csv',try_parse_dates=True)    

q_final = (
        customer.filter(pl.col("C_MKTSEGMENT") == "BUILDING")
        .join(orders, left_on="C_CUSTKEY", right_on="O_CUSTKEY")
        .join(lineitem, left_on="O_ORDERKEY", right_on="L_ORDERKEY")
        .filter(pl.col("O_ORDERDATE") < date(1995, 3, 15))
        .filter(pl.col("L_SHIPDATE") > date(1995, 3, 15))
        .with_columns(            
            (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT"))).alias("revenue")
        )
        .group_by("O_ORDERKEY", "O_ORDERDATE", "O_SHIPPRIORITY")
        .agg(pl.sum("revenue"))
        .select(            
            pl.col("O_ORDERKEY").alias("L_ORDERKEY"),
            "revenue",
            "O_ORDERDATE",
            "O_SHIPPRIORITY",
        )
        .sort(by=["revenue", "O_ORDERDATE"], descending=[True, False])
        .head(10)
    )
print(q_final)
