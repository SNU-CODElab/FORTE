import polars as pl

lineitem = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/lineitem.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)

q_final = (
    part.join(lineitem, left_on="P_PARTKEY", right_on="L_PARTKEY")
    .filter(pl.col("L_SHIPMODE").is_in(["AIR", "AIR REG"]))
    .filter(pl.col("L_SHIPINSTRUCT") == "DELIVER IN PERSON")
    .filter(
        (
            (pl.col("P_BRAND") == "Brand#12")
            & pl.col("P_CONTAINER").is_in(
                ["SM CASE", "SM BOX", "SM PACK", "SM PKG"]
            )
            & (pl.col("L_QUANTITY").is_between(1, 11))
            & (pl.col("P_SIZE").is_between(1, 5))
        )
        | (
            (pl.col("P_BRAND") == "Brand#23")
            & pl.col("P_CONTAINER").is_in(
                ["MED BAG", "MED BOX", "MED PKG", "MED PACK"]
            )
            & (pl.col("L_QUANTITY").is_between(10, 20))
            & (pl.col("P_SIZE").is_between(1, 10))
        )
        | (
            (pl.col("P_BRAND") == "Brand#34")
            & pl.col("P_CONTAINER").is_in(
                ["LG CASE", "LG BOX", "LG PACK", "LG PKG"]
            )
            & (pl.col("L_QUANTITY").is_between(20, 30))
            & (pl.col("P_SIZE").is_between(1, 15))
        )
    )
    .select(
        (pl.col("L_EXTENDEDPRICE") * (1 - pl.col("L_DISCOUNT")))
        .sum()
        .round(2)
        .alias("revenue")
    )
)
print(q_final)
