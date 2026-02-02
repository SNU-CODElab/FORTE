import polars as pl

region = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv',try_parse_dates=True)
nation = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv',try_parse_dates=True)
supplier = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv',try_parse_dates=True)
part = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv',try_parse_dates=True)
partsupp = pl.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv',try_parse_dates=True)

q1 = part.join(partsupp, left_on="P_PARTKEY", right_on="PS_PARTKEY") \
    .join(supplier, left_on="PS_SUPPKEY", right_on="S_SUPPKEY") \
    .join(nation, left_on="S_NATIONKEY", right_on="N_NATIONKEY") \
    .join(region, left_on="N_REGIONKEY", right_on="R_REGIONKEY") \
    .filter(pl.col("P_SIZE") == 15) \
    .filter(pl.col("P_TYPE").str.ends_with("BRASS")) \
    .filter(pl.col("R_NAME") == "EUROPE")

q_final = (
    q1.group_by("P_PARTKEY")
    .agg(pl.min("PS_SUPPLYCOST"))
    .join(q1, on=["P_PARTKEY", "PS_SUPPLYCOST"])
    .select(
        "S_ACCTBAL",
        "S_NAME",
        "N_NAME",
        "P_PARTKEY",
        "P_MFGR",
        "S_ADDRESS",
        "S_PHONE",
        "S_COMMENT",
    )
    .sort(
        by=["S_ACCTBAL", "N_NAME", "S_NAME", "P_PARTKEY"],
        descending=[True, False, False, False],
    )
    .head(100)
)
print(q_final)
