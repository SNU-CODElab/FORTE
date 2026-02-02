import pyspark.pandas as ps
from pyspark.sql import SparkSession
spark = (
    SparkSession.builder
    .master("local[16]")
    .config("spark.sql.ansi.enabled", "false")
    .config("spark.log.level", "OFF")
    .config("spark.sql.codegen.cache.maxEntries", "0")
    .config("spark.driver.memory", "240g")
    .config("spark.executor.memory", "240g")
    .getOrCreate()
)

region_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/region.csv')
nation_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/nation.csv')
supplier_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/supplier.csv')
part_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/part.csv')
part_supp_ds = ps.read_csv(f'{DATA_ROOT}/PDS-H_S{SCALE}/partsupp.csv')

jn = (
    part_ds.merge(part_supp_ds, left_on="P_PARTKEY", right_on="PS_PARTKEY")
    .merge(supplier_ds, left_on="PS_SUPPKEY", right_on="S_SUPPKEY")
    .merge(nation_ds, left_on="S_NATIONKEY", right_on="N_NATIONKEY")
    .merge(region_ds, left_on="N_REGIONKEY", right_on="R_REGIONKEY")
)

jn = jn[jn["P_SIZE"] == 15]
jn = jn[jn["P_TYPE"].str.endswith("BRASS")]
jn = jn[jn["R_NAME"] == "EUROPE"]

gb = jn.groupby("P_PARTKEY", as_index=False)
agg = gb["PS_SUPPLYCOST"].min()
jn2 = agg.merge(jn, on=["P_PARTKEY", "PS_SUPPLYCOST"])

sel = jn2.loc[
    :,
    [
        "S_ACCTBAL",
        "S_NAME",
        "N_NAME",
        "P_PARTKEY",
        "P_MFGR",
        "S_ADDRESS",
        "S_PHONE",
        "S_COMMENT",
    ],
]

sort = sel.sort_values(
    by=["S_ACCTBAL", "N_NAME", "S_NAME", "P_PARTKEY"],
    ascending=[False, True, True, True],
)
result_df = sort.head(100)

print(result_df)
