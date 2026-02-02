import os 
import polars as pl 
pl.Config.with_columns_kwargs = True

DATA_DIR = "/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/nyc-properties-knowledge-graph/data/"
INPUT_TAX_DATA_CSV = os.path.join(DATA_DIR, "tax.csv")
INPUT_DEED_DATA_CSV = os.path.join(DATA_DIR, "deed.csv")
INPUT_PERMIT_DATA_CSV = os.path.join(DATA_DIR, "permit.csv")

PERMIT_COLUMNS = [
    'BOROUGH', 
    'House #', 
    'Street Name', 
    'Zip Code',
    'Job #',
    'Block', 
    'Lot', 
    'Issuance Date', 
    "Owner's Business Type", 
    "Owner's Business Name", 
    "Owner's First Name", 
    "Owner's Last Name", 
    "Owner's House #", 
    "Owner's House Street Name", 
    "Owner's House City", 
    "Owner's House State", 
    "Owner's House Zip Code"
]

FINAL_SMALL_TAX_DATA_CSV = os.path.join(DATA_DIR, "tax_small_final.csv")
FINAL_SMALL_DEED_DATA_CSV = os.path.join(DATA_DIR, "deed_small_final.csv")
FINAL_SMALL_PERMIT_DATA_CSV = os.path.join(DATA_DIR, "permit_small_final.csv")

FINAL_LARGE_TAX_DATA_CSV = os.path.join(DATA_DIR, "tax_final.csv")
FINAL_LARGE_DEED_DATA_CSV = os.path.join(DATA_DIR, "deed_final.csv")
FINAL_LARGE_PERMIT_DATA_CSV = os.path.join(DATA_DIR, "permit_final.csv")

tax_small = (pl
    .scan_csv(INPUT_TAX_DATA_CSV, ignore_errors=True)
    .filter(pl.col("ZIP_CODE").is_in([10001, 10016, 10118]))
    .with_columns(
        BORO = pl.col("BORO").cast(str), 
        BLOCK = pl.col("BLOCK").cast(str).str.zfill(5),
        LOT = pl.col("LOT").cast(str).str.zfill(4),
    )
    .filter(pl.col("HOUSENUM_LO").is_not_null())
    .filter(pl.col("HOUSENUM_HI").is_not_null())
    .with_columns(
        pl.when(
            pl.col("APTNO").is_null()).then(pl.lit("")).otherwise(pl.col("APTNO")).alias("APTNO")
    )  
    .with_columns(
        BBL = pl.col("BORO") + pl.col("BLOCK") + pl.col("LOT"), 
        ADDRESS = pl.col("HOUSENUM_LO").cast(str) + " " + pl.col("STREET_NAME") + " " + pl.col("APTNO") + " NYC NY " + pl.col("ZIP_CODE").cast(str))
    .select([
        pl.col("BBL").alias("bbl"), 
        pl.col("OWNER").alias("tax_owner_name"),
        pl.col("ADDRESS").alias("tax_property_address")
     ] 
    )
)
print(tax_small.collect())

deed_small = (pl
           .scan_csv(INPUT_DEED_DATA_CSV, ignore_errors=True)
           .unique()
           .filter(pl.col("ZIP").is_in([10001, 10016, 10118]))
           .with_columns(
               BOROUGH = pl.col("BOROUGH").cast(str),
               BLOCK = pl.col("BLOCK").cast(str).str.zfill(5),
               LOT = pl.col("LOT").cast(str).str.zfill(4),
           )
           .with_columns(
               pl.when(pl.col("ADDRESS 2").is_null()).then(pl.lit(" ")).otherwise(pl.col("ADDRESS 2")).alias("ADDRESS 2") 
           )
           .with_columns(
               BBL = pl.col("BOROUGH") + pl.col("BLOCK") + pl.col("LOT"), 
               OWNER_ADDRESS = pl.col("ADDRESS 1") + " " + pl.col("ADDRESS 2") + pl.col("CITY") + " " + pl.col("STATE") + " " + pl.col("ZIP").cast(str),
           )
           .select([
               pl.col("BBL").alias("bbl"), 
               pl.col("DOCUMENT ID").alias("deed_id"), 
               pl.col("DOC. DATE").alias("deed_date"),
               pl.col("NAME").alias("deed_owner_name"),
               pl.col("OWNER_ADDRESS").alias("deed_owner_address")
            ]
        )
)

print(deed_small.collect())

permit_small = (pl
           .scan_csv(INPUT_PERMIT_DATA_CSV, ignore_errors=True)
           .unique()
           .filter(pl.col("Owner's House Zip Code").is_in([10001, 10016, 10118]))
           .with_columns(
               BOROUGH = pl.col("BOROUGH").cast(str),
               Block = pl.col("Block").cast(str).str.zfill(5),
               Lot = pl.col("Lot").cast(str).str.zfill(4),
           )
           .with_columns(
               BBL = pl.lit("1") + pl.col("Block") + pl.col("Lot"),
               OWNER_FULL_NAME = pl.col("Owner's First Name") + " " + pl.col("Owner's Last Name"), 
               OWNER_ADDRESS = pl.col("Owner's House #") + pl.col("Owner's House Street Name") + pl.col("Owner's House City") + pl.col("Owner's House State") + pl.col("Owner's House Zip Code").cast(str)
           )
).collect()

(pl
.scan_csv(INPUT_PERMIT_DATA_CSV, ignore_errors=True)
.unique()
.filter(pl.col("Owner's House Zip Code").is_in([10001, 10016, 10118]))
.with_columns(
    BOROUGH = pl.col("BOROUGH").cast(str),
    Block = pl.col("Block").cast(str).str.zfill(5),
    Lot = pl.col("Lot").cast(str).str.zfill(4),
).collect())

tax = (
    pl.scan_csv(INPUT_TAX_DATA_CSV, ignore_errors=True)
    .with_columns(
        BORO = pl.col("BORO").cast(str), 
        BLOCK = pl.col("BLOCK").cast(str).str.zfill(5),
        LOT = pl.col("LOT").cast(str).str.zfill(4),
    )
    .filter(pl.col("HOUSENUM_LO").is_not_null())
    .filter(pl.col("HOUSENUM_HI").is_not_null())
    .with_columns(
        pl.when(
            pl.col("APTNO").is_null()).then(pl.lit("")).otherwise(pl.col("APTNO")).alias("APTNO")
    )   
    .with_columns(
        BBL = pl.col("BORO") + pl.col("BLOCK") + pl.col("LOT"), 
        ADDRESS = pl.col("HOUSENUM_LO").cast(str) + " " + pl.col("STREET_NAME") + " " + pl.col("APTNO") + " NYC NY " + pl.col("ZIP_CODE").cast(str)
).collect()) 

deed = (pl
           .scan_csv(INPUT_DEED_DATA_CSV, ignore_errors=True)
           .unique()
           .with_columns(
               pl.when(pl.col("ADDRESS 2").is_null()).then(pl.lit(" ")).otherwise(pl.col("ADDRESS 2")).alias("ADDRESS 2") 
           )
           .with_columns(
               BOROUGH = pl.col("BOROUGH").cast(str),
               BLOCK = pl.col("BLOCK").cast(str).str.zfill(5),
               LOT = pl.col("LOT").cast(str).str.zfill(4),
               OWNER_ADDRESS = pl.col("ADDRESS 1") + " " + pl.col("ADDRESS 2") + pl.col("CITY") + " " + pl.col("STATE") + " " + pl.col("ZIP").cast(str)
           ).collect() 
)
print(tax_small.filter(pl.col("tax_owner_name").str.contains("LLC")).collect())