import polars as pl
import polars.selectors as cs

dataset = pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/fusion/datasets/mlp_2gb.csv")
dataset = dataset.with_columns(pl.col("M").map_elements(lambda x: 1 if x == "M" else 0, float).alias("ys"))
dataset = dataset.select(cs.numeric())
print(dataset)
print(dataset.describe())
