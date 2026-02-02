import polars

df0 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc0_2gb.csv")
df1 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc1_2gb.csv")
df2 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc2_2gb.csv")
df4 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc4_2gb.csv")
df8 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc8_2gb.csv")
df16 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc16_2gb.csv")
df32 = polars.read_csv("/data/yoonhochoi/rw_data_analysis/polars/py_cloned_repos/w2v2-batch-size/plot/ssl_grad_var/acc32_2gb.csv")

df0 = df0.with_columns(
    polars.col("accumulation").map_elements(lambda _: 0)
)

df = polars.concat(
    [
        df0,
        df1,
        df2,
        df4,
        df8,
        df16,
        df32,
    ]
)

mapping_dict = {
    0: "87.5 sec",
    1: "150 sec", 
    2: "5 min",
    4: "10 min",
    8: "20 min",
    16: "40 min",
    32: "80 min",
}

df = df.with_columns(
    polars.col("accumulation").cast(str).replace(mapping_dict).alias("batch_size")
)