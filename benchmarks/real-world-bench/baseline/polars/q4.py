import polars as pl
from datetime import datetime as dt

summary_path = "/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/h-arc/data/summary_data.csv"
data_path = "/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/h-arc/data/data.csv"

df_summary = pl.read_csv(summary_path)
df_all = pl.read_csv(data_path)

df_all = df_all.with_columns(pl.col("time").cast(pl.Datetime))

columns = [
    "exp_name",
    "hashed_id",
    "joint_id_task",
    "task_name",
    "task_number",
    "task_type",
    "attempt_number",
    "action",
    "action_id",
    "solved",
    "time",
    "test_input_grid",
    "test_output_grid",
]
df_all = df_all.select(columns)

df_by_participant = df_summary.group_by("hashed_id").agg(
    pl.max("task_number").alias("tasks_completed"),
    pl.min("task_number").alias("first_task"),
    pl.first("task_type"),
    pl.first("exp_name"),
)

five = df_by_participant.filter(
    (pl.col("task_type") == "training")
    & ~(pl.col("exp_name").is_in(["expv0", "expv1"]))
)
ten = df_by_participant.filter(
    (pl.col("task_type") == "training") & (pl.col("exp_name").is_in(["expv0", "expv1"]))
)
print("Number of participants given 5 tasks on training set: ", len(five))
print("Number of participants given 10 tasks on training set: ", len(ten))

num_copy_allowed = len(
    df_all.group_by("hashed_id")
    .agg(pl.max("time").alias("last_time"), pl.first("task_type"))
    .filter((pl.col("last_time") < dt(2023, 12, 1, 15, 43, 10)))
)
total = len(df_summary["hashed_id"].unique())
print(
    f"Number of participants not prevented from submitting the same grid after an incorrect attempt: {num_copy_allowed}/{total}\n"
)


test_outputs = (
    df_summary.filter(~pl.col("solved"))
    .group_by("joint_id_task")
    .agg(pl.col("test_output_grid"), pl.len())
)
total = test_outputs.select(pl.sum("len")).item()

test_outputs = test_outputs.with_columns(
    pl.col("test_output_grid").list.n_unique().alias("unique_count")
)
num_copied = (
    test_outputs.select((pl.col("len") - pl.col("unique_count")).alias("num_copies"))
    .select(pl.sum("num_copies"))
    .item()
)
print(
    f"Proportion of incorrect submissions that were copies of previous submissions outputs: {num_copied/total:.2f}\n"
)

print(df_summary.filter(pl.col("task_type") == "evaluation").select(
    pl.col(["joint_id_task", "task_name", "attempt_number", "solved"])
    .top_k_by("attempt_number", k=1)
    .over("joint_id_task", mapping_strategy="explode")
).group_by("task_name").agg(pl.sum("solved") / pl.len(), pl.len().alias("count")).sort(
    ["solved", "count"], descending=[False, True]
).head(
    10
))
