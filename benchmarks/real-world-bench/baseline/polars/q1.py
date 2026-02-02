import polars as pl

training_set = pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/h-arc/data_/ARC_training_tasks.csv")
evaluation_set = pl.read_csv("/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/h-arc/data_/ARC_evaluation_tasks.csv")

def get_min_max(df, example_type):
    result = (
        df.filter(pl.col("example_type") == example_type)
        .group_by("task_name")
        .agg(pl.max("example_number"))
        .select(
            pl.min("example_number").alias("min_examples"),
            pl.max("example_number").alias("max_examples"),
        )
        .row(0)
    )
    return result

train_min, train_max = get_min_max(training_set, "train")
eval_min, eval_max = get_min_max(evaluation_set, "train")

print(f"Training set:\n\tmin examples: {train_min}\n\tmax examples: {train_max}")
print(f"Evaluation set:\n\tmin examples: {eval_min}\n\tmax examples: {eval_max}")

train_min, train_max = get_min_max(training_set, "test")
eval_min, eval_max = get_min_max(evaluation_set, "test")

print(f"Training set:\n\tmin examples: {train_min}\n\tmax examples: {train_max}")
print(f"Evaluation set:\n\tmin examples: {eval_min}\n\tmax examples: {eval_max}")

training_set_no_data_tests = (
    training_set.filter(pl.col("example_type") == "test")
    .group_by("task_name")
    .agg((pl.max("example_number") - 1).alias("missed_examples"))
    .filter(pl.col("missed_examples") > 0)
)
num_missed_training = training_set_no_data_tests.select(
    pl.sum("missed_examples")
).item()
evaluation_set_no_data_tests = (
    evaluation_set.filter(pl.col("example_type") == "test")
    .group_by("task_name")
    .agg((pl.max("example_number") - 1).alias("missed_examples"))
    .filter(pl.col("missed_examples") > 0)
)
num_missed_eval = evaluation_set_no_data_tests.select(pl.sum("missed_examples")).item()

print(
    f"We did not collect data for {num_missed_training} tests over {training_set_no_data_tests.height} tasks in the training set"
)
print(
    f"We did not collect data for {num_missed_eval} tests over {evaluation_set_no_data_tests.height} tasks in the evaluation set"
)

def get_set_tests(dataset):
    filtered_tests = dataset.filter((pl.col("example_type") == "test")).with_columns(
        (pl.col("output_height") * pl.col("output_width")).alias("grid_size")
    )
    num_examples_per_task = (
        dataset.filter(pl.col("example_type") == "train")
        .group_by("task_name")
        .agg(pl.max("example_number").alias("num_examples"))
    )
    filtered_tests = filtered_tests.join(num_examples_per_task, on="task_name")
    return filtered_tests

training_set_tests = get_set_tests(training_set)
training_set_tests = training_set_tests.with_columns(pl.lit("training").alias("set"))
evaluation_set_tests = get_set_tests(evaluation_set)
evaluation_set_tests = evaluation_set_tests.with_columns(
    pl.lit("evaluation").alias("set")
)
dataset = pl.concat([training_set_tests, evaluation_set_tests])
training_set_mean = training_set_tests.select(pl.mean("grid_size")).item()
evaluation_set_mean = evaluation_set_tests.select(pl.mean("grid_size")).item()
training_set_sd = training_set_tests.select(pl.std("grid_size")).item()
evaluation_set_sd = evaluation_set_tests.select(pl.std("grid_size")).item()

training_set_grid_sizes = training_set_tests.select("grid_size").to_numpy().flatten()
evaluation_set_grid_sizes = (
    evaluation_set_tests.select("grid_size").to_numpy().flatten()
)