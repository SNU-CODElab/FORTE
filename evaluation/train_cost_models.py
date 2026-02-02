import argparse
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import pandas as pd
from forte.optimizer.cost_model import CostModelConfig, train_cost_model, save_cost_model


def load_and_prepare_pandas(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "row_returned" in df.columns and "rows_returned" not in df.columns:
        df = df.rename(columns={"row_returned": "rows_returned"})

    keep_cols = ["framework", "api", "num_cols", "num_rows", "rows_returned", "latency"]
    missing = set(keep_cols) - set(df.columns)
    if missing:
        raise ValueError(f"[Pandas] Missing columns in {path}: {missing}")

    df = df[keep_cols]
    return df


def load_and_prepare_other(path: str, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if label == "PandasOnSpark":
        df["num_core"] = 16

    if "row_returned" in df.columns and "rows_returned" not in df.columns:
        df = df.rename(columns={"row_returned": "rows_returned"})

    keep_cols = ["framework", "api", "num_cols", "num_rows", "num_core", "rows_returned", "latency"]
    missing = set(keep_cols) - set(df.columns)
    if missing:
        raise ValueError(f"[{label}] Missing columns in {path}: {missing}")

    df = df[keep_cols]
    return df


def train_and_save(
    df: pd.DataFrame,
    model_path: str,
    label: str,
    settings_cols
) -> None:
    print(f"\n=== Training {label} cost model ===")
    print(f"Rows: {len(df)}")
    print(f"Output: {model_path}")

    cfg = CostModelConfig(
        settings_cols=settings_cols,
        categorical_cols=["api"],
        target_col="latency",
        group_test_size=0.2,
        random_state=42,
        use_rows_returned=True,
    )

    trained, _, _, _, _ = train_cost_model(df, cfg)
    save_cost_model(trained, model_path)
    print(f"[{label}] Saved model to {model_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train per-framework DataFrame latency cost models (Pandas, Modin, Polars, Pandas-on-Spark)."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="./datasets/CostDatasets/",
        help="Directory containing pandas_cost.csv, modin_cost.csv, polars_cost.csv, spark_cost.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../forte/optimizer/",
        help="Directory to save *_cost_model.pkl files",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ---------- 1) Pandas ----------
    pandas_csv = os.path.join(input_dir, "pandas_cost.csv")
    pandas_model_path = os.path.join(output_dir, "pandas_cost_model.pkl")

    pandas_df = load_and_prepare_pandas(pandas_csv)
    pandas_settings_cols = ["framework", "num_cols", "num_rows"]

    train_and_save(
        df=pandas_df,
        model_path=pandas_model_path,
        label="Pandas",
        settings_cols=pandas_settings_cols,
    )

    # ---------- 2) Modin ----------
    modin_csv = os.path.join(input_dir, "modin_cost.csv")
    modin_model_path = os.path.join(output_dir, "modin_cost_model.pkl")

    modin_df = load_and_prepare_other(modin_csv, label="Modin")
    modin_settings_cols = ["framework", "num_cols", "num_rows", "num_core"]

    train_and_save(
        df=modin_df,
        model_path=modin_model_path,
        label="Modin",
        settings_cols=modin_settings_cols,
    )

    # ---------- 3) Polars ----------
    polars_csv = os.path.join(input_dir, "polars_cost.csv")
    polars_model_path = os.path.join(output_dir, "polars_cost_model.pkl")

    polars_df = load_and_prepare_other(polars_csv, label="Polars")
    polars_settings_cols = ["framework", "num_cols", "num_rows", "num_core"]

    train_and_save(
        df=polars_df,
        model_path=polars_model_path,
        label="Polars",
        settings_cols=polars_settings_cols,
    )

    # ---------- 4) Pandas-on-Spark ----------
    spark_csv = os.path.join(input_dir, "pd_on_spark_cost.csv")
    pd_on_spark_model_path = os.path.join(output_dir, "pd_on_spark_cost_model.pkl")

    spark_df = load_and_prepare_other(spark_csv, label="PandasOnSpark")
    spark_settings_cols = ["framework", "num_cols", "num_rows", "num_core"]

    train_and_save(
        df=spark_df,
        model_path=pd_on_spark_model_path,
        label="PandasOnSpark",
        settings_cols=spark_settings_cols,
    )

    print("\nAll cost models trained and saved.")


if __name__ == "__main__":
    main()