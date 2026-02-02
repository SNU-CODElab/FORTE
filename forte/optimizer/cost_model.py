from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

@dataclass
class CostModelConfig:
    settings_cols: List[str] = None
    categorical_cols: List[str] = None
    target_col: str = "latency"
    group_test_size: float = 0.2
    random_state: int = 42
    use_rows_returned: bool = True

    def __post_init__(self):
        if self.settings_cols is None:
            self.settings_cols = ["framework", "num_cols", "num_rows", "num_core", "selectivity"]
        if self.categorical_cols is None:
            self.categorical_cols = ["api"]

def group_train_test_split(df: pd.DataFrame, cfg: CostModelConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["group_key"] = df[cfg.settings_cols].astype(str).agg("_".join, axis=1)

    splitter = GroupShuffleSplit(
        test_size=cfg.group_test_size,
        n_splits=1,
        random_state=cfg.random_state,
    )
    train_idx, test_idx = next(splitter.split(df, groups=df["group_key"]))

    df_train = df.iloc[train_idx].copy()
    df_test  = df.iloc[test_idx].copy()

    return df_train, df_test

@dataclass
class FeatureSpec:
    feature_cols: List[str]
    categorical_cols: List[str]

def make_design_matrix(
    df: pd.DataFrame,
    cfg: CostModelConfig,
    feature_spec: FeatureSpec | None = None,
    is_train: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, FeatureSpec]:
    df = df.copy()
    if "group_key" in df.columns:
        df = df.drop(columns=["group_key"])

    y = df[cfg.target_col].copy()
    df = df.drop(columns=[cfg.target_col])

    if not cfg.use_rows_returned and "rows_returned" in df.columns:
        df = df.drop(columns=["rows_returned"])

    if "framework" in df.columns:
        df = df.drop(columns=["framework"])

    df = pd.get_dummies(df, columns=cfg.categorical_cols, drop_first=False)

    if is_train:
        feature_spec = FeatureSpec(
            feature_cols=list(df.columns),
            categorical_cols=list(cfg.categorical_cols),
        )
        X = df
    else:
        if feature_spec is None:
            raise ValueError("feature_spec must be provided for inference/test.")
        X = df.reindex(columns=feature_spec.feature_cols, fill_value=0)

    return X, y, feature_spec

@dataclass
class TrainedCostModel:
    model: LinearRegression
    feature_spec: FeatureSpec
    config: CostModelConfig


def train_cost_model(df: pd.DataFrame, cfg: CostModelConfig) -> Tuple[TrainedCostModel, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train = None
    X_test = None
    y_train = None 
    y_test = None
    X_train, y_train, feature_spec = make_design_matrix(df, cfg, is_train=True)
    
    ### For evaluation
    # df_train, df_test = group_train_test_split(df, cfg)
    # X_train, y_train, feature_spec = make_design_matrix(df_train, cfg, is_train=True)
    # X_test,  y_test,  _            = make_design_matrix(df_test,  cfg, feature_spec=feature_spec, is_train=False)
    X_train = X_train.astype("float64")
    model = LinearRegression()
    model.fit(X_train, y_train)

    trained = TrainedCostModel(
        model=model,
        feature_spec=feature_spec,
        config=cfg,
    )

    return trained, X_train, X_test, y_train, y_test


def predict_cost(trained: TrainedCostModel, df_new: pd.DataFrame) -> np.ndarray:
    X_new, _, _ = make_design_matrix(
        df_new,
        trained.config,
        feature_spec=trained.feature_spec,
        is_train=False,
    )
    return trained.model.predict(X_new)


def save_cost_model(trained: TrainedCostModel, path: str) -> None:
    joblib.dump(trained, path)


def load_cost_model(path: str) -> TrainedCostModel:
    return joblib.load(path)


def evaluate_cost_model(trained: TrainedCostModel, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    y_pred = trained.model.predict(X_test)

    y_test_np = y_test.to_numpy()
    y_pred_np = np.array(y_pred)

    result = X_test.copy()
    result["y_test"] = y_test_np
    result["y_pred"] = y_pred_np

    eps = 1e-9
    result["q_error"] = np.maximum(y_test_np, y_pred_np + eps) / np.maximum(np.minimum(y_test_np, y_pred_np + eps), eps)

    avg_q_error    = result["q_error"].mean()
    median_q_error = result["q_error"].median()
    q90_error      = np.percentile(result["q_error"], 90)
    q95_error      = np.percentile(result["q_error"], 95)
    q99_error      = np.percentile(result["q_error"], 99)
    mse            = mean_squared_error(y_test_np, y_pred_np)

    print(f"Average Q-error: {avg_q_error:.6f}")
    print(f"Median  Q-error: {median_q_error:.6f}")
    print(f"90th    Q-error: {q90_error:.6f}")
    print(f"95th    Q-error: {q95_error:.6f}")
    print(f"99th    Q-error: {q99_error:.6f}")
    print(f"Test MSE      : {mse:.6f}")

    return result


def run_lr_experiment(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    cfg = CostModelConfig(
        use_rows_returned=True,
    )
    trained, X_train, X_test, y_train, y_test = train_cost_model(df, cfg)
    _ = evaluate_cost_model(trained, X_test, y_test)

    return X_train, X_test, y_train, y_test
