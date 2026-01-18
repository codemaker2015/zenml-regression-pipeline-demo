from __future__ import annotations
from typing import Optional, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow

from model import SalesRegressor


def _infer_target_column(df: pd.DataFrame, override: Optional[str] = None) -> str:
    if override and override in df.columns:
        return override
    # common targets in Walmart sales datasets
    for candidate in ["Weekly_Sales", "TotalSales", "Sales", "WeeklySales"]:
        if candidate in df.columns:
            return candidate
    raise ValueError("Target column not found. Please pass a CSV with 'Weekly_Sales' or 'TotalSales'.")


def cross_validate(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    k_folds: int = 5,
) -> Dict:
    y_col = _infer_target_column(df, target_col)
    X = df.drop(columns=[y_col])
    y = df[y_col]

    model = SalesRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    pipeline = model.build(X)

    # Use negative MAE for scoring; convert to positive afterwards
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipeline, X, y, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
    mae_scores = -scores
    cv_stats = {
        "cv_mae_mean": float(mae_scores.mean()),
        "cv_mae_std": float(mae_scores.std()),
        "fold_mae": mae_scores.tolist(),
    }

    # log to MLflow
    mlflow.log_metric("cv_mae_mean", cv_stats["cv_mae_mean"])
    mlflow.log_metric("cv_mae_std", cv_stats["cv_mae_std"])
    return cv_stats


def train(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    random_state: int = 42,
) -> SalesRegressor:
    y_col = _infer_target_column(df, target_col)
    X = df.drop(columns=[y_col])
    y = df[y_col]

    reg = SalesRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    reg.fit(X, y)

    # log train metrics
    mlflow.log_metrics(reg.fit(X, y).metrics)  # ensures metrics in MLflow
    return reg


def test_model(
    model: SalesRegressor,
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict:
    y_col = _infer_target_column(df, target_col)
    X = df.drop(columns=[y_col])
    y = df[y_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # ensure fitted
    if model.pipeline_ is None:
        model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": float(r2_score(y_test, preds)),
    }
    # MLflow
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
    return metrics
