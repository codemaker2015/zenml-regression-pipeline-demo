from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts date features from a date-like column.
    Automatically finds the first column whose name contains 'date' (case-insensitive),
    parses it, and expands into year/quarter/month/week/day/weekday/is_month_start/end.
    If no date column exists, it's a passthrough that returns the original DF.
    """

    def __init__(self, inferred_date_col: Optional[str] = None):
        self.inferred_date_col = inferred_date_col
        self._col_name: Optional[str] = None
        self._out_cols: List[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        df = self._ensure_df(X)
        if self.inferred_date_col and self.inferred_date_col in df.columns:
            self._col_name = self.inferred_date_col
        else:
            candidates = [c for c in df.columns if "date" in c.lower()]
            self._col_name = candidates[0] if candidates else None

        # prepare output column names (fixed set if we found date col)
        if self._col_name:
            self._out_cols = [
                "year", "quarter", "month", "weekofyear", "day", "weekday",
                "is_month_start", "is_month_end"
            ]
        else:
            self._out_cols = list(df.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_df(X).copy()
        if not self._col_name or self._col_name not in df.columns:
            # nothing to do
            return df

        # parse date
        d = pd.to_datetime(df[self._col_name], errors="coerce")
        feats = pd.DataFrame(
            {
                "year": d.dt.year,
                "quarter": d.dt.quarter,
                "month": d.dt.month,
                "weekofyear": d.dt.isocalendar().week.astype(int),
                "day": d.dt.day,
                "weekday": d.dt.weekday,
                "is_month_start": d.dt.is_month_start.astype(int),
                "is_month_end": d.dt.is_month_end.astype(int),
            },
            index=df.index,
        )
        # drop original date col, concat engineered features
        df = df.drop(columns=[self._col_name])
        return pd.concat([df, feats], axis=1)

    @staticmethod
    def _ensure_df(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)


@dataclass
class TrainResults:
    model: Pipeline
    metrics: dict
    feature_names_: List[str]


class SalesRegressor:
    """
    Sklearn Pipeline:
      - DateFeatureExtractor -> ColumnTransformer(OneHot for categoricals, Scale numerics)
      - RandomForestRegressor
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        random_state: int = 42,
        date_col: Optional[str] = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.date_col = date_col
        self.pipeline_: Optional[Pipeline] = None
        self.feature_names_: List[str] = []

    def _split_columns(self, X: pd.DataFrame) -> Tuple[List[str], List[str]]:
        df = X.copy()
        # infer categorical vs numeric from dtypes
        cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return cat_cols, num_cols

    def build(self, X: pd.DataFrame) -> Pipeline:
        # date features first
        date_feats = DateFeatureExtractor(self.date_col)

        # Fit a temp date extractor to get post-date columns for preprocessor
        X_after_date = date_feats.fit_transform(X)
        cat_cols, num_cols = self._split_columns(X_after_date)

        preproc = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("num", StandardScaler(), num_cols),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

        rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )

        self.pipeline_ = Pipeline(
            steps=[
                ("date", date_feats),
                ("preprocess", preproc),
                ("model", rf),
            ]
        )
        return self.pipeline_

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TrainResults:
        if self.pipeline_ is None:
            self.build(X)
        self.pipeline_.fit(X, y)

        # derive feature names from preprocessor
        date = self.pipeline_.named_steps["date"]
        X_after_date = date.transform(X)
        preproc = self.pipeline_.named_steps["preprocess"]
        if hasattr(preproc, "get_feature_names_out"):
            self.feature_names_ = list(preproc.get_feature_names_out())
        else:
            self.feature_names_ = []

        preds = self.pipeline_.predict(X)
        metrics = {
            "mae": float(mean_absolute_error(y, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y, preds))),
            "r2": float(r2_score(y, preds)),
        }
        return TrainResults(model=self.pipeline_, metrics=metrics, feature_names_=self.feature_names_)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("Model not fitted. Call fit() first or load a fitted model.")
        return self.pipeline_.predict(X)
