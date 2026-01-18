import bentoml
import mlflow
import pandas as pd
from zenml.pipelines import pipeline
from zenml.steps import step
from zenml.client import Client
from pydantic import BaseModel
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


class TrainerConfig(BaseModel):
    """Trainer parameters"""
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    n_estimators: int = 100
    max_depth: int | None = None


# --- Steps ---
@step
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv("data/Walmart_Sales.csv")

    # --- Parse Date into numeric features ---
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Drop rows with invalid dates
    df = df.dropna(subset=["Date"])

    # Extract date parts
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)

    # Drop original Date column
    df = df.drop(columns=["Date"])

    # --- Encode categorical features ---
    if "IsHoliday" in df.columns:
        df["IsHoliday"] = df["IsHoliday"].astype(int)

    if "Store" in df.columns:
        df["Store"] = pd.to_numeric(df["Store"], errors="coerce")

    if "Dept" in df.columns:
        df["Dept"] = pd.to_numeric(df["Dept"], errors="coerce")

    # Drop rows with missing numeric/categorical values
    df = df.dropna()

    return df



@step
def cross_validate_dataset(config: TrainerConfig, data: pd.DataFrame) -> dict:
    X = data.drop("Weekly_Sales", axis=1)
    y = data["Weekly_Sales"]

    model = RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        random_state=config.random_state,
    )

    with mlflow.start_run(nested=True):
        scores = cross_val_score(model, X, y, cv=config.cv_folds, scoring="neg_mean_squared_error")
        mlflow.log_metric("cv_mean_mse", scores.mean())
        return {"cv_mean_mse": scores.mean(), "cv_scores": scores.tolist()}


@step
def train_model(config: TrainerConfig, data: pd.DataFrame) -> RandomForestRegressor:
    X = data.drop("Weekly_Sales", axis=1)
    y = data["Weekly_Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )

    model = RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        random_state=config.random_state,
    )
    model.fit(X_train, y_train)

    with mlflow.start_run(nested=True):
        mlflow.log_param("test_size", config.test_size)
        mlflow.log_param("random_state", config.random_state)
        mlflow.log_param("n_estimators", config.n_estimators)
        mlflow.log_param("max_depth", config.max_depth)

    return model


@step
def test_model_performance(model: RandomForestRegressor, data: pd.DataFrame) -> dict:
    X = data.drop("Weekly_Sales", axis=1)
    y = data["Weekly_Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    with mlflow.start_run(nested=True):
        mlflow.log_metric("test_mse", mse)
        mlflow.log_metric("test_r2", r2)

    return {"mse": mse, "r2": r2}


@step
def save_model(cv_results: dict, test_results: dict, model: RandomForestRegressor) -> None:
    metadata = {
        "mse": test_results["mse"],
        "r2": test_results["r2"],
        "cv_stats": cv_results,
    }

    model_name = "sales_forecaster"
    bentoml.sklearn.save_model(
        model_name,
        model,   # sklearn regressor
        metadata=metadata,
    )


# --- Pipeline ---
@pipeline(enable_cache=False)
def sales_regression_pipeline(config: TrainerConfig) -> None:
    """
    Sales Forecasting Pipeline
    """
    data = load_dataset()
    cv_results = cross_validate_dataset(config=config, data=data)
    model = train_model(config=config, data=data)
    test_results = test_model_performance(model=model, data=data)
    save_model(cv_results=cv_results, test_results=test_results, model=model)


if __name__ == "__main__":
    configs = [
        {"test_size": 0.2, "random_state": 42, "cv_folds": 5, "n_estimators": 200, "max_depth": None},
        {"test_size": 0.25, "random_state": 1, "cv_folds": 3, "n_estimators": 300, "max_depth": 10},
    ]

    for i, config_dict in enumerate(configs):
        print(f"Running Sales Regression Pipeline {i+1} with config: {config_dict}")
        with mlflow.start_run(run_name=f"sales_pipeline_run_{i+1}"):
            config = TrainerConfig(**config_dict)
            mlflow.log_params(config_dict)
            pipeline_run = sales_regression_pipeline(config=config)

    # Show MLflow tracking info
    client = Client()
    stack = client.active_stack
    if stack.experiment_tracker:
        print(
            f"\nTo inspect experiment runs, start MLflow UI with:\n"
            f"    mlflow ui --backend-store-uri {stack.experiment_tracker.get_tracking_uri()}\n"
        )
    else:
        print("\nNo MLflow experiment tracker configured in the active ZenML stack.\n")
