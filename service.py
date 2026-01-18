import typing as t
import pandas as pd
import bentoml
import warnings

# suppress noise
warnings.filterwarnings("ignore", category=UserWarning)

@bentoml.service()
class SalesForecastService:
    def __init__(self):
        # load the sklearn model saved by pipeline
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = bentoml.sklearn.load_model("sales_forecaster:latest")
            print("Sales regressor model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    @bentoml.api
    def predict(self, features: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
        """
        Accepts a dict with feature names as keys (top-level JSON).
        Returns a numeric prediction 'y_pred'.
        """
        df = pd.DataFrame([features])
        y_pred = float(self.model.predict(df)[0])

        # Optionally provide model's feature expectation
        response = {"y_pred": y_pred}
        if hasattr(self.model, "named_steps"):
            # expose the columns post-preprocessing if available
            pre = self.model.named_steps.get("preprocess")
            if pre is not None and hasattr(pre, "get_feature_names_out"):
                response["model_expected_features"] = pre.get_feature_names_out().tolist()

        return response

    @bentoml.api
    def health(self) -> dict:
        return {"status": "ok", "model_loaded": True}
