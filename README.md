# ZenML Regression - Walmart Sales Forecasting

A production-ready machine learning project for sales forecasting using Walmart sales data. Built with ZenML for ML orchestration, scikit-learn for modeling, and MLflow for experiment tracking.

## 📋 Overview

This project implements an end-to-end ML pipeline for predicting weekly sales using historical Walmart sales data. The pipeline includes data loading, feature engineering, model training, cross-validation, and model serving capabilities.

## 🎯 Key Features

- **ZenML Orchestration**: Reproducible and scalable ML workflows with built-in caching and step management
- **Advanced Feature Engineering**: Automatic date feature extraction and categorical encoding
- **MLOps Integration**: 
  - MLflow for experiment tracking and model registry
  - BentoML for model serving
  - Cross-validation and rigorous model evaluation
- **Jupyter Support**: Interactive notebooks for exploration and analysis
- **Visualization**: Matplotlib and Seaborn for data insights
- **Scikit-learn Models**: Random Forest Regressor with configurable hyperparameters

## 🚀 Quick Start

### Prerequisites
- Python 3.13+
- pip or conda package manager

### Installation

1. Clone or navigate to the project directory:
```bash
cd zenml_regression
```

2. Install dependencies:
```bash
pip install -r requirements.txt
# or
uv add -r requirements.txt
# or 
uv sync
```

3. Initialize ZenML:
```bash
zenml init
```

4. (Optional) Start MLflow UI to track experiments:
```bash
mlflow ui --backend-store-uri ./mlruns
```

### Running the Pipeline

Execute the main regression pipeline:
```bash
python pipeline.py
```

This will:
- Load and preprocess Walmart sales data
- Perform cross-validation with configurable folds
- Train a Random Forest model
- Evaluate model performance (MSE and R²)
- Save the trained model to BentoML registry
- Log all metrics to MLflow

## 📁 Project Structure

```
zenml_regression/
├── data/                      # Datasets
│   └── Walmart_Sales.csv      # Input sales data
├── mlruns/                    # MLflow experiment tracking
├── pipeline.py                # Main ZenML pipeline with steps
├── train.py                   # Training utilities and functions
├── model.py                   # SalesRegressor model class and feature engineering
├── service.py                 # Model serving utilities
├── main.py                    # Entry point
├── test_client.py             # Testing utilities
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Project configuration
└── README.md                  # This file
```

## 🔧 Configuration

The pipeline uses a `TrainerConfig` class to manage hyperparameters:

```python
class TrainerConfig:
    test_size: float = 0.2          # Train/test split ratio
    random_state: int = 42          # Reproducibility seed
    cv_folds: int = 5               # Cross-validation folds
    n_estimators: int = 100         # Random Forest trees
    max_depth: Optional[int] = None # Maximum tree depth
```

Run multiple configurations:
```python
configs = [
    {"test_size": 0.2, "random_state": 42, "cv_folds": 5, "n_estimators": 200, "max_depth": None},
    {"test_size": 0.25, "random_state": 1, "cv_folds": 3, "n_estimators": 300, "max_depth": 10},
]
```

## 📊 Pipeline Steps

1. **load_dataset()**: Loads CSV data, parses dates, extracts temporal features, and encodes categorical variables
2. **cross_validate_dataset()**: Performs k-fold cross-validation to assess model generalization
3. **train_model()**: Trains Random Forest model on training data
4. **test_model_performance()**: Evaluates model on test set, computes MSE and R² metrics
5. **save_model()**: Persists trained model and metadata to BentoML registry

## 📈 Key Metrics

- **MSE (Mean Squared Error)**: Measures average prediction error magnitude
- **R² Score**: Indicates model's variance explanation (0-1 scale)
- **Cross-Validation MAE**: Average error across validation folds

## 🛠️ Dependencies

Main packages:
- `zenml[server]` - ML pipeline orchestration
- `scikit-learn` - Machine learning algorithms
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `mlflow` - Experiment tracking
- `bentoml` - Model serving
- `jupyter` - Interactive notebooks
- `matplotlib` & `seaborn` - Data visualization

See [requirements.txt](requirements.txt) for full list and versions.

## 📝 Usage Examples

### Basic Pipeline Run
```bash
python pipeline.py
```

### View MLflow Experiments
```bash
mlflow ui --backend-store-uri ./mlruns
```
Then open `http://localhost:5000` in your browser.

### Training Custom Model
```python
from train import train, test_model
import pandas as pd

df = pd.read_csv("data/Walmart_Sales.csv")
model = train(df, n_estimators=500, max_depth=15)
results = test_model(model, df)
print(results)
```

## 🔍 Troubleshooting

**Issue**: Pipeline fails with "No active ZenML stack"
- **Solution**: Run `zenml init` and select a local stack

**Issue**: MLflow UI not starting
- **Solution**: Ensure `mlruns` directory exists and has proper permissions

**Issue**: Data loading errors
- **Solution**: Verify `data/Walmart_Sales.csv` exists and has required columns (Weekly_Sales, Date, etc.)

## 📚 Additional Resources

- [ZenML Documentation](https://docs.zenml.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [BentoML Documentation](https://docs.bentoml.com/)
