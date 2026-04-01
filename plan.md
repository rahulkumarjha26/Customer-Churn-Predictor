
---

## 📦 PROJECT 29: End-to-End ML Pipeline with CI/CD

```markdown
# BUILD REQUEST: End-to-End ML Pipeline with CI/CD — "MLPipe"

## ROLE
You are a senior MLOps engineer building a production-quality ML pipeline.
Build the COMPLETE project — every file, every config, fully working.

## PROJECT OVERVIEW
Build an end-to-end ML pipeline called "MLPipe" that:
1. Trains a model to predict customer churn using a real dataset
2. Tracks experiments using MLflow
3. Versions data using DVC
4. Automates testing, training, and deployment with GitHub Actions CI/CD
5. Serves the model via a FastAPI endpoint
6. Includes a simple Streamlit demo UI
7. Everything containerized with Docker

## DATASET
Use the Telco Customer Churn dataset from Kaggle. Include a script that
downloads it, OR include a small synthetic version generator
(`src/generate_data.py`) that creates a similar dataset with 5000 rows so the
project works without Kaggle credentials.

Dataset columns to generate/expect:
- customerID, gender, SeniorCitizen, Partner, Dependents, tenure,
PhoneService, MultipleLines, InternetService, OnlineSecurity,
OnlineBackup, DeviceProtection, TechSupport, StreamingTV,
StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
MonthlyCharges, TotalCharges, Churn

## TECH STACK (MANDATORY)
- **ML**: scikit-learn, XGBoost
- **Experiment Tracking**: MLflow
- **Data Versioning**: DVC (with local remote)
- **API**: FastAPI + Uvicorn
- **Frontend**: Streamlit (simple demo page)
- **Containerization**: Docker + Docker Compose
- **CI/CD**: GitHub Actions
- **Testing**: pytest
- **Data Validation**: Great Expectations (basic) or Pydantic

## DETAILED ARCHITECTURE

### 1. Data Pipeline (`src/data/`)

**`src/data/generate_data.py`**
```python
def generate_churn_dataset(n_samples: int = 5000,
  output_path: str = "data/raw/churn_data.csv") -> pd.DataFrame:
  """
  Generate synthetic Telco Churn dataset.
  Use realistic distributions:
  - tenure: exponential-ish (0-72 months)
  - MonthlyCharges: normal (18-118)
  - Churn rate: ~26%
  - Correlations: short tenure + high charges → higher churn
  Save to CSV and return DataFrame.
  """


src/data/data_processor.py

python
class DataProcessor:
  def __init__(self, config: dict):
      """Initialize with processing config."""

  def load_data(self, path: str) -> pd.DataFrame:
      """Load raw CSV data."""

  def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
      """
      Handle missing values, convert TotalCharges to numeric,
      drop customerID, handle whitespace.
      """

  def feature_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
      """
      Create features:
      - tenure_group: binned tenure (0-12, 12-24, 24-48, 48-60, 60+)
      - avg_monthly_charge: TotalCharges / (tenure + 1)
      - has_premium_support: TechSupport == 'Yes' & OnlineSecurity == 'Yes'
      - total_services: count of subscribed services
      """

  def encode_features(self, df: pd.DataFrame,
      fit: bool = True) -> pd.DataFrame:
      """
      One-hot encode categorical features.
      If fit=True, fit and save the encoder. Else, transform only.
      Save encoder as artifact.
      """

  def split_data(self, df: pd.DataFrame,
      test_size: float = 0.2) -> Tuple:
      """Stratified train/test split on Churn column."""

  def run_pipeline(self, input_path: str,
      output_dir: str = "data/processed/") -> dict:
      """
      Run full pipeline: load → clean → engineer → encode → split → save.
      Save X_train, X_test, y_train, y_test as CSV/pickle.
      Return dict with paths and metadata.
      """


src/data/data_validator.py

python
def validate_raw_data(df: pd.DataFrame) -> dict:
  """
  Validate raw data:
  - Required columns present
  - No fully null columns
  - Row count > 100
  - Churn column has exactly 2 unique values
  - MonthlyCharges > 0
  Returns: {"valid": bool, "errors": List[str], "warnings": List[str]}
  """

def validate_processed_data(X: pd.DataFrame, y: pd.Series) -> dict:
  """
  Validate processed data:
  - No NaN values
  - All numeric columns
  - y is binary
  - Class balance between 10-50% minority
  Returns validation report dict.
  """

2. Model Training (src/models/)

src/models/trainer.py

python
class ModelTrainer:
  def __init__(self, config: dict):
      """Initialize with training config (hyperparameters, model type)."""

  def train_logistic_regression(self, X_train, y_train) -> Pipeline:
      """Train LogisticRegression with StandardScaler in a Pipeline."""

  def train_random_forest(self, X_train, y_train) -> Pipeline:
      """Train RandomForest with configured hyperparameters."""

  def train_xgboost(self, X_train, y_train) -> Pipeline:
      """Train XGBoost classifier with configured hyperparameters."""

  def evaluate(self, model, X_test, y_test) -> dict:
      """
      Return comprehensive metrics:
      - accuracy, precision, recall, f1_score, roc_auc
      - confusion_matrix (as list)
      - classification_report (as string)
      - feature_importance (top 10, if available)
      """

  def train_and_evaluate_all(self, X_train, y_train,
      X_test, y_test) -> dict:
      """
      Train all 3 models, evaluate each, return comparison dict.
      Select best model by F1 score.
      """


src/models/mlflow_tracker.py

python
class MLflowTracker:
  def __init__(self, experiment_name: str = "churn-prediction",
      tracking_uri: str = "mlruns"):
      """Set up MLflow experiment."""

  def log_experiment(self, model_name: str, model,
      metrics: dict, params: dict, X_train: pd.DataFrame):
      """
      Log to MLflow:
      - Parameters (all hyperparameters)
      - Metrics (all evaluation metrics)
      - Model artifact (using mlflow.sklearn.log_model)
      - Feature importance plot as artifact
      - Confusion matrix plot as artifact
      - Input example and model signature
      """

  def get_best_model(self) -> tuple:
      """Query MLflow for best model by F1 score. Return (model, run_id)."""

  def register_model(self, run_id: str,
      model_name: str = "churn-predictor"):
      """Register best model in MLflow Model Registry."""

3. Model Serving (src/api/)

src/api/main.py (FastAPI)

python
# FastAPI application with:

# Endpoint 1: GET /health
# Returns: {"status": "healthy", "model_version": str, "timestamp": str}

# Endpoint 2: POST /predict
# Input (Pydantic model — CustomerData):
# {
#   "gender": str,
#   "SeniorCitizen": int,
#   "Partner": str,
#   "Dependents": str,
#   "tenure": int,
#   "PhoneService": str,
#   "MultipleLines": str,
#   "InternetService": str,
#   "OnlineSecurity": str,
#   "OnlineBackup": str,
#   "DeviceProtection": str,
#   "TechSupport": str,
#   "StreamingTV": str,
#   "StreamingMovies": str,
#   "Contract": str,
#   "PaperlessBilling": str,
#   "PaymentMethod": str,
#   "MonthlyCharges": float,
#   "TotalCharges": float
# }
# Output: {
#   "prediction": "Churn" | "No Churn",
#   "churn_probability": float,
#   "confidence": float,
#   "risk_level": "High" | "Medium" | "Low",
#   "top_risk_factors": List[str]
# }

# Endpoint 3: POST /predict/batch
# Input: List[CustomerData]
# Output: List of prediction results

# Endpoint 4: GET /model/info
# Returns model metadata, feature names, training metrics

# Include:
# - CORS middleware
# - Request logging
# - Error handling with proper HTTP status codes
# - Swagger docs (auto from FastAPI)


src/api/schemas.py — Pydantic models for request/response

4. Demo UI (src/ui/app.py)

Streamlit demo with:

Title: "🔮 Customer Churn Predictor"
Two modes (tabs):
Tab 1: Single Prediction
Form with all customer fields (use selectbox for categoricals, sliders for numerics)
"Predict" button
Display: Churn probability gauge chart, risk level badge, top risk factors
Tab 2: Batch Prediction
CSV upload
Display: summary statistics, churn distribution chart, downloadable results
5. Pipeline Orchestration (src/pipeline/)

src/pipeline/train_pipeline.py

python
def run_training_pipeline(config_path: str = "configs/train_config.yaml"):
  """
  Full pipeline:
  1. Load config
  2. Generate/load data
  3. Validate raw data
  4. Process data
  5. Validate processed data
  6. Train all models with MLflow tracking
  7. Select and register best model
  8. Save best model to models/ directory
  9. Print summary report
  """


configs/train_config.yaml

yaml
data:
raw_path: "data/raw/churn_data.csv"
processed_dir: "data/processed/"
test_size: 0.2
random_state: 42

models:
logistic_regression:
  C: 1.0
  max_iter: 1000
random_forest:
  n_estimators: 100
  max_depth: 10
  min_samples_split: 5
xgboost:
  n_estimators: 100
  max_depth: 6
  learning_rate: 0.1

mlflow:
experiment_name: "churn-prediction"
tracking_uri: "mlruns"

deployment:
model_dir: "models/"
api_port: 8000

6. Testing (tests/)

tests/test_data_processor.py

test_clean_data_removes_nulls
test_feature_engineering_creates_columns
test_encode_features_all_numeric
test_split_data_correct_ratio
test_split_data_stratified

tests/test_model.py

test_model_trains_successfully
test_model_accuracy_above_threshold (>0.70)
test_model_prediction_format
test_model_handles_edge_cases

tests/test_api.py

test_health_endpoint
test_predict_valid_input
test_predict_invalid_input
test_predict_missing_fields
test_batch_predict
7. Docker (Dockerfile, docker-compose.yml)

Dockerfile

dockerfile
# Multi-stage: build + production
# Stage 1: Install dependencies
# Stage 2: Copy code + model, expose port 8000, run uvicorn


docker-compose.yml

yaml
# Services:
# 1. api: FastAPI service (port 8000)
# 2. ui: Streamlit demo (port 8501)
# 3. mlflow: MLflow UI (port 5000)

8. GitHub Actions (.github/workflows/)

.github/workflows/ml_pipeline.yml

yaml
# Triggers: push to main, pull request to main

# Jobs:
# 1. test:
#    - Checkout code
#    - Setup Python 3.11
#    - Install dependencies
#    - Run pytest with coverage
#    - Upload coverage report

# 2. train (depends on test):
#    - Run training pipeline
#    - Validate model performance (F1 > 0.70 or fail)
#    - Upload model artifact

# 3. build (depends on train):
#    - Build Docker image
#    - Push to GitHub Container Registry (optional)

9. DVC Configuration

.dvc/config — local remote pointing to dvc_remote/ directory data/raw/.gitkeep data/raw/churn_data.csv.dvc — DVC tracking file dvc.yaml — DVC pipeline stages:

generate_data
process_data
train_model
evaluate_model
DECISIONS.md

Cover:

Why XGBoost as final model (handles imbalanced data, feature importance)
Why MLflow over W&B (open source, self-hosted, no vendor lock)
Why DVC for data versioning (Git-like workflow, team-friendly)
Why FastAPI over Flask (async, auto docs, Pydantic validation)
CI/CD strategy rationale
Docker multi-stage build reasoning
README.md

Full README with architecture diagram, pipeline visualization, setup instructions (local + Docker), API docs reference, MLflow UI screenshots description, CI/CD pipeline explanation.

FILE STRUCTURE
mlpipe/
├── .github/
│   └── workflows/
│       └── ml_pipeline.yml
├── configs/
│   └── train_config.yaml
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── generate_data.py
│   │   ├── data_processor.py
│   │   └── data_validator.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── mlflow_tracker.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── ui/
│   │   └── app.py
│   └── pipeline/
│       ├── __init__.py
│       └── train_pipeline.py
├── tests/
│   ├── __init__.py
│   ├── test_data_processor.py
│   ├── test_model.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
├── .env.example
├── .gitignore
├── DECISIONS.md
├── README.md
└── LICENSE

IMPORTANT REQUIREMENTS
Type hints and docstrings on every function
Logging throughout (use Python logging module)
Config-driven (all hyperparameters in YAML, not hardcoded)
Tests must all pass
Docker must build and run successfully
Pipeline must work end-to-end with synthetic data (no external downloads)
No placeholder code whatsoever
OUTPUT

Provide COMPLETE code for EVERY file in the structure. Write every line.


---