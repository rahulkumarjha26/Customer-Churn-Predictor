# 📦 MLPipe: End-to-End ML Pipeline with CI/CD

Welcome to **MLPipe**, a production-quality, end-to-end Machine Learning pipeline designed to predict customer churn. 
This repository encompasses data generation, processing, model training, MLflow tracking, DVC data versioning, FastAPI serving, and a Streamlit frontend UI.

---

## 🏗 System Architecture

The following diagram illustrates the components and interactions of MLPipe:

```mermaid
graph TD
    A[Raw Data / Generator] -->|DVC/Pandas| B(Data Processor)
    B -->|Cleaned DataFrame| C{Model Trainer}
    C -->|Logs Params/Metrics| D[(MLflow Tracker)]
    C -->|Best Model| E[FastAPI Service]
    E <-->|JSON Requests| F[Streamlit UI]
```

## 🔄 ML Pipeline Visualization

The training pipeline executes the following DAG, orchestrated by `dvc.yaml` and `train_pipeline.py`.

```mermaid
flowchart LR
    A[generate_data.py] -->|churn_data.csv| B[data_processor.py]
    B -->|X_train, y_train| C[trainer.py]
    C -->|mlruns/| D(Evaluate & Register)
    D -->|best_model.pkl| E[API/Deployment]
```

---

## 🚀 Setup & Installation (Local Options)

### 1. Running Locally (Python Venv)

```bash
# Clone the repository
git clone <repo-url>
cd end-to-end-ml-pipeline

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the training pipeline (generates data and trains the model)
python src/pipeline/train_pipeline.py

# Start MLflow (in a new terminal)
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root /mlruns

# Start the FastAPI Server (in a new terminal)
uvicorn src.api.main:app --reload

# Start the Streamlit UI (in a new terminal)
streamlit run src/ui/app.py
```

### 2. Running via Docker Compose (Recommended)

After running the training pipeline locally once to generate the model and data...

```bash
# Build and run the entire stack
docker-compose up --build
```
This deploys:
1. **API:** `http://localhost:8000`
2. **Streamlit UI:** `http://localhost:8501`
3. **MLflow UI:** `http://localhost:5000`

---

## 🔌 API Documentation Reference

Once the FastAPI server is running, you can view the auto-generated Swagger UI at `http://localhost:8000/docs`.

### Key Endpoints:
- `GET /health` : Returns system health and model version.
- `GET /model/info` : Returns model type and feature expectations.
- `POST /predict` : Expects a `CustomerData` JSON payload. Returns Churn prediction, probability, risk level, and top risk factors.
- `POST /predict/batch` : Expects a list of `CustomerData` JSON payloads.

---

## 📊 MLflow UI

When training completes, data is logged to the `mlruns` directory. To view the tracking server:
1. Navigate to `http://localhost:5000` (if running locally or via Docker).
2. **Experiments:** You will see the `churn-prediction` experiment on the left nav.
3. **Runs:** Click on individual runs (e.g., Logistic Regression, Random Forest, XGBoost) to see parameters, metrics (accuracy, f1_score).
4. **Artifacts:** Scroll down on a run page to view the `model` object, the `confusion_matrix_*.png`, and `feature_importance_*.png`.

---

## 🤖 CI/CD Pipeline Explanation

MLPipe implements continuous integration and deployment logic using GitHub Actions (`.github/workflows/ml_pipeline.yml`).

1. **Test Job:** Setup Python environment, installs dependencies, and runs `pytest tests/ -v`.
2. **Train Job:** Re-runs `src/pipeline/train_pipeline.py` to ensure logic doesn't break model training. If it passes, it uploads the `best_model.pkl` to GitHub Artifacts.
3. **Build Job:** Finally, builds the Docker image `mlpipe-api:latest`.
