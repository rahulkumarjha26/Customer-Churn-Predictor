# Architecture & Technology Decisions

This document outlines the reasoning behind the technology stack and architectural choices made for the MLPipe project.

## 1. Why XGBoost as the Final Model?
While we train Logistic Regression, Random Forest, and XGBoost to establish baselines, XGBoost is heavily favored for this tabular dataset:
* **Handling Imbalanced Data:** Customer churn datasets typically suffer from class imbalance (fewer churns than non-churns). XGBoost naturally handles this well via `scale_pos_weight` and robust tree-building mechanisms.
* **Feature Importance:** XGBoost provides built-in, highly interpretable feature importance scores which is critical for explaining to stakeholders *why* a customer might churn.
* **Performance:** It consistently outperforms older ensemble methods and linear models on categorical/numerical tabular data.

## 2. Why MLflow over Weights & Biases (W&B)?
* **Open Source & No Vendor Lock-in:** MLflow is fully open-source and run locally or on your own servers, ensuring data privacy and zero vendor lock-in.
* **Simplicity for Local Dev:** We can instantiate an MLflow tracking server locally (`mlruns` directory) without needing external API keys or cloud accounts, making the project instantly reproducible for anyone who clones it.

## 3. Why DVC for Data Versioning?
* **Git-like Workflow:** DVC operates exactly like Git but for large files. It tracks metadata in Git (`.dvc` files) and stores the actual data in a remote (or local cache).
* **Pipeline Management:** DVC's `dvc.yaml` provides a clear, DAG-based pipeline execution. If underlying data hasn't changed, DVC knows it doesn't need to re-run the `process_data` step, saving immense compute time.

## 4. Why FastAPI over Flask?
* **Asynchronous capabilities:** FastAPI handles high-concurrency requests far better due to its native ASGI support.
* **Automatic Validation:** Thanks to Pydantic, request bodies are strongly typed and validated automatically. We don't have to write manual `if not isinstance(...)` checks.
* **Auto-generated Documentation:** FastAPI gives us `/docs` (Swagger UI) out of the box, drastically reducing the time spent documenting endpoints.

## 5. CI/CD Strategy Rationale
Our GitHub Actions workflow is split into three jobs: `test` -> `train` -> `build`.
* **Fail-fast:** We run `pytest` first. If data processing or simple model instantiation fails, we don't waste time running a full training loop.
* **Automated Training on PR:** By tying the `train_pipeline.py` to the CI, we ensure that new feature engineering code actually results in a successful training run *before* merging.
* **Artifact Uploads:** In the `train` job, we upload `best_model.pkl` to the workflow artifacts. This bridges the gap between training in CI and packaging into a Docker container.

## 6. Docker Multi-Stage Build Reasoning
* **Image Size Reduction:** Machine Learning environment dependencies (like XGBoost, Pandas, Scikit-Learn) are massive. By using a multi-stage build, we install and compile dependencies in a `builder` stage, then copy only the compiled binaries and application code into the `production` stage. This avoids bringing over build tools (like `gcc`) into the final image, reducing size and surface area for security vulnerabilities.
