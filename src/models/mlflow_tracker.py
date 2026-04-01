import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlflow.models.signature import infer_signature
from sklearn.metrics import confusion_matrix
import os
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class MLflowTracker:
    def __init__(self, experiment_name: str = "churn-prediction", tracking_uri: str = "mlruns"):
        """Set up MLflow experiment."""
        logger.info(f"Initializing MLflowTracker with tracking URI: {tracking_uri} and experiment: {experiment_name}")
        
        # In a local setup without a remote tracking server, MLflow writes to mlruns/ folder
        mlflow.set_tracking_uri(tracking_uri)
        
        # Set or create the experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            self.experiment_id = mlflow.create_experiment(experiment_name)
        else:
            self.experiment_id = experiment.experiment_id
            
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name

    def log_experiment(self, model_name: str, model, metrics: dict, params: dict, X_train: pd.DataFrame):
        """
        Log to MLflow:
        - Parameters (all hyperparameters)
        - Metrics (all evaluation metrics)
        - Model artifact
        - Feature importance plot
        - Confusion matrix plot
        - Input example and model signature
        """
        logger.info(f"Logging experiment for model: {model_name}")
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(params)
            
            # Log all scalar metrics
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(metric_name, value)
            
            # Determine framework and log model gracefully
            input_example = X_train.head(3)
            signature = infer_signature(X_train, model.predict(X_train))
            
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example
            )
            
            # Save confusion matrix plot temporarily
            if "confusion_matrix" in metrics:
                cm = metrics["confusion_matrix"]
                plt.figure(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                plt.title("Confusion Matrix")
                plt.ylabel('True label')
                plt.xlabel('Predicted label')
                
                cm_path = f"/tmp/{model_name}_cm.png"
                plt.savefig(cm_path)
                mlflow.log_artifact(cm_path)
                plt.close()
                
            # Log feature importances plot if available
            if "feature_importance" in metrics and metrics["feature_importance"]:
                imp = metrics["feature_importance"]
                plt.figure(figsize=(8, 6))
                sns.barplot(x=list(imp.values()), y=list(imp.keys()))
                plt.title('Feature Importance')
                
                fi_path = f"/tmp/{model_name}_fi.png"
                plt.savefig(fi_path, bbox_inches="tight")
                mlflow.log_artifact(fi_path)
                plt.close()
                
            logger.info("Experiment logged successfully.")

    def get_best_model(self) -> Tuple:
        """Query MLflow for best model by F1 score. Return (model, run_id)."""
        logger.info("Querying MLflow for the best model...")
        runs = mlflow.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=["metrics.f1_score DESC"],
            max_results=1
        )
        
        if len(runs) == 0:
            raise ValueError("No runs found for the experiment.")
            
        best_run_id = runs.iloc[0]["run_id"]
        logger.info(f"Best run ID found: {best_run_id}")
        
        model_uri = f"runs:/{best_run_id}/model"
        model = mlflow.sklearn.load_model(model_uri)
        
        return model, best_run_id

    def register_model(self, run_id: str, model_name: str = "churn-predictor"):
        """Register best model in MLflow Model Registry."""
        logger.info(f"Registering model run_id: {run_id} under name {model_name}")
        model_uri = f"runs:/{run_id}/model"
        mlflow.register_model(model_uri, model_name)
