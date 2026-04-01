import os
import yaml
import logging
import pickle
import pandas as pd
from typing import Dict

from src.data.generate_data import generate_churn_dataset
from src.data.data_validator import validate_raw_data, validate_processed_data
from src.data.data_processor import DataProcessor
from src.models.trainer import ModelTrainer
from src.models.mlflow_tracker import MLflowTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_training_pipeline(config_path: str = "configs/train_config.yaml"):
    """
    Run the end-to-end training pipeline.
    """
    logger.info("Starting training pipeline...")
    
    # 1. Load config
    config = load_config(config_path)
    raw_path = config.get("data", {}).get("raw_path", "data/raw/churn_data.csv")
    processed_dir = config.get("data", {}).get("processed_dir", "data/processed/")
    
    # 2. Generate/Load data
    if not os.path.exists(raw_path):
        logger.info("Raw data not found, generating synthetic data...")
        df_raw = generate_churn_dataset(output_path=raw_path)
    else:
        logger.info(f"Loading raw data from {raw_path}...")
        df_raw = pd.read_csv(raw_path)
        
    # 3. Validate raw data
    raw_val_report = validate_raw_data(df_raw)
    if not raw_val_report["valid"]:
        logger.error(f"Raw data validation failed: {raw_val_report['errors']}")
        raise ValueError("Raw data validation failed.")
    for warn in raw_val_report["warnings"]:
        logger.warning(f"Raw data validation warning: {warn}")
        
    # 4. Process data
    processor = DataProcessor(config)
    proc_results = processor.run_pipeline(input_path=raw_path, output_dir=processed_dir)
    
    X_train = pd.read_csv(proc_results["X_train_path"])
    y_train = pd.read_csv(proc_results["y_train_path"]).squeeze()
    X_test = pd.read_csv(proc_results["X_test_path"])
    y_test = pd.read_csv(proc_results["y_test_path"]).squeeze()
    
    # 5. Validate processed data
    proc_val_report = validate_processed_data(X_train, y_train)
    if not proc_val_report["valid"]:
        logger.error(f"Processed data validation failed: {proc_val_report['errors']}")
        raise ValueError("Processed data validation failed.")
    for warn in proc_val_report["warnings"]:
        logger.warning(f"Processed data validation warning: {warn}")
        
    # 6. Train all models
    trainer = ModelTrainer(config)
    models_data = trainer.train_and_evaluate_all(X_train, y_train, X_test, y_test)
    
    # MLflow tracking
    mlflow_config = config.get("mlflow", {})
    tracker = MLflowTracker(
        experiment_name=mlflow_config.get("experiment_name", "churn-prediction"),
        tracking_uri=mlflow_config.get("tracking_uri", "mlruns")
    )
    
    for model_name, data in models_data.items():
        if model_name == "best_model_name":
            continue
        tracker.log_experiment(
            model_name=model_name,
            model=data["model"],
            metrics=data["metrics"],
            params=data["params"],
            X_train=X_train
        )
        
    # 7. Select and register best model
    best_model_name = models_data["best_model_name"]
    best_model = models_data[best_model_name]["model"]
    best_metrics = models_data[best_model_name]["metrics"]
    logger.info(f"Best model selected: {best_model_name} with F1 score: {best_metrics['f1_score']:.4f}")
    
    # Fetch from MLflow if tracking was successful, or just use the object
    # Here we'll just save it to the local models folder directly as well
    _, best_run_id = tracker.get_best_model()
    try:
        tracker.register_model(run_id=best_run_id, model_name="churn-predictor")
    except Exception as e:
        logger.warning(f"Failed to register model due to MLflow registry requirements (needs DB backend): {e}")

    # 8. Save best model to models/ dir
    model_dir = config.get("deployment", {}).get("model_dir", "models/")
    os.makedirs(model_dir, exist_ok=True)
    best_model_path = os.path.join(model_dir, "best_model.pkl")
    
    with open(best_model_path, "wb") as f:
        pickle.dump(best_model, f)
        
    logger.info(f"Best model saved directly to {best_model_path}")
    
    # 9. Print summary report
    print("\n" + "="*40)
    print("🚀 TRAINING PIPELINE SUMMARY")
    print("="*40)
    print(f"Dataset      : {len(X_train) + len(X_test)} total samples")
    print(f"Features     : {len(X_train.columns)}")
    print(f"Best Model   : {best_model_name}")
    print(f"Test Accuracy: {best_metrics['accuracy']:.4f}")
    print(f"Test F1 Score: {best_metrics['f1_score']:.4f}")
    print(f"Test ROC AUC : {best_metrics['roc_auc']:.4f}")
    print(f"Model Path   : {best_model_path}")
    print("="*40 + "\n")
    
if __name__ == "__main__":
    run_training_pipeline()
