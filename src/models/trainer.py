from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
import pandas as pd
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, config: dict):
        """Initialize with training config (hyperparameters, model type)."""
        self.config = config
        self.models_config = config.get("models", {})

    def train_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train LogisticRegression with StandardScaler in a Pipeline."""
        logger.info("Training Logistic Regression...")
        cfg = self.models_config.get("logistic_regression", {})
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(
                C=cfg.get("C", 1.0),
                max_iter=cfg.get("max_iter", 1000),
                random_state=42
            ))
        ])
        pipeline.fit(X_train, y_train)
        return pipeline

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train RandomForest with configured hyperparameters."""
        logger.info("Training Random Forest...")
        cfg = self.models_config.get("random_forest", {})
        rf = RandomForestClassifier(
            n_estimators=cfg.get("n_estimators", 100),
            max_depth=cfg.get("max_depth", 10),
            min_samples_split=cfg.get("min_samples_split", 5),
            random_state=42,
            n_jobs=-1
        )
        # Using pipeline for consistency although Random Forest doesn't need scaling
        pipeline = Pipeline([
            ('rf', rf)
        ])
        pipeline.fit(X_train, y_train)
        return pipeline

    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Train XGBoost classifier with configured hyperparameters."""
        logger.info("Training XGBoost...")
        cfg = self.models_config.get("xgboost", {})
        xgb = XGBClassifier(
            n_estimators=cfg.get("n_estimators", 100),
            max_depth=cfg.get("max_depth", 6),
            learning_rate=cfg.get("learning_rate", 0.1),
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
        pipeline = Pipeline([
            ('xgb', xgb)
        ])
        pipeline.fit(X_train, y_train)
        return pipeline

    def evaluate(self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Return comprehensive metrics.
        Extract feature importances if available.
        """
        logger.info("Evaluating model...")
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred)
        }
        
        # Try to extract feature importance
        feature_importance = {}
        estimator = model.steps[-1][1]
        
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            features = X_test.columns
            # map and sort top 10
            fi_mapped = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)[:10]
            feature_importance = dict(fi_mapped)
        elif hasattr(estimator, "coef_"):
            importances = abs(estimator.coef_[0])
            features = X_test.columns
            fi_mapped = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)[:10]
            feature_importance = dict(fi_mapped)
            
        metrics["feature_importance"] = feature_importance
        return metrics

    def train_and_evaluate_all(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Train all 3 models, evaluate each, return comparison dict.
        Select best model by F1 score.
        """
        logger.info("Starting training of all models...")
        models_data = {}
        
        # Logistic Regression
        lr_model = self.train_logistic_regression(X_train, y_train)
        lr_metrics = self.evaluate(lr_model, X_test, y_test)
        models_data['logistic_regression'] = {"model": lr_model, "metrics": lr_metrics, "params": self.models_config.get("logistic_regression", {})}
        
        # Random Forest
        rf_model = self.train_random_forest(X_train, y_train)
        rf_metrics = self.evaluate(rf_model, X_test, y_test)
        models_data['random_forest'] = {"model": rf_model, "metrics": rf_metrics, "params": self.models_config.get("random_forest", {})}
        
        # XGBoost
        xgb_model = self.train_xgboost(X_train, y_train)
        xgb_metrics = self.evaluate(xgb_model, X_test, y_test)
        models_data['xgboost'] = {"model": xgb_model, "metrics": xgb_metrics, "params": self.models_config.get("xgboost", {})}
        
        # Finding best model by F1 Score
        best_model_name = max(models_data.keys(), key=lambda k: models_data[k]['metrics']['f1_score'])
        models_data["best_model_name"] = best_model_name
        
        logger.info(f"Training complete. Best model determined: {best_model_name}")
        return models_data
