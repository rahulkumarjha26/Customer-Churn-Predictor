from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import pandas as pd
import pickle
import yaml
import logging
from typing import List

from src.api.schemas import CustomerData, PredictionResponse, BatchPredictionResponse
from src.data.data_processor import DataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Customer Churn Predictor API",
    description="API for predicting customer churn using ML models.",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global states
model = None
processor = None
config = {}
feature_names = []

@app.on_event("startup")
def load_artifacts():
    global model, processor, config, feature_names
    logger.info("Loading artifacts...")
    try:
        with open("configs/train_config.yaml", "r") as f:
            config = yaml.safe_load(f)
            
        model_path = "models/best_model.pkl"
        encoder_path = "data/processed/encoder.pkl"
        
        with open(model_path, "rb") as f:
            model = pickle.load(f)
            
        with open(encoder_path, "rb") as f:
            encoder = pickle.load(f)
            
        processor = DataProcessor(config)
        processor.encoder = encoder
        
        logger.info("Artifacts loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load artifacts: {e}")

def prepare_data(data: List[CustomerData]) -> pd.DataFrame:
    df = pd.DataFrame([item.model_dump() for item in data])
    # The processor cleans, engineers, then encodes
    df = processor.clean_data(df)
    df = processor.feature_engineer(df)
    df = processor.encode_features(df, fit=False)
    
    global feature_names
    feature_names = df.columns.tolist()
    return df

def generate_prediction_response(prob: float, df_row: pd.Series) -> PredictionResponse:
    prediction = "Churn" if prob >= 0.5 else "No Churn"
    confidence = prob if prob >= 0.5 else 1 - prob
    
    if prob >= 0.7:
        risk_level = "High"
    elif prob >= 0.4:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    # Analyze heuristics for risk factors
    risk_factors = []
    if df_row.get("Contract_Month-to-month", 0) == 1:
        risk_factors.append("Month-to-month contract")
    if df_row.get("tenure", 100) < 12:
        risk_factors.append("Low tenure (< 1 year)")
    if df_row.get("MonthlyCharges", 0) > 70:
        risk_factors.append("High monthly charges")
    if df_row.get("InternetService_Fiber optic", 0) == 1:
        risk_factors.append("Fiber optic internet with associated issues")
        
    if not risk_factors:
        risk_factors.append("General probabilistic risk")
        
    return PredictionResponse(
        prediction=prediction,
        churn_probability=round(prob, 4),
        confidence=round(confidence, 4),
        risk_level=risk_level,
        top_risk_factors=risk_factors[:3] # Returns top 3
    )

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": "1.0",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    try:
        df_processed = prepare_data([customer])
        prob = model.predict_proba(df_processed)[0][1]
        
        return generate_prediction_response(prob, df_processed.iloc[0])
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def batch_predict(customers: List[CustomerData]):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    try:
        df_processed = prepare_data(customers)
        probs = model.predict_proba(df_processed)[:, 1]
        
        results = [
            generate_prediction_response(prob, df_processed.iloc[i]) 
            for i, prob in enumerate(probs)
        ]
        return {"results": results}
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model/info")
def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    estimator = model.steps[-1][1] if hasattr(model, 'steps') else model
    return {
        "model_type": str(type(estimator).__name__),
        "features_expected": len(feature_names) if feature_names else "Unknown (Make a prediction first)",
        "feature_names": feature_names,
        "api_version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    api_port = config.get("deployment", {}).get("api_port", 8000)
    uvicorn.run(app, host="0.0.0.0", port=api_port)
