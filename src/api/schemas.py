from pydantic import BaseModel, Field
from typing import List

class CustomerData(BaseModel):
    gender: str = Field(..., description="Customer gender (Male or Female)")
    SeniorCitizen: int = Field(..., description="Whether the customer is a senior citizen or not (1, 0)")
    Partner: str = Field(..., description="Whether the customer has a partner or not (Yes, No)")
    Dependents: str = Field(..., description="Whether the customer has dependents or not (Yes, No)")
    tenure: int = Field(..., description="Number of months the customer has stayed with the company")
    PhoneService: str = Field(..., description="Whether the customer has a phone service or not (Yes, No)")
    MultipleLines: str = Field(..., description="Whether the customer has multiple lines or not (Yes, No, No phone service)")
    InternetService: str = Field(..., description="Customer's internet service provider (DSL, Fiber optic, No)")
    OnlineSecurity: str = Field(..., description="Whether the customer has online security or not (Yes, No, No internet service)")
    OnlineBackup: str = Field(..., description="Whether the customer has online backup or not (Yes, No, No internet service)")
    DeviceProtection: str = Field(..., description="Whether the customer has device protection or not (Yes, No, No internet service)")
    TechSupport: str = Field(..., description="Whether the customer has tech support or not (Yes, No, No internet service)")
    StreamingTV: str = Field(..., description="Whether the customer has streaming TV or not (Yes, No, No internet service)")
    StreamingMovies: str = Field(..., description="Whether the customer has streaming movies or not (Yes, No, No internet service)")
    Contract: str = Field(..., description="The contract term of the customer (Month-to-month, One year, Two year)")
    PaperlessBilling: str = Field(..., description="Whether the customer has paperless billing or not (Yes, No)")
    PaymentMethod: str = Field(..., description="The customer's payment method (Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic))")
    MonthlyCharges: float = Field(..., description="The amount charged to the customer monthly")
    TotalCharges: float = Field(..., description="The total amount charged to the customer")

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="'Churn' or 'No Churn'")
    churn_probability: float = Field(..., description="Probability of churn")
    confidence: float = Field(..., description="Confidence of the prediction (max prob)")
    risk_level: str = Field(..., description="'High', 'Medium', or 'Low'")
    top_risk_factors: List[str] = Field(..., description="List of the top risk factors detected")

class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]
