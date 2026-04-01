import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

# We need to mock the global state since we haven't actually trained a model saved to `models/` yet
# But since we are directly invoking the client, we should ensure load_artifacts is called properly.
# Because tests run in isolation without full training run, load_artifacts will likely fail and set model to None.
# Let's mock the `model` and `processor` inside `src.api.main` for these tests.

@pytest.fixture(autouse=True)
def mock_artifacts(monkeypatch):
    class MockModel:
        def predict_proba(self, X):
            import numpy as np
            return np.array([[0.2, 0.8]] * len(X))
        def predict(self, X):
            import numpy as np
            return np.array([1] * len(X))
            
    class MockProcessor:
        def clean_data(self, df): return df
        def feature_engineer(self, df): return df
        def encode_features(self, df, fit=False): return df
            
    monkeypatch.setattr('src.api.main.model', MockModel())
    monkeypatch.setattr('src.api.main.processor', MockProcessor())
    monkeypatch.setattr('src.api.main.feature_names', ['Age', 'Tenure'])

def get_valid_payload():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.5,
        "TotalCharges": 1085.5
    }

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_valid_input():
    response = client.post("/predict", json=get_valid_payload())
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "churn_probability" in data
    assert "risk_level" in data
    
def test_predict_invalid_input():
    payload = get_valid_payload()
    payload["tenure"] = "invalid_string" # Invalid type
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Pydantic validation error

def test_predict_missing_fields():
    payload = get_valid_payload()
    del payload["gender"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Standard missing field handling

def test_batch_predict():
    payload = [get_valid_payload(), get_valid_payload()]
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 2
