import pytest
from src.data.generate_data import generate_churn_dataset
from src.data.data_processor import DataProcessor
from src.models.trainer import ModelTrainer

@pytest.fixture(scope="module")
def prepared_data():
    df = generate_churn_dataset(n_samples=500, output_path=None)
    processor = DataProcessor(config={"data": {"random_state": 42}})
    df = processor.clean_data(df)
    df = processor.feature_engineer(df)
    df = processor.encode_features(df, fit=True)
    return processor.split_data(df, test_size=0.2)

@pytest.fixture
def config():
    return {
        "models": {
            "logistic_regression": {"C": 1.0, "max_iter": 100},
            "random_forest": {"n_estimators": 10, "max_depth": 3},
            "xgboost": {"n_estimators": 10, "max_depth": 3, "learning_rate": 0.1}
        }
    }

def test_model_trains_successfully(prepared_data, config):
    X_train, X_test, y_train, y_test = prepared_data
    trainer = ModelTrainer(config)
    
    # Test just LR for simple success check to avoid slow tests
    model = trainer.train_logistic_regression(X_train, y_train)
    assert model is not None

def test_model_accuracy_above_threshold(prepared_data, config):
    X_train, X_test, y_train, y_test = prepared_data
    trainer = ModelTrainer(config)
    
    model = trainer.train_random_forest(X_train, y_train)
    metrics = trainer.evaluate(model, X_test, y_test)
    
    # 500 samples might not give strong F1, check accuracy for proxy threshold > 0.65 for synthethic minimums
    assert metrics['accuracy'] > 0.65

def test_model_prediction_format(prepared_data, config):
    X_train, X_test, y_train, y_test = prepared_data
    trainer = ModelTrainer(config)
    
    model = trainer.train_logistic_regression(X_train, y_train)
    
    # Format of single prediction
    single_X = X_test.iloc[[0]]
    prediction = model.predict(single_X)
    probabilities = model.predict_proba(single_X)
    
    assert prediction.shape == (1,)
    assert prediction[0] in [0, 1]
    assert probabilities.shape == (1, 2)
    assert 0 <= probabilities[0, 1] <= 1

def test_model_handles_edge_cases(prepared_data, config):
    X_train, X_test, y_train, y_test = prepared_data
    trainer = ModelTrainer(config)
    
    model = trainer.train_logistic_regression(X_train, y_train)
    
    # Construct an edge case: extremely large values
    edge_X = X_test.iloc[[0]].copy()
    edge_X['MonthlyCharges'] = 999999
    
    pred = model.predict(edge_X)
    assert pred[0] in [0, 1]
