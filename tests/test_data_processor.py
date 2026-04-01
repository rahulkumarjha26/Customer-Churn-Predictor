import pytest
import pandas as pd
import numpy as np
from src.data.data_processor import DataProcessor
from src.data.generate_data import generate_churn_dataset

@pytest.fixture
def sample_df():
    # Use the generator for a small sample
    return generate_churn_dataset(n_samples=100, output_path=None)

@pytest.fixture
def processor():
    return DataProcessor(config={"data": {"random_state": 42}})

def test_clean_data_removes_nulls(processor, sample_df):
    # Introduce some nulls
    sample_df.loc[0:5, 'TotalCharges'] = ' '
    
    cleaned = processor.clean_data(sample_df)
    
    assert 'customerID' not in cleaned.columns
    assert cleaned['TotalCharges'].isnull().sum() == 0
    assert cleaned['Churn'].isin([0, 1]).all()

def test_feature_engineering_creates_columns(processor, sample_df):
    cleaned = processor.clean_data(sample_df)
    engineered = processor.feature_engineer(cleaned)
    
    assert 'tenure_group' in engineered.columns
    assert 'avg_monthly_charge' in engineered.columns
    assert 'has_premium_support' in engineered.columns
    assert 'total_services' in engineered.columns

def test_encode_features_all_numeric(processor, sample_df):
    cleaned = processor.clean_data(sample_df)
    engineered = processor.feature_engineer(cleaned)
    encoded = processor.encode_features(engineered, fit=True)
    
    # Assert all columns are numeric
    non_numeric = encoded.select_dtypes(exclude=[np.number]).columns
    assert len(non_numeric) == 0

def test_split_data_correct_ratio(processor, sample_df):
    cleaned = processor.clean_data(sample_df)
    engineered = processor.feature_engineer(cleaned)
    encoded = processor.encode_features(engineered, fit=True)
    
    X_train, X_test, y_train, y_test = processor.split_data(encoded, test_size=0.2)
    
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20

def test_split_data_stratified(processor, sample_df):
    cleaned = processor.clean_data(sample_df)
    engineered = processor.feature_engineer(cleaned)
    encoded = processor.encode_features(engineered, fit=True)
    
    X_train, X_test, y_train, y_test = processor.split_data(encoded, test_size=0.2)
    
    # Check if proportions are roughly equal
    orig_prop = encoded['Churn'].mean()
    train_prop = y_train.mean()
    test_prop = y_test.mean()
    
    assert abs(orig_prop - train_prop) < 0.1
    assert abs(orig_prop - test_prop) < 0.1
