import pandas as pd
import numpy as np
import os
import pickle
import logging
from typing import Tuple, Dict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, config: dict):
        """Initialize with processing config."""
        self.config = config
        self.encoder = None
        self.categorical_features = [
            'gender', 'Partner', 'Dependents', 'PhoneService', 
            'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies', 'Contract',
            'PaperlessBilling', 'PaymentMethod', 'tenure_group'
        ]

    def load_data(self, path: str) -> pd.DataFrame:
        """Load raw CSV data."""
        logger.info(f"Loading data from {path}")
        return pd.read_csv(path)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values, convert TotalCharges to numeric,
        drop customerID, handle whitespace.
        """
        logger.info("Cleaning data...")
        df = df.copy()

        # Drop customerID
        if 'customerID' in df.columns:
            df.drop('customerID', axis=1, inplace=True)
            
        # Convert TotalCharges to numeric, handling empty strings as NaN
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
            # Fill NaN with 0 (since they generally represent 0 tenure)
            df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
            
        # Target map
        if 'Churn' in df.columns:
            df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
            
        return df

    def feature_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features:
        - tenure_group: binned tenure (0-12, 12-24, 24-48, 48-60, 60+)
        - avg_monthly_charge: TotalCharges / (tenure + 1)
        - has_premium_support: TechSupport == 'Yes' & OnlineSecurity == 'Yes'
        - total_services: count of subscribed services
        """
        logger.info("Feature engineering...")
        df = df.copy()

        # tenure group
        bins = [-1, 12, 24, 48, 60, np.inf]
        labels = ['0-12', '12-24', '24-48', '48-60', '60+']
        df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels)
        
        # avg_monthly_charge
        df['avg_monthly_charge'] = df['TotalCharges'] / (df['tenure'] + 1)

        # has_premium_support
        df['has_premium_support'] = ((df['TechSupport'] == 'Yes') & (df['OnlineSecurity'] == 'Yes')).astype(int)

        # total_services
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                        'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        # Count all specific 'Yes' or 'Fiber optic'/'DSL' vs 'No'
        # Treat 'No phone service', 'No internet service', 'No' as 0, others 1
        service_counts = df[service_cols].apply(
            lambda x: x.isin(['Yes', 'DSL', 'Fiber optic']).astype(int)
        ).sum(axis=1)
        
        df['total_services'] = service_counts

        return df

    def encode_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        One-hot encode categorical features.
        If fit=True, fit and save the encoder. Else, transform only.
        Save encoder as artifact limit output to dropping first.
        """
        logger.info(f"Encoding features... fit={fit}")
        df = df.copy()
        
        # Only use categorical columns present in df
        present_cats = [c for c in self.categorical_features if c in df.columns]

        if fit:
            self.encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
            encoded = self.encoder.fit_transform(df[present_cats])
        else:
            if not self.encoder:
                raise ValueError("Encoder not fitted. Call with fit=True first.")
            # Ignore unknown handle by filling 0s
            encoded = self.encoder.transform(df[present_cats])
            
        encoded_cols = self.encoder.get_feature_names_out(present_cats)
        encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)
        
        # Drop original categoricals and concatenate new
        df.drop(present_cats, axis=1, inplace=True)
        df = pd.concat([df, encoded_df], axis=1)
        
        return df

    def split_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple:
        """Stratified train/test split on Churn column."""
        logger.info(f"Splitting data with test_size={test_size}...")
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        random_state = self.config.get('data', {}).get('random_state', 42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        return X_train, X_test, y_train, y_test

    def run_pipeline(self, input_path: str, output_dir: str = "data/processed/") -> Dict:
        """
        Run full pipeline: load -> clean -> engineer -> encode -> split -> save.
        Save X_train, X_test, y_train, y_test as CSV/pickle.
        Return dict with paths and metadata.
        """
        logger.info(f"Running data pipeline for input: {input_path}")
        os.makedirs(output_dir, exist_ok=True)
        
        df = self.load_data(input_path)
        df = self.clean_data(df)
        df = self.feature_engineer(df)
        df = self.encode_features(df, fit=True)
        
        test_size = self.config.get('data', {}).get('test_size', 0.2)
        X_train, X_test, y_train, y_test = self.split_data(df, test_size)
        
        # Save output
        X_train_path = os.path.join(output_dir, 'X_train.csv')
        X_test_path = os.path.join(output_dir, 'X_test.csv')
        y_train_path = os.path.join(output_dir, 'y_train.csv')
        y_test_path = os.path.join(output_dir, 'y_test.csv')
        encoder_path = os.path.join(output_dir, 'encoder.pkl')
        
        X_train.to_csv(X_train_path, index=False)
        X_test.to_csv(X_test_path, index=False)
        y_train.to_csv(y_train_path, index=False)
        y_test.to_csv(y_test_path, index=False)
        
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.encoder, f)
            
        logger.info("Data pipeline completed successfully.")
        
        return {
            "X_train_path": X_train_path,
            "X_test_path": X_test_path,
            "y_train_path": y_train_path,
            "y_test_path": y_test_path,
            "encoder_path": encoder_path,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
