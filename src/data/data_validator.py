import pandas as pd
from typing import Dict, Any, List

def validate_raw_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate raw data:
    - Required columns present
    - No fully null columns
    - Row count > 100
    - Churn column has exactly 2 unique values
    - MonthlyCharges > 0
    Returns: {"valid": bool, "errors": List[str], "warnings": List[str]}
    """
    errors: List[str] = []
    warnings: List[str] = []
    
    required_columns = [
        'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
        'tenure', 'PhoneService', 'MultipleLines', 'InternetService', 
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 
        'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn'
    ]
    
    # Check Required columns
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # No fully null columns
    fully_null_cols = df.columns[df.isnull().all()].tolist()
    if fully_null_cols:
        errors.append(f"Fully null columns found: {fully_null_cols}")

    # Row count > 100
    if len(df) <= 100:
        errors.append(f"Row count is {len(df)}, must be > 100.")

    # Churn column unique values
    if 'Churn' in df.columns:
        churn_vals = df['Churn'].nunique()
        if churn_vals != 2:
            errors.append(f"Churn column has {churn_vals} unique values, must be exactly 2.")
    
    # MonthlyCharges > 0
    if 'MonthlyCharges' in df.columns:
        if (df['MonthlyCharges'] <= 0).any():
            warnings.append("Some MonthlyCharges reflect 0 or negative values.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings
    }

def validate_processed_data(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    Validate processed data:
    - No NaN values
    - All numeric columns
    - y is binary
    - Class balance between 10-50% minority
    Returns validation report dict.
    """
    errors: List[str] = []
    warnings: List[str] = []

    # No NaN values
    if X.isnull().sum().sum() > 0:
        errors.append("NaN values found in features (X).")
    if y.isnull().sum() > 0:
        errors.append("NaN values found in target (y).")

    # All numeric columns
    non_numeric_cols = X.select_dtypes(exclude=['number']).columns.tolist()
    if non_numeric_cols:
        errors.append(f"Non-numeric columns found in X: {non_numeric_cols}")

    # y is binary
    y_vals = y.nunique()
    if y_vals != 2:
        errors.append(f"Target column 'y' has {y_vals} unique values, must be binary.")

    # Class balance between 10-50% minority
    if len(y) > 0:
        minority_prop = y.value_counts(normalize=True).min()
        if not (0.10 <= minority_prop <= 0.50):
            warnings.append(f"Minority class proportion is {minority_prop:.2f}, outside of 0.10 - 0.50 limit.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "minority_proportion": minority_prop if len(y) > 0 else 0
    }
