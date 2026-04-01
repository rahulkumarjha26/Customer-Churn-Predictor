import os
import uuid
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def generate_churn_dataset(n_samples: int = 5000, output_path: str = "data/raw/churn_data.csv") -> pd.DataFrame:
    """
    Generate synthetic Telco Churn dataset.
    Use realistic distributions:
    - tenure: exponential-ish (0-72 months)
    - MonthlyCharges: normal (18-118)
    - Churn rate: ~26%
    - Correlations: short tenure + high charges -> higher churn
    Save to CSV and return DataFrame.
    """
    logger.info(f"Generating synthetic dataset with {n_samples} samples...")
    np.random.seed(42)

    # Base features
    customer_ids = [str(uuid.uuid4()) for _ in range(n_samples)]
    genders = np.random.choice(['Male', 'Female'], n_samples)
    senior_citizens = np.random.choice([0, 1], n_samples, p=[0.84, 0.16])
    partners = np.random.choice(['Yes', 'No'], n_samples)
    dependents = np.random.choice(['Yes', 'No'], n_samples)

    # Service usages
    phone_services = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
    # MultipleLines defaults to No if no phone service
    multiple_lines = np.where(phone_services == 'No', 'No phone service', np.random.choice(['Yes', 'No'], n_samples))
    internet_services = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.20])

    # Add-on services, 'No internet service' if no internet
    from functools import partial
    def decide_addon(prob_yes):
        return np.where(internet_services == 'No', 'No internet service', np.random.choice(['Yes', 'No'], n_samples, p=[prob_yes, 1.0 - prob_yes]))
    
    online_security = decide_addon(0.3)
    online_backup = decide_addon(0.4)
    device_protection = decide_addon(0.4)
    tech_support = decide_addon(0.3)
    streaming_tv = decide_addon(0.4)
    streaming_movies = decide_addon(0.4)

    # Billing and contract
    contracts = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.20, 0.25])
    paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
    payment_methods = np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n_samples)

    # Tenure: 0-72 months. Let's make it uniform to represent diverse lifetimes
    tenures = np.random.randint(0, 73, size=n_samples)

    # MonthlyCharges: 18 - 118
    # Base it slightly off internet service
    monthly_charges = np.zeros(n_samples)
    monthly_charges = np.where(internet_services == 'No', np.random.normal(20, 2, n_samples), monthly_charges)
    monthly_charges = np.where(internet_services == 'DSL', np.random.normal(60, 10, n_samples), monthly_charges)
    monthly_charges = np.where(internet_services == 'Fiber optic', np.random.normal(90, 15, n_samples), monthly_charges)
    monthly_charges = np.clip(monthly_charges, 18, 118)

    # TotalCharges = MonthlyCharges * tenure + some noise
    total_charges = monthly_charges * tenures + np.random.normal(0, 5, n_samples)
    total_charges = np.where(total_charges < 0, 0, total_charges)
    # Give some empty strings as a realistic artifact for total_charges when tenure is 0
    total_charges_str = np.where(tenures == 0, ' ', np.round(total_charges, 2).astype(str))

    # Churn Logic: Higher churn for lower tenure and higher monthly charges and month-to-month
    churn_prob = np.ones(n_samples) * 0.1
    churn_prob = np.where(tenures < 12, churn_prob + 0.25, churn_prob)
    churn_prob = np.where(monthly_charges > 70, churn_prob + 0.15, churn_prob)
    churn_prob = np.where(contracts == 'Month-to-month', churn_prob + 0.20, churn_prob - 0.10)
    churn_prob = np.where(tech_support == 'Yes', churn_prob - 0.15, churn_prob)
    churn_prob = np.where(internet_services == 'Fiber optic', churn_prob + 0.10, churn_prob)
    
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    churn = (np.random.rand(n_samples) < churn_prob).astype(int)
    churn_labels = ['Yes' if c == 1 else 'No' for c in churn]

    df = pd.DataFrame({
        'customerID': customer_ids,
        'gender': genders,
        'SeniorCitizen': senior_citizens,
        'Partner': partners,
        'Dependents': dependents,
        'tenure': tenures,
        'PhoneService': phone_services,
        'MultipleLines': multiple_lines,
        'InternetService': internet_services,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contracts,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_methods,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges_str,
        'Churn': churn_labels
    })

    # Save logic
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Dataset saved to {output_path}")

    return df

if __name__ == "__main__":
    generate_churn_dataset()
