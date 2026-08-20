"""
Data Processing Module for Customer Purchase Prediction
Handles data generation, loading, missing value imputation, categorical encoding, feature scaling, and train-test splitting.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

def generate_synthetic_dataset(n_samples=1000, random_state=42):
    """Generates a realistic online customer dataset with demographic & behavioral features."""
    np.random.seed(random_state)
    
    # 1. Demographics & Behavior
    age = np.random.randint(18, 70, size=n_samples)
    gender = np.random.choice(['Male', 'Female'], size=n_samples, p=[0.48, 0.52])
    annual_income = np.random.normal(65, 25, size=n_samples).clip(15, 150).round(1)
    spending_score = np.random.randint(1, 101, size=n_samples)
    previous_purchases = np.random.poisson(lam=4, size=n_samples).clip(0, 20)
    time_spent = np.random.exponential(scale=25, size=n_samples).clip(2, 120).round(1)
    site_visits = np.random.randint(1, 25, size=n_samples)
    
    # 2. Logistic decision model for target 'Purchased' (with realistic noise)
    z = (
        -4.2 
        + 0.02 * (age - 35)
        + 0.035 * annual_income
        + 0.04 * spending_score
        + 0.25 * previous_purchases
        + 0.03 * time_spent
        + 0.1 * site_visits
        + np.random.normal(0, 1.2, size=n_samples)
    )
    
    purchase_prob = 1 / (1 + np.exp(-z))
    purchased = (purchase_prob >= 0.5).astype(int)
    
    df = pd.DataFrame({
        'Customer_ID': [f'CUST-{1000+i}' for i in range(n_samples)],
        'Age': age,
        'Gender': gender,
        'Annual_Income_k$': annual_income,
        'Spending_Score_1to100': spending_score,
        'Previous_Purchases': previous_purchases,
        'Time_Spent_Minutes': time_spent,
        'Site_Visits': site_visits,
        'Purchased': purchased
    })
    
    # Inject ~2% missing values in Age and Annual_Income to demonstrate imputation
    missing_indices_age = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    missing_indices_income = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    
    df.loc[missing_indices_age, 'Age'] = np.nan
    df.loc[missing_indices_income, 'Annual_Income_k$'] = np.nan
    
    return df

def preprocess_data(df, is_training=True, scaler=None, imputer_num=None, label_encoder=None):
    """
    Preprocesses the dataset:
    - Imputes missing values
    - Encodes categorical variables
    - Scales numerical features
    """
    df_clean = df.copy()
    
    num_cols = ['Age', 'Annual_Income_k$', 'Spending_Score_1to100', 
                'Previous_Purchases', 'Time_Spent_Minutes', 'Site_Visits']
    
    # 1. Imputation
    if is_training:
        imputer_num = SimpleImputer(strategy='median')
        df_clean[num_cols] = imputer_num.fit_transform(df_clean[num_cols])
    else:
        df_clean[num_cols] = imputer_num.transform(df_clean[num_cols])
        
    # 2. Categorical Encoding
    if is_training:
        label_encoder = LabelEncoder()
        df_clean['Gender_Encoded'] = label_encoder.fit_transform(df_clean['Gender'])
    else:
        df_clean['Gender_Encoded'] = label_encoder.transform(df_clean['Gender'])
        
    # Feature list for modeling
    X_cols = num_cols + ['Gender_Encoded']
    X = df_clean[X_cols]
    
    # 3. Scaling
    if is_training:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
        
    X_scaled_df = pd.DataFrame(X_scaled, columns=X_cols, index=df_clean.index)
    
    if is_training:
        y = df_clean['Purchased']
        return df_clean, X_scaled_df, y, scaler, imputer_num, label_encoder
    else:
        return df_clean, X_scaled_df

if __name__ == '__main__':
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    raw_df = generate_synthetic_dataset(1000)
    csv_path = os.path.join(data_dir, 'customer_purchase_data.csv')
    raw_df.to_csv(csv_path, index=False)
    print(f"Dataset generated with {len(raw_df)} rows and saved to {csv_path}")
