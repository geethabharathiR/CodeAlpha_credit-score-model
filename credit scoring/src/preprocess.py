import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# pyrefly: ignore [missing-import]
import joblib

def load_data(filepath):
    """Loads raw dataset from CSV."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found at {filepath}")
    return pd.read_csv(filepath)

def clean_data(df):
    """Removes duplicate records from the dataset."""
    initial_rows = len(df)
    df_cleaned = df.drop_duplicates().reset_index(drop=True)
    removed_duplicates = initial_rows - len(df_cleaned)
    print(f"Removed {removed_duplicates} duplicate rows. Remaining rows: {len(df_cleaned)}")
    return df_cleaned

def preprocess_pipeline(raw_data_path, processed_dir="data/processed", models_dir="models"):
    """
    Executes complete preprocessing workflow:
    - Load and clean data
    - Split into Train and Test
    - Impute missing values using training statistics (to avoid leakage)
    - Feature engineering (LoanToIncomeRatio, IncomePerDependent)
    - Encode categorical variables
    - Scale numerical variables
    - Save preprocessors and processed data split
    """
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Load and clean
    df = load_data(raw_data_path)
    df = clean_data(df)
    
    # 2. Separate Features (X) and Target (y)
    # CustomerID is just an identifier, drop it
    X = df.drop(columns=['CustomerID', 'CreditApproved'])
    y = df['CreditApproved']
    
    # 3. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Reset index for safe modifications
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    # 4. Handle Missing Values (Imputation based on train statistics)
    # Median for AnnualIncome
    income_median = X_train['AnnualIncome'].median()
    X_train['AnnualIncome'] = X_train['AnnualIncome'].fillna(income_median)
    X_test['AnnualIncome'] = X_test['AnnualIncome'].fillna(income_median)
    
    # Mode for EmploymentStatus
    emp_mode = X_train['EmploymentStatus'].mode()[0]
    X_train['EmploymentStatus'] = X_train['EmploymentStatus'].fillna(emp_mode)
    X_test['EmploymentStatus'] = X_test['EmploymentStatus'].fillna(emp_mode)
    
    # 5. Feature Engineering
    # LoanToIncomeRatio
    X_train['LoanToIncomeRatio'] = X_train['LoanAmount'] / X_train['AnnualIncome']
    X_test['LoanToIncomeRatio'] = X_test['LoanAmount'] / X_test['AnnualIncome']
    
    # IncomePerDependent
    X_train['IncomePerDependent'] = X_train['AnnualIncome'] / (X_train['NumberOfDependents'] + 1)
    X_test['IncomePerDependent'] = X_test['AnnualIncome'] / (X_test['NumberOfDependents'] + 1)
    
    # Identify feature types
    categorical_cols = ['Education', 'MaritalStatus', 'EmploymentStatus', 'DelinquencyHistory', 'HomeOwnership']
    numerical_cols = [
        'Age', 'ExperienceYears', 'AnnualIncome', 'CreditScore', 
        'DebtToIncomeRatio', 'LoanAmount', 'NumberOfDependents',
        'LoanToIncomeRatio', 'IncomePerDependent'
    ]
    binary_cols = ['HasCreditCard']
    
    # 6. Encode Categorical variables
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_train_encoded = encoder.fit_transform(X_train[categorical_cols])
    X_test_encoded = encoder.transform(X_test[categorical_cols])
    
    # Get encoded feature names
    encoded_feature_names = encoder.get_feature_names_out(categorical_cols)
    X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=encoded_feature_names)
    X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=encoded_feature_names)
    
    # 7. Scale Numerical variables
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled = scaler.transform(X_test[numerical_cols])
    
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=numerical_cols)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=numerical_cols)
    
    # 8. Reconstruct Train and Test DataFrames
    # Combine Scaled Numerical, Binary features, and Encoded Categorical features
    X_train_final = pd.concat([X_train_scaled_df, X_train[binary_cols], X_train_encoded_df], axis=1)
    X_test_final = pd.concat([X_test_scaled_df, X_test[binary_cols], X_test_encoded_df], axis=1)
    
    print(f"Final preprocessed feature count: {X_train_final.shape[1]}")
    
    # 9. Save Datasets
    X_train_final.to_csv(os.path.join(processed_dir, "x_train.csv"), index=False)
    X_test_final.to_csv(os.path.join(processed_dir, "x_test.csv"), index=False)
    y_train.to_csv(os.path.join(processed_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(processed_dir, "y_test.csv"), index=False)
    
    # Save unscaled version of X_train for EDA purposes (including imputed values)
    X_train_eda = X_train.copy()
    X_train_eda['CreditApproved'] = y_train
    X_train_eda.to_csv(os.path.join(processed_dir, "x_train_eda.csv"), index=False)
    
    # 10. Save Preprocessing Objects for Inference
    preprocessors = {
        'income_median': income_median,
        'emp_mode': emp_mode,
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols,
        'binary_cols': binary_cols,
        'encoder': encoder,
        'scaler': scaler,
        'feature_names_out': list(X_train_final.columns)
    }
    joblib.dump(preprocessors, os.path.join(models_dir, "preprocessors.joblib"))
    print(f"Preprocessors and datasets saved. Final features: {list(X_train_final.columns[:5])}...")
    
    return X_train_final, X_test_final, y_train, y_test

if __name__ == "__main__":
    raw_path = "data/raw/credit_data_raw.csv"
    if not os.path.exists(raw_path):
        print(f"Raw data file not found at {raw_path}. Generating data first...")
        from generate_data import generate_credit_dataset
        os.makedirs("data/raw", exist_ok=True)
        df = generate_credit_dataset(num_samples=5000, seed=42)
        df.to_csv(raw_path, index=False)
        
    preprocess_pipeline(raw_path)
