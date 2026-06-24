import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import joblib

def load_prediction_assets(models_dir="models"):
    """Loads preprocessors and the best-performing trained model."""
    preprocessors_path = os.path.join(models_dir, "preprocessors.joblib")
    best_model_info_path = os.path.join(models_dir, "best_model_info.txt")
    
    if not os.path.exists(preprocessors_path) or not os.path.exists(best_model_info_path):
        raise FileNotFoundError("Assets not found. Run training and evaluation steps first.")
        
    # Load preprocessors
    preprocessors = joblib.load(preprocessors_path)
    
    # Identify and load the best model
    with open(best_model_info_path, "r") as f:
        best_model_name = f.read().strip()
        
    model_filenames = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Decision Tree': 'decision_tree.joblib',
        'Random Forest': 'random_forest.joblib'
    }
    
    model_path = os.path.join(models_dir, model_filenames[best_model_name])
    model = joblib.load(model_path)
    
    return preprocessors, model, best_model_name

def preprocess_single_record(customer_data, preprocessors):
    """
    Transforms a single customer input dictionary using the fitted training pipeline.
    """
    # Convert input dict to DataFrame
    df = pd.DataFrame([customer_data])
    
    # 1. Fill missing values (using saved training medians/modes)
    if 'AnnualIncome' not in df.columns or pd.isnull(df.loc[0, 'AnnualIncome']):
        df['AnnualIncome'] = preprocessors['income_median']
    if 'EmploymentStatus' not in df.columns or pd.isnull(df.loc[0, 'EmploymentStatus']):
        df['EmploymentStatus'] = preprocessors['emp_mode']
        
    # Fill any other potential missing columns with sensible defaults
    for col in preprocessors['numerical_cols']:
        if col not in df.columns or pd.isnull(df.loc[0, col]):
            df[col] = 0.0 # fallback default
    for col in preprocessors['categorical_cols']:
        if col not in df.columns or pd.isnull(df.loc[0, col]):
            df[col] = 'Unknown'
            
    # 2. Feature Engineering
    df['LoanToIncomeRatio'] = df['LoanAmount'] / df['AnnualIncome']
    df['IncomePerDependent'] = df['AnnualIncome'] / (df['NumberOfDependents'] + 1)
    
    # 3. Categorical encoding
    cat_encoded = preprocessors['encoder'].transform(df[preprocessors['categorical_cols']])
    encoded_feature_names = preprocessors['encoder'].get_feature_names_out(preprocessors['categorical_cols'])
    df_encoded = pd.DataFrame(cat_encoded, columns=encoded_feature_names)
    
    # 4. Numerical scaling
    scaled_num = preprocessors['scaler'].transform(df[preprocessors['numerical_cols']])
    df_scaled = pd.DataFrame(scaled_num, columns=preprocessors['numerical_cols'])
    
    # 5. Combine everything in the exact column order expected by the model
    df_binary = df[preprocessors['binary_cols']].reset_index(drop=True)
    df_final = pd.concat([df_scaled, df_binary, df_encoded], axis=1)
    
    # Reorder columns to match feature_names_out
    df_final = df_final[preprocessors['feature_names_out']]
    
    return df_final

def predict_customer_creditworthiness(customer_data, models_dir="models"):
    """
    Predicts if a new customer is creditworthy and evaluates risk category.
    """
    preprocessors, model, model_name = load_prediction_assets(models_dir)
    
    # Preprocess customer record
    df_processed = preprocess_single_record(customer_data, preprocessors)
    
    # Get model predictions
    prediction = model.predict(df_processed)[0]
    probability = model.predict_proba(df_processed)[0][1]
    
    # Assess Risk Profile
    # Probability represents the likelihood of being "Approved" (Creditworthy)
    # Risk is inversely related to this probability:
    # High approval probability -> Low default risk
    if probability >= 0.75:
        risk_level = "Low Risk (Approved)"
        verdict = "Approved"
    elif probability >= 0.50:
        risk_level = "Medium Risk (Approved with caution)"
        verdict = "Approved"
    elif probability >= 0.30:
        risk_level = "High Risk (Rejected)"
        verdict = "Rejected"
    else:
        risk_level = "Critical Risk (Rejected)"
        verdict = "Rejected"
        
    return {
        'Prediction': int(prediction),
        'Verdict': verdict,
        'ApprovalProbability': float(probability),
        'RiskLevel': risk_level,
        'ModelUsed': model_name
    }

if __name__ == "__main__":
    # Test with sample input
    sample_customer = {
        'Age': 34,
        'Education': 'Bachelor',
        'MaritalStatus': 'Married',
        'EmploymentStatus': 'Employed',
        'ExperienceYears': 8,
        'AnnualIncome': 72000.0,
        'CreditScore': 710,
        'DebtToIncomeRatio': 0.28,
        'LoanAmount': 120000.0,
        'NumberOfDependents': 2,
        'HasCreditCard': 1,
        'DelinquencyHistory': 'No Delinquency',
        'HomeOwnership': 'Mortgage'
    }
    
    print("Testing single customer prediction...")
    try:
        res = predict_customer_creditworthiness(sample_customer)
        print("\nPrediction Output:")
        for k, v in res.items():
            print(f"  {k}: {v}")
    except FileNotFoundError as e:
        print(f"Error: {e}. Please run the complete pipeline first (main.py).")
