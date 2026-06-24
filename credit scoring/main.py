import os
import sys
import pandas as pd

# Add the src directory to Python path if running from root
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.generate_data import generate_credit_dataset
from src.preprocess import preprocess_pipeline
from src.eda import generate_eda
from src.train import load_processed_data, train_models
from src.evaluate import load_test_data, evaluate_models
from src.predict import predict_customer_creditworthiness

def main():
    print("="*60)
    print("      STARTING CREDIT SCORING MACHINE LEARNING PIPELINE      ")
    print("="*60)
    
    # Step 1: Generate Synthetic Credit Dataset
    print("\n--- STEP 1: DATA GENERATION ---")
    os.makedirs("data/raw", exist_ok=True)
    raw_data_path = "data/raw/credit_data_raw.csv"
    
    raw_df = generate_credit_dataset(num_samples=5000, seed=42)
    raw_df.to_csv(raw_data_path, index=False)
    print(f"Raw dataset generated and saved to: {raw_data_path}")
    print(f"Shape: {raw_df.shape}")
    print(f"Duplicated rows: {raw_df.duplicated().sum()}")
    print("Missing values in raw dataset:")
    for col, count in raw_df.isnull().sum().items():
        if count > 0:
            print(f"  - {col}: {count}")
            
    # Step 2: Data Preprocessing & Feature Engineering
    print("\n--- STEP 2: PREPROCESSING & CLEANING ---")
    X_train, X_test, y_train, y_test = preprocess_pipeline(raw_data_path)
    print("Data cleaning, duplicate removal, imputation, and scaling complete.")
    
    # Step 3: Exploratory Data Analysis (EDA)
    print("\n--- STEP 3: RUNNING EXPLORATORY DATA ANALYSIS (EDA) ---")
    generate_eda("data/processed/x_train_eda.csv", "reports/figures")
    print("EDA plots created in reports/figures/:")
    print("  - reports/figures/correlation_heatmap.png")
    print("  - reports/figures/feature_distributions.png")
    print("  - reports/figures/categorical_impact.png")
    
    # Step 4: Model Training
    print("\n--- STEP 4: MODEL TRAINING ---")
    X_train_loaded, y_train_loaded = load_processed_data()
    train_models(X_train_loaded, y_train_loaded)
    
    # Step 5: Model Evaluation and Selection
    print("\n--- STEP 5: MODEL EVALUATION & COMPARISON ---")
    X_test_loaded, y_test_loaded = load_test_data()
    metrics_df, best_model = evaluate_models(X_test_loaded, y_test_loaded)
    print("Confusion matrices saved to reports/figures/confusion_matrices.png")
    print("ROC curve comparison saved to reports/figures/roc_curve.png")
    
    # Step 6: Prediction on New Customer Data
    print("\n--- STEP 6: INFERENCE ON NEW CUSTOMER PROFILES ---")
    
    # Profile A: Very creditworthy customer
    customer_a = {
        'Age': 42,
        'Education': 'Master',
        'MaritalStatus': 'Married',
        'EmploymentStatus': 'Employed',
        'ExperienceYears': 15,
        'AnnualIncome': 125000.0,
        'CreditScore': 780,
        'DebtToIncomeRatio': 0.15,
        'LoanAmount': 80000.0,
        'NumberOfDependents': 1,
        'HasCreditCard': 1,
        'DelinquencyHistory': 'No Delinquency',
        'HomeOwnership': 'Own'
    }
    
    # Profile B: High risk/low creditworthiness customer
    customer_b = {
        'Age': 24,
        'Education': 'High School',
        'MaritalStatus': 'Single',
        'EmploymentStatus': 'Unemployed',
        'ExperienceYears': 1,
        'AnnualIncome': 22000.0,
        'CreditScore': 420,
        'DebtToIncomeRatio': 0.75,
        'LoanAmount': 110000.0,
        'NumberOfDependents': 3,
        'HasCreditCard': 0,
        'DelinquencyHistory': 'Frequent Delinquent',
        'HomeOwnership': 'Rent'
    }
    
    print("\nPredicting Profile A (Strong applicant):")
    res_a = predict_customer_creditworthiness(customer_a)
    for k, v in res_a.items():
        print(f"  {k}: {v}")
        
    print("\nPredicting Profile B (High-risk applicant):")
    res_b = predict_customer_creditworthiness(customer_b)
    for k, v in res_b.items():
        print(f"  {k}: {v}")
        
    print("\n" + "="*60)
    print("      CREDIT SCORING ML PIPELINE COMPLETED SUCCESSFULLY      ")
    print("="*60)

if __name__ == "__main__":
    main()
