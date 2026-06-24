import os
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd

def generate_credit_dataset(num_samples=5000, seed=42):
    """
    Generates a realistic synthetic dataset for credit scoring,
    including engineered feature dependencies, missing values, and duplicate rows.
    """
    np.random.seed(seed)
    
    # 1. Customer IDs
    customer_ids = [f"CUST{i:04d}" for i in range(1, num_samples + 1)]
    
    # 2. Demographics and basic attributes
    age = np.random.randint(18, 76, size=num_samples)
    
    # Education level and marital status
    education_opts = ['High School', 'Bachelor', 'Master', 'PhD']
    education_probs = [0.30, 0.45, 0.20, 0.05]
    education = np.random.choice(education_opts, size=num_samples, p=education_probs)
    
    marital_opts = ['Single', 'Married', 'Divorced', 'Widowed']
    marital_probs = [0.40, 0.45, 0.12, 0.03]
    marital = np.random.choice(marital_opts, size=num_samples, p=marital_probs)
    
    # Employment Status: correlated with age
    employment = []
    for a in age:
        if a < 22:
            # Younger individuals more likely to be unemployed
            opts = ['Employed', 'Self-Employed', 'Unemployed']
            probs = [0.50, 0.10, 0.40]
        elif a > 65:
            # Older individuals more likely to be retired
            opts = ['Employed', 'Self-Employed', 'Retired', 'Unemployed']
            probs = [0.10, 0.05, 0.80, 0.05]
        else:
            opts = ['Employed', 'Self-Employed', 'Unemployed']
            probs = [0.80, 0.15, 0.05]
        employment.append(np.random.choice(opts, p=probs))
    employment = np.array(employment)
    
    # Experience Years: correlated with age and employment status
    experience = []
    for i in range(num_samples):
        emp = employment[i]
        a = age[i]
        if emp in ['Unemployed', 'Retired'] and a < 30:
            exp = np.random.randint(0, max(1, a - 18))
        elif emp == 'Retired':
            exp = np.random.randint(20, max(21, a - 18))
        else:
            exp = np.random.randint(max(0, a - 25), max(1, a - 18))
        experience.append(exp)
    experience = np.array(experience)
    
    # 3. Financial attributes
    # Annual Income: correlated with age, experience, and education
    income_base = 20000
    income = []
    for i in range(num_samples):
        edu_mult = {'High School': 1.0, 'Bachelor': 1.4, 'Master': 1.8, 'PhD': 2.2}[education[i]]
        exp_mult = 1.0 + (experience[i] * 0.03)
        inc = (income_base * edu_mult * exp_mult) + np.random.normal(5000, 3000)
        # Ensure income is positive and has a realistic floor
        income.append(max(15000, round(inc, 2)))
    income = np.array(income)
    
    # Credit Score (300 - 850)
    credit_score = np.random.normal(650, 80, size=num_samples)
    credit_score = np.clip(credit_score, 300, 850).astype(int)
    
    # Debt to Income Ratio (0.05 to 0.95)
    debt_to_income = np.random.beta(2, 5, size=num_samples) # Skewed lower (most people have reasonable DTI)
    debt_to_income = np.clip(debt_to_income * 1.1, 0.05, 0.95)
    
    # Loan Amount (correlated with income)
    loan_amount = []
    for inc in income:
        # Loan amounts range from 0.5x to 4.5x annual income
        mult = np.random.uniform(0.5, 4.5)
        loan_amount.append(round(inc * mult, 2))
    loan_amount = np.array(loan_amount)
    
    # Number of Dependents
    dependents = np.random.choice([0, 1, 2, 3, 4, 5], size=num_samples, p=[0.4, 0.25, 0.2, 0.1, 0.04, 0.01])
    
    # Has Credit Card (0 or 1)
    has_credit_card = np.random.choice([0, 1], size=num_samples, p=[0.2, 0.8])
    
    # Delinquency History
    delinquency_opts = ['No Delinquency', 'Past Delinquent', 'Frequent Delinquent']
    delinquency_probs = [0.85, 0.12, 0.03]
    delinquency = np.random.choice(delinquency_opts, size=num_samples, p=delinquency_probs)
    
    # Home Ownership
    home_opts = ['Own', 'Rent', 'Mortgage']
    home_probs = [0.25, 0.35, 0.40]
    home_ownership = np.random.choice(home_opts, size=num_samples, p=home_probs)
    
    # 4. Generate Target Class: CreditApproved (0 or 1)
    # We build a logistic combination of variables with some noise
    credit_score_norm = (credit_score - 300) / 550
    income_norm = (income - 15000) / 250000
    exp_norm = experience / 45
    
    delinq_penalty = np.select(
        [delinquency == 'Frequent Delinquent', delinquency == 'Past Delinquent'],
        [2.5, 0.8],
        default=0.0
    )
    
    emp_penalty = np.select(
        [employment == 'Unemployed'],
        [1.2],
        default=0.0
    )
    
    loan_to_income = loan_amount / income
    
    # Logit formula
    logit = (
        -1.2 
        + 5.0 * credit_score_norm 
        + 1.8 * income_norm 
        - 3.5 * debt_to_income 
        + 1.2 * exp_norm 
        - delinq_penalty 
        - emp_penalty 
        - 1.5 * np.clip(loan_to_income, 0, 5)
        + np.random.normal(0, 0.6, size=num_samples)
    )
    
    # Probability and classification
    prob = 1 / (1 + np.exp(-logit))
    credit_approved = (prob >= 0.5).astype(int)
    
    # Assemble DataFrame
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Age': age,
        'Education': education,
        'MaritalStatus': marital,
        'EmploymentStatus': employment,
        'ExperienceYears': experience,
        'AnnualIncome': income,
        'CreditScore': credit_score,
        'DebtToIncomeRatio': debt_to_income,
        'LoanAmount': loan_amount,
        'NumberOfDependents': dependents,
        'HasCreditCard': has_credit_card,
        'DelinquencyHistory': delinquency,
        'HomeOwnership': home_ownership,
        'CreditApproved': credit_approved
    })
    
    # 5. Inject Missing Values (NaNs) into:
    # - AnnualIncome (5% NaNs)
    # - EmploymentStatus (5% NaNs)
    nan_income_indices = np.random.choice(df.index, size=int(num_samples * 0.05), replace=False)
    df.loc[nan_income_indices, 'AnnualIncome'] = np.nan
    
    nan_emp_indices = np.random.choice(df.index, size=int(num_samples * 0.05), replace=False)
    df.loc[nan_emp_indices, 'EmploymentStatus'] = np.nan
    
    # 6. Inject Duplicates (duplicate 100 rows)
    duplicate_indices = np.random.choice(df.index, size=100, replace=False)
    df_dup = df.loc[duplicate_indices].copy()
    # Randomly change CustomerID or keep it to simulate true duplicate entries
    # We keep it identical to simulate exact duplicate entries
    df = pd.concat([df, df_dup], ignore_index=True)
    
    # Shuffle dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    # Ensure data directory exists
    os.makedirs("data/raw", exist_ok=True)
    
    # Generate and save dataset
    print("Generating synthetic credit scoring dataset...")
    df = generate_credit_dataset(num_samples=5000, seed=42)
    raw_path = "data/raw/credit_data_raw.csv"
    df.to_csv(raw_path, index=False)
    
    print(f"Dataset generated successfully and saved to: {raw_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of duplicates in generated data: {df.duplicated().sum()}")
    print("Missing values in generated data:")
    print(df.isnull().sum())
