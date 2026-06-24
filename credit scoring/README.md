# Credit Scoring Classifier ML Project

An end-to-end Python-based Machine Learning pipeline to predict an individual's creditworthiness based on historical demographic and financial data. 

The project trains multiple classification models (Logistic Regression, Decision Tree, and Random Forest), evaluates them across key performance metrics, selects the best model, and runs inference on new customer profiles.

---

## 📁 Project Structure

```
credit_scoring/
│
├── data/
│   ├── raw/                          # Raw dataset containing duplicates and missing values
│   │   └── credit_data_raw.csv
│   └── processed/                    # Cleaned, encoded, and scaled train/test splits
│       ├── x_train.csv
│       ├── x_test.csv
│       ├── y_train.csv
│       ├── y_test.csv
│       └── x_train_eda.csv           # Unscaled dataset with imputed values (for plotting)
│
├── reports/
│   ├── model_comparison.csv          # Evaluation metrics CSV output
│   └── figures/                      # Saved charts and visualization files
│       ├── correlation_heatmap.png
│       ├── feature_distributions.png
│       ├── categorical_impact.png
│       ├── confusion_matrices.png
│       └── roc_curve.png
│
├── src/
│   ├── __init__.py
│   ├── generate_data.py              # Script to generate realistic synthetic credit data
│   ├── preprocess.py                 # Imputing, duplicate cleanup, encoding, scaling
│   ├── eda.py                        # Exploratory Data Analysis plotting utility
│   ├── train.py                      # Trains LR, DT, and RF models
│   ├── evaluate.py                   # Compares model metrics and plots evaluations
│   └── predict.py                    # Inference script for scoring new clients
│
├── models/                           # Directory containing saved binary objects
│   ├── preprocessors.joblib          # Pickled Column Encoder/Scaler & Imputation statistics
│   ├── logistic_regression.joblib    # Trained Logistic Regression model
│   ├── decision_tree.joblib          # Trained Decision Tree model
│   ├── random_forest.joblib          # Trained Random Forest model
│   └── best_model_info.txt           # Name of the selected best-performing model
│
├── app.py                            # Flask application server and REST API
├── static/                           # Web static assets folder
│   └── index.html                    # Single Page Application dashboard UI
├── main.py                           # Master orchestration file running the entire pipeline
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation (This file)
```

---

## ⚡ Quick Start

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Install Dependencies
Install requirements via `pip`:
```bash
pip install -r requirements.txt
```

### 3. Run the Pipeline
Run the master script to generate data, preprocess, generate EDA plots, train models, compare performance, and run test predictions:
```bash
python main.py
```

### 4. Launch the Web Dashboard
Run the following command to start the interactive Flask web application:
```bash
python app.py
```
This will spin up a local server. You can access it in your browser at `http://127.0.0.1:5000`.

---

## 🛠️ Machine Learning Pipeline Details

### 1. Raw Data & Cleaning
The dataset is synthetic, containing 5,100 records representing credit applicants with attributes such as `Age`, `AnnualIncome`, `CreditScore`, `EmploymentStatus`, `DebtToIncomeRatio`, and `LoanAmount`. 
To model a real-world scenario, we intentionally injected:
* **Duplicates**: 100 exact duplicates.
* **Missing Values**: ~5% missing values in `AnnualIncome` (numerical) and `EmploymentStatus` (categorical).

The preprocessing script (`src/preprocess.py`) cleans the data:
* **Duplicate Cleanup**: Exact duplicate rows are detected and removed.
* **Imputation**: Numerical columns are imputed using the **median** of the training set. Categorical columns are imputed using the **mode** (most frequent class) of the training set. (Note: These values are calculated strictly on the training set to prevent data leakage).

### 2. Feature Engineering
We engineered two new domain-specific features:
* **LoanToIncomeRatio**: `LoanAmount / AnnualIncome` (indicator of leverage).
* **IncomePerDependent**: `AnnualIncome / (NumberOfDependents + 1)` (measures disposable income available per household member).

### 3. Encoding & Scaling
* **Categorical Encoding**: Columns (`Education`, `MaritalStatus`, `EmploymentStatus`, `DelinquencyHistory`, `HomeOwnership`) are encoded via **One-Hot Encoding**.
* **Feature Scaling**: Numerical columns are scaled using **StandardScaler** (Standardization to mean=0, std=1). Binary indicators (e.g. `HasCreditCard`) are kept in their original format.

---

## 📊 Evaluation & Model Comparison

After preprocessing, the models are trained on the training split (80%) and evaluated on the test split (20%). The performance summary is below:

| Classifier Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9470** | **0.8671** | **0.8107** | **0.8379** | **0.9814** |
| **Decision Tree** | 0.9020 | 0.6859 | 0.7751 | 0.7278 | 0.9251 |
| **Random Forest** | 0.9220 | 0.8421 | 0.6627 | 0.7417 | 0.9704 |

### 🏆 Best Model Selection
**Logistic Regression** is selected as the best-performing model with an **F1-Score of 0.8379** and an **ROC-AUC of 0.9814**.
In credit risk, we look to balance:
1. **Precision** (avoiding false positives: predicting a client is creditworthy when they will actually default).
2. **Recall** (avoiding false negatives: rejecting creditworthy clients, leading to loss of potential interest revenue).

Thus, the **F1-Score** is the optimal metric to select the best model. 

---

## 📈 Visualizations
All charts are automatically exported to the `reports/figures/` directory:
1. **`correlation_heatmap.png`**: Shows linear dependencies of features with the `CreditApproved` target variable.
2. **`feature_distributions.png`**: Visualizes age, income, debt-to-income ratio, and credit score distributions split by creditworthiness status.
3. **`categorical_impact.png`**: Shows the proportion of approvals per category (e.g. Renters vs. Mortgage holders).
4. **`confusion_matrices.png`**: Multi-panel visualization comparing the true positives, false positives, true negatives, and false negatives of the three models.
5. **`roc_curve.png`**: Compares the Receiver Operating Characteristic curves of all classifiers.

---

## 🔮 Inference Demo (Predicting New Customers)

The `src/predict.py` script utilizes the saved preprocessing pipeline and selected classifier to perform inference. 

Running the script inputs two testing scenarios:
* **Profile A (Strong Applicant)**: Age 42, Master's Degree, Married, Employed 15 years, $125k Income, Credit Score 780, DTI 0.15, Mortgage holder.
  * **Verdict**: **Approved**
  * **Approval Probability**: 98.52%
  * **Risk Assessment**: Low Risk (Approved)
* **Profile B (High-Risk Applicant)**: Age 24, High School Degree, Single, Unemployed, 1 year experience, $22k Income, Credit Score 420, DTI 0.75, Renter, Frequent Delinquencies.
  * **Verdict**: **Rejected**
  * **Approval Probability**: ~0%
  * **Risk Assessment**: Critical Risk (Rejected)
