import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
# pyrefly: ignore [missing-import]
import joblib

def load_processed_data(processed_dir="data/processed"):
    """Loads preprocessed training data."""
    x_train_path = os.path.join(processed_dir, "x_train.csv")
    y_train_path = os.path.join(processed_dir, "y_train.csv")
    
    if not os.path.exists(x_train_path) or not os.path.exists(y_train_path):
        raise FileNotFoundError("Processed training files not found. Run preprocessing first.")
        
    X_train = pd.read_csv(x_train_path)
    # y_train is saved as a 1D dataframe, extract values
    y_train = pd.read_csv(y_train_path).values.ravel()
    
    return X_train, y_train

def train_models(X_train, y_train, models_dir="models"):
    """
    Trains Logistic Regression, Decision Tree, and Random Forest models
    and saves them to the models directory.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Logistic Regression
    print("Training Logistic Regression...")
    log_reg = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    log_reg.fit(X_train, y_train)
    joblib.dump(log_reg, os.path.join(models_dir, "logistic_regression.joblib"))
    
    # 2. Decision Tree Classifier
    print("Training Decision Tree...")
    # Limiting depth to prevent overfitting and make it interpretable
    dec_tree = DecisionTreeClassifier(max_depth=6, min_samples_split=10, random_state=42)
    dec_tree.fit(X_train, y_train)
    joblib.dump(dec_tree, os.path.join(models_dir, "decision_tree.joblib"))
    
    # 3. Random Forest Classifier
    print("Training Random Forest...")
    rand_forest = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
    rand_forest.fit(X_train, y_train)
    joblib.dump(rand_forest, os.path.join(models_dir, "random_forest.joblib"))
    
    print("All models trained and saved successfully.")
    return log_reg, dec_tree, rand_forest

if __name__ == "__main__":
    X_train, y_train = load_processed_data()
    train_models(X_train, y_train)
