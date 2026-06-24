import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)
# pyrefly: ignore [missing-import]
import joblib

def load_test_data(processed_dir="data/processed"):
    """Loads preprocessed test data."""
    x_test_path = os.path.join(processed_dir, "x_test.csv")
    y_test_path = os.path.join(processed_dir, "y_test.csv")
    
    if not os.path.exists(x_test_path) or not os.path.exists(y_test_path):
        raise FileNotFoundError("Processed testing files not found. Run preprocessing first.")
        
    X_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    
    return X_test, y_test

def evaluate_models(X_test, y_test, models_dir="models", figures_dir="reports/figures"):
    """
    Evaluates saved models on the test set, generates evaluation metrics,
    plots confusion matrices and ROC curves, and selects the best model.
    """
    os.makedirs(figures_dir, exist_ok=True)
    
    model_files = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Decision Tree': 'decision_tree.joblib',
        'Random Forest': 'random_forest.joblib'
    }
    
    results = {}
    predictions = {}
    probabilities = {}
    
    # 1. Calculate Metrics
    for model_name, file_name in model_files.items():
        model_path = os.path.join(models_dir, file_name)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {file_name} not found in {models_dir}. Run training first.")
        
        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        predictions[model_name] = y_pred
        probabilities[model_name] = y_prob
        
        results[model_name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        }
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(results).T
    print("\n" + "="*50)
    print("             MODEL COMPARISON RESULTS             ")
    print("="*50)
    print(results_df.round(4))
    print("="*50 + "\n")
    
    # Save metrics table to report folder
    os.makedirs("reports", exist_ok=True)
    results_df.to_csv("reports/model_comparison.csv", index=True)
    
    # 2. Plot Confusion Matrices side-by-side
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        cm = confusion_matrix(y_test, y_pred)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt="d", 
            cmap="Blues", 
            cbar=False,
            xticklabels=["Not Creditworthy", "Creditworthy"],
            yticklabels=["Not Creditworthy", "Creditworthy"],
            ax=ax
        )
        
        ax.set_title(f"{model_name}\nConfusion Matrix", weight='bold', pad=10)
        ax.set_ylabel("Actual Class")
        ax.set_xlabel("Predicted Class")
        
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "confusion_matrices.png"), dpi=300)
    plt.close()
    print("Confusion matrices plot saved successfully.")
    
    # 3. Plot ROC Curve comparison
    plt.figure(figsize=(8, 6))
    
    # Plot baseline random classifier
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess (AUC = 0.50)', alpha=0.7)
    
    colors = {
        'Logistic Regression': '#1f77b4',
        'Decision Tree': '#ff7f0e',
        'Random Forest': '#2ca02c'
    }
    
    for model_name, y_prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = results[model_name]['ROC-AUC']
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_val:.3f})", color=colors[model_name], linewidth=2)
        
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('ROC Curve Comparison', weight='bold', pad=15)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "roc_curve.png"), dpi=300)
    plt.close()
    print("ROC curve plot saved successfully.")
    
    # 4. Select Best Model
    # We select the model with the highest F1-Score, as it balances precision and recall
    # (crucial for credit scoring to avoid approving defaults while not rejecting too many good customers)
    best_model_name = results_df['F1-Score'].idxmax()
    best_model_f1 = results_df.loc[best_model_name, 'F1-Score']
    best_model_auc = results_df.loc[best_model_name, 'ROC-AUC']
    
    print(f"*** BEST MODEL SELECTED: {best_model_name} ***")
    print(f"   Reasoning: Highest F1-Score of {best_model_f1:.4f} (balances False Positives and False Negatives).")
    print(f"   ROC-AUC: {best_model_auc:.4f}")
    
    # Save the string name of the best model to a file so other modules know which to use
    with open(os.path.join(models_dir, "best_model_info.txt"), "w") as f:
        f.write(best_model_name)
        
    return results_df, best_model_name

if __name__ == "__main__":
    X_test, y_test = load_test_data()
    evaluate_models(X_test, y_test)
