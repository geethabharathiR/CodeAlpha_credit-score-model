import os
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns

def set_style():
    """Applies clean, premium aesthetics for visualization."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.titlesize': 16,
        'figure.dpi': 150
    })
    # Set custom color palette for binary classification
    # Approved (Creditworthy): Soft Teal (#2ca02c or #17a2b8)
    # Not Approved (Not Creditworthy): Soft Salmon (#d62728 or #dc3545)
    return {0: '#dc3545', 1: '#17a2b8'}

def plot_correlation_heatmap(df, save_dir):
    """Generates and saves a correlation heatmap for numerical variables."""
    plt.figure(figsize=(10, 8))
    
    numerical_cols = [
        'Age', 'ExperienceYears', 'AnnualIncome', 'CreditScore', 
        'DebtToIncomeRatio', 'LoanAmount', 'NumberOfDependents',
        'LoanToIncomeRatio', 'IncomePerDependent', 'CreditApproved'
    ]
    
    # Filter columns that are in df
    cols_to_corr = [c for c in numerical_cols if c in df.columns]
    
    corr_matrix = df[cols_to_corr].corr()
    
    # Generate mask for the upper triangle
    # pyrefly: ignore [missing-import]
    import numpy as np
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, 
        mask=mask,
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        vmin=-1, 
        vmax=1, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8}
    )
    
    plt.title("Correlation Matrix of Numerical Features & Target", pad=20, weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "correlation_heatmap.png"), dpi=300)
    plt.close()
    print("Correlation heatmap saved successfully.")

def plot_feature_distributions(df, colors, save_dir):
    """Plots and saves distributions of key numerical features split by credit approval status."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    features = [
        ('CreditScore', 'Credit Score Distribution', 'Credit Score'),
        ('AnnualIncome', 'Annual Income Distribution ($)', 'Annual Income ($)'),
        ('DebtToIncomeRatio', 'Debt-to-Income Ratio Distribution', 'Debt-to-Income Ratio'),
        ('Age', 'Age Distribution', 'Age (Years)')
    ]
    
    for idx, (col, title, xlabel) in enumerate(features):
        ax = axes[idx]
        # Using kdeplot for smooth density representation
        sns.kdeplot(
            data=df, 
            x=col, 
            hue='CreditApproved', 
            palette=colors,
            fill=True, 
            common_norm=False, 
            alpha=0.5, 
            linewidth=2,
            ax=ax
        )
        
        ax.set_title(title, weight='bold', pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        
        # Customize legends
        legend = ax.get_legend()
        if legend:
            legend.set_title("Creditworthy")
            labels = ["No", "Yes"]
            for t, l in zip(legend.texts, labels):
                t.set_text(l)
                
    plt.suptitle("Distributions of Key Financial and Demographic Features", weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "feature_distributions.png"), dpi=300)
    plt.close()
    print("Feature distributions plot saved successfully.")

def plot_categorical_relations(df, colors, save_dir):
    """Generates bar charts of credit approval ratios for categorical features."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    cat_features = [
        ('HomeOwnership', 'Home Ownership Status'),
        ('EmploymentStatus', 'Employment Status'),
        ('DelinquencyHistory', 'Delinquency History')
    ]
    
    for idx, (col, title) in enumerate(cat_features):
        ax = axes[idx]
        
        # Calculate approval rate per category
        approval_rates = df.groupby(col)['CreditApproved'].mean().reset_index()
        # Sort values for visual readability
        approval_rates = approval_rates.sort_values(by='CreditApproved', ascending=False)
        
        # Plot using barplot
        sns.barplot(
            data=approval_rates, 
            x=col, 
            y='CreditApproved', 
            palette='Blues_r', 
            ax=ax,
            hue=col,
            legend=False
        )
        
        ax.set_title(f"Approval Rate by {title}", weight='bold', pad=12)
        ax.set_xlabel(col)
        ax.set_ylabel("Approval Rate (Proportion)")
        ax.set_ylim(0, 1.0)
        
        # Annotate bars with exact percentages
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(
                f'{height:.1%}',
                (p.get_x() + p.get_width() / 2., height + 0.02),
                ha='center', va='bottom', fontsize=10, weight='semibold'
            )
            
    plt.suptitle("Impact of Categorical Attributes on Credit Approvals", weight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "categorical_impact.png"), dpi=300)
    plt.close()
    print("Categorical impact plots saved successfully.")

def generate_eda(eda_data_path, save_dir="reports/figures"):
    """Main execution function for EDA."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Load raw/unscaled data containing all target indicators
    if not os.path.exists(eda_data_path):
        raise FileNotFoundError(f"EDA source data not found at {eda_data_path}. Ensure preprocessing step is completed.")
        
    df = pd.read_csv(eda_data_path)
    
    colors = set_style()
    plot_correlation_heatmap(df, save_dir)
    plot_feature_distributions(df, colors, save_dir)
    plot_categorical_relations(df, colors, save_dir)
    
    print(f"All EDA visualizations generated and saved in: {save_dir}")

if __name__ == "__main__":
    generate_eda("data/processed/x_train_eda.csv")
