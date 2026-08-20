"""
Exploratory Data Analysis (EDA) Module
Generates statistical summaries, insights, and high-resolution visualization plots.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Set global aesthetic theme
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
sns.set_theme(style="darkgrid")

def generate_eda_visualizations(df, output_dir):
    """Generates and saves all project EDA charts as high-res PNG files."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Fill missing values temporarily for EDA visualization
    df_eda = df.copy()
    df_eda['Age'] = df_eda['Age'].fillna(df_eda['Age'].median())
    df_eda['Annual_Income_k$'] = df_eda['Annual_Income_k$'].fillna(df_eda['Annual_Income_k$'].median())
    
    # Color palette
    palette = {0: '#ff5964', 1: '#35a7ff'}
    
    # 1. Feature Distributions
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Customer Feature Distributions by Purchase Target', fontsize=18, fontweight='bold', color='#1e293b')
    
    features = ['Age', 'Annual_Income_k$', 'Spending_Score_1to100', 'Previous_Purchases', 'Time_Spent_Minutes', 'Site_Visits']
    for idx, feature in enumerate(features):
        ax = axes[idx // 3, idx % 3]
        sns.histplot(data=df_eda, x=feature, hue='Purchased', kde=True, ax=ax, palette=palette, alpha=0.6, element="step")
        ax.set_title(f'Distribution of {feature.replace("_", " ")}', fontsize=12, fontweight='semibold')
        ax.set_xlabel(feature.replace("_", " "))
        ax.set_ylabel('Count')
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Correlation Heatmap
    num_df = df_eda.select_dtypes(include=[np.number]).drop(columns=['Customer_ID'], errors='ignore')
    plt.figure(figsize=(10, 8))
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='Blues', vmin=-1, vmax=1,
                linewidths=1, square=True, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Income vs Spending Score Scatter
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df_eda, 
        x='Annual_Income_k$', 
        y='Spending_Score_1to100', 
        hue='Purchased', 
        style='Gender',
        palette=palette, 
        s=80, 
        alpha=0.85
    )
    plt.title('Annual Income vs Spending Score by Purchase Status', fontsize=15, fontweight='bold')
    plt.xlabel('Annual Income (k$)', fontsize=12)
    plt.ylabel('Spending Score (1-100)', fontsize=12)
    plt.legend(title='Purchased / Gender', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'income_vs_spending.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Gender vs Purchase Distribution
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df_eda, x='Gender', hue='Purchased', palette=palette)
    plt.title('Purchase Counts by Gender', fontsize=14, fontweight='bold')
    plt.xlabel('Gender', fontsize=12)
    plt.ylabel('Customer Count', fontsize=12)
    
    # Add count annotations
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{int(height)}',
                        (p.get_x() + p.get_width() / 2., height / 2),
                        ha='center', va='center', fontsize=11, color='white', fontweight='bold')
                        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gender_purchase_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"EDA visualizations saved successfully in '{output_dir}'.")

if __name__ == '__main__':
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_dir, 'data', 'customer_purchase_data.csv')
    plots_path = os.path.join(project_dir, 'static', 'plots')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        generate_eda_visualizations(df, plots_path)
    else:
        print("Dataset not found! Run data_processing.py first.")
