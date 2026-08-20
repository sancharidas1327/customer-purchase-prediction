"""
Model Training & Evaluation Module for Customer Purchase Prediction
Trains 4 classification algorithms:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)

Evaluates accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and exports joblib models.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_processing import preprocess_data, generate_synthetic_dataset

def train_and_evaluate_all_models(data_path, models_dir, plots_dir):
    """Executes full model training, evaluation, plot generation, and serialization."""
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Load Data
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}. Generating dataset...")
        df = generate_synthetic_dataset(1000)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
        
    # 2. Preprocess & Split
    df_clean, X_scaled, y, scaler, imputer_num, label_encoder = preprocess_data(df, is_training=True)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Save Preprocessor Artifacts
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.joblib'))
    joblib.dump(imputer_num, os.path.join(models_dir, 'imputer.joblib'))
    joblib.dump(label_encoder, os.path.join(models_dir, 'label_encoder.joblib'))
    
    # 3. Define Classifiers
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        'K-Nearest Neighbors (KNN)': KNeighborsClassifier(n_neighbors=7)
    }
    
    results = {}
    trained_models = {}
    confusion_matrices = {}
    roc_data = {}
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'Accuracy': float(acc),
            'Precision': float(prec),
            'Recall': float(rec),
            'F1_Score': float(f1),
            'ROC_AUC': float(auc)
        }
        
        trained_models[name] = model
        confusion_matrices[name] = cm
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        
        # Save model object
        safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        joblib.dump(model, os.path.join(models_dir, f'{safe_name}.joblib'))
        
    # Determine best model based on F1-Score
    best_model_name = max(results, key=lambda k: results[k]['F1_Score'])
    
    best_info = {
        'best_model': best_model_name,
        'metrics_summary': results,
        'feature_names': list(X_scaled.columns),
        'total_samples': len(df),
        'train_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    with open(os.path.join(models_dir, 'best_model_info.json'), 'w') as f:
        json.dump(best_info, f, indent=4)
        
    # Save best model separately as best_model.joblib for fast server loading
    best_safe_name = best_model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(trained_models[best_model_name], os.path.join(models_dir, 'best_model.joblib'))
    
    # 4. Generate Visualization Plots
    
    # A. Confusion Matrices Grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Confusion Matrices Comparison', fontsize=18, fontweight='bold', color='#0f172a')
    
    for idx, (name, cm) in enumerate(confusion_matrices.items()):
        ax = axes[idx // 2, idx % 2]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['Not Purchase', 'Purchase'],
                    yticklabels=['Not Purchase', 'Purchase'],
                    annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(f'{name}\n(Acc: {results[name]["Accuracy"]:.2%}, F1: {results[name]["F1_Score"]:.2%})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # B. Model Metrics Comparison Bar Chart
    results_df = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    df_melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=df_melted, x='Model', y='Score', hue='Metric', palette='viridis')
    plt.title('Classification Algorithms Performance Comparison', fontsize=16, fontweight='bold')
    plt.ylim(0, 1.05)
    plt.ylabel('Metric Score (0 - 1.0)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h + 0.01),
                        ha='center', va='bottom', fontsize=9, rotation=0)
                        
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # C. ROC Curves Comparison
    plt.figure(figsize=(9, 7))
    colors = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
    
    for idx, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', color=colors[idx], linewidth=2.5)
        
    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.50)', linewidth=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=15, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Model training & evaluation complete.")
    print(f"Best performing model: {best_model_name} (F1-Score: {results[best_model_name]['F1_Score']:.2%})")
    return results

if __name__ == '__main__':
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_dir, 'data', 'customer_purchase_data.csv')
    models_dir = os.path.join(project_dir, 'models')
    plots_dir = os.path.join(project_dir, 'static', 'plots')
    
    train_and_evaluate_all_models(data_path, models_dir, plots_dir)
