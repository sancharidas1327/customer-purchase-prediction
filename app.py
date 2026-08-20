"""
Flask Web Application Backend Server
Serves the ML Purchase Prediction Web Dashboard & REST API.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

from src.db_manager import DatabaseManager
from src.data_processing import preprocess_data

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, 'models')
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
DB_PATH = os.path.join(PROJECT_DIR, 'database', 'customer_data.db')

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_DIR, 'templates'),
    static_folder=os.path.join(PROJECT_DIR, 'static'),
    static_url_path='/static'
)

# Initialize DB Manager
db = DatabaseManager(DB_PATH)

# Load Saved Artifacts
def load_ml_artifacts():
    try:
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
        imputer = joblib.load(os.path.join(MODELS_DIR, 'imputer.joblib'))
        label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.joblib'))
        
        with open(os.path.join(MODELS_DIR, 'best_model_info.json'), 'r') as f:
            best_info = json.load(f)
            
        # Load all trained models into dictionary
        models = {
            'Logistic Regression': joblib.load(os.path.join(MODELS_DIR, 'logistic_regression.joblib')),
            'Decision Tree': joblib.load(os.path.join(MODELS_DIR, 'decision_tree.joblib')),
            'Random Forest': joblib.load(os.path.join(MODELS_DIR, 'random_forest.joblib')),
            'K-Nearest Neighbors (KNN)': joblib.load(os.path.join(MODELS_DIR, 'k-nearest_neighbors_knn.joblib'))
        }
        return scaler, imputer, label_encoder, best_info, models
    except Exception as e:
        print(f"Error loading ML artifacts: {e}")
        return None, None, None, None, None

scaler, imputer, label_encoder, best_info, models = load_ml_artifacts()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/stats', methods=['GET'])
def get_stats():
    stats = db.get_stats_summary()
    if best_info:
        stats['best_model_name'] = best_info.get('best_model', 'N/A')
        best_model_name = best_info.get('best_model')
        if best_model_name in best_info.get('metrics_summary', {}):
            stats['best_model_f1'] = round(best_info['metrics_summary'][best_model_name]['F1_Score'] * 100, 2)
            stats['best_model_acc'] = round(best_info['metrics_summary'][best_model_name]['Accuracy'] * 100, 2)
    return jsonify(stats)

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    if best_info:
        return jsonify(best_info)
    return jsonify({'error': 'Metrics not found'}), 404

@app.route('/api/customers', methods=['GET'])
def get_customers():
    limit = int(request.args.get('limit', 100))
    offset = int(request.args.get('offset', 0))
    customers = db.get_customers(limit=limit, offset=offset)
    return jsonify(customers)

@app.route('/api/prediction_logs', methods=['GET'])
def get_prediction_logs():
    limit = int(request.args.get('limit', 50))
    logs = db.get_prediction_logs(limit=limit)
    return jsonify(logs)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json() or {}
        age = float(data.get('age', 35))
        gender = str(data.get('gender', 'Male'))
        annual_income = float(data.get('annual_income', 50.0))
        spending_score = int(data.get('spending_score', 50))
        previous_purchases = int(data.get('previous_purchases', 2))
        time_spent = float(data.get('time_spent', 25.0))
        site_visits = int(data.get('site_visits', 5))
        selected_model_name = str(data.get('model_name', 'Random Forest'))
        
        # Fallback if artifacts or model selection missing
        if not models or selected_model_name not in models:
            selected_model_name = best_info.get('best_model', 'Random Forest') if best_info else 'Random Forest'
            
        model = models[selected_model_name] if models else None
        
        # Prepare DataFrame input
        input_df = pd.DataFrame([{
            'Age': age,
            'Gender': gender,
            'Annual_Income_k$': annual_income,
            'Spending_Score_1to100': spending_score,
            'Previous_Purchases': previous_purchases,
            'Time_Spent_Minutes': time_spent,
            'Site_Visits': site_visits
        }])
        
        # Preprocess input using stored artifacts
        num_cols = ['Age', 'Annual_Income_k$', 'Spending_Score_1to100', 
                    'Previous_Purchases', 'Time_Spent_Minutes', 'Site_Visits']
        
        if imputer:
            input_df[num_cols] = imputer.transform(input_df[num_cols])
        if label_encoder:
            input_df['Gender_Encoded'] = label_encoder.transform(input_df['Gender'])
        else:
            input_df['Gender_Encoded'] = 0 if gender == 'Male' else 1
            
        X_cols = num_cols + ['Gender_Encoded']
        X_input = input_df[X_cols]
        
        if scaler:
            X_scaled = scaler.transform(X_input)
            X_scaled_df = pd.DataFrame(X_scaled, columns=X_cols)
        else:
            X_scaled_df = X_input
            
        # Inference
        if model:
            pred_class = int(model.predict(X_scaled_df)[0])
            if hasattr(model, 'predict_proba'):
                prob = float(model.predict_proba(X_scaled_df)[0][1])
            else:
                prob = float(pred_class)
        else:
            # Fallback heuristic prediction if model object fail-to-load
            prob = 0.85 if annual_income > 60 and spending_score > 50 else 0.25
            pred_class = 1 if prob >= 0.5 else 0
            
        # Log to Database
        log_id = db.log_prediction(
            age=age, gender=gender, annual_income=annual_income,
            spending_score=spending_score, previous_purchases=previous_purchases,
            time_spent=time_spent, site_visits=site_visits,
            predicted_class=pred_class, probability=prob, model_used=selected_model_name
        )
        
        return jsonify({
            'success': True,
            'prediction': pred_class,
            'prediction_label': 'Will Purchase' if pred_class == 1 else 'Will Not Purchase',
            'purchase_probability': round(prob * 100, 2),
            'confidence': 'High' if (prob > 0.75 or prob < 0.25) else 'Moderate',
            'model_used': selected_model_name,
            'log_id': log_id
        })
        
    except Exception as e:
        print(f"Prediction API error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
