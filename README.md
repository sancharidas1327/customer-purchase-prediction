# Customer Purchase Prediction Using Classification Algorithms 🛒🤖

A complete, end-to-end Machine Learning project that predicts customer purchasing decisions using demographic and behavioral metrics. Built according to beginner-to-intermediate data science standards, complete with EDA visualizations, multi-model evaluation leaderboard, SQLite database persistence, documented Jupyter Notebook, and an interactive dark-mode glassmorphism Web Application Dashboard.

---

## 🎯 Project Overview & Objectives
- **Title**: Customer Purchase Prediction Using Classification Algorithms
- **Goal**: Predict whether a customer will purchase a product/service (`Purchased` = 1 or 0) based on age, gender, annual income, spending score, previous purchase count, session duration, and site visit frequency.
- **Scope**:
  - Full data cleaning, missing value imputation, and standard scaling.
  - Implementation & comparative evaluation of **4 classification algorithms**.
  - Automated chart generation (Heatmaps, Distributions, Confusion Matrices, ROC Curves).
  - SQLite database storage for customer dataset & real-time prediction logs.
  - Web Application Dashboard (Flask + HTML/CSS/JS) for live inference.

---

## 📊 Dataset Schema
The dataset consists of 1,000 online customer records with demographic and behavioral metrics:

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `Customer_ID` | String | Unique customer identifier (e.g. CUST-1001) |
| `Age` | Numeric | Customer age (18 - 70 years) |
| `Gender` | Categorical | Male / Female |
| `Annual_Income_k$` | Numeric | Annual income in thousands USD ($15k - $150k) |
| `Spending_Score_1to100` | Numeric | Score assigned based on customer behavior (1 - 100) |
| `Previous_Purchases` | Numeric | Total previous purchase count (0 - 20) |
| `Time_Spent_Minutes` | Numeric | Website/app session duration in minutes (2 - 120 min) |
| `Site_Visits` | Numeric | Monthly site visit frequency (1 - 25 visits) |
| `Purchased` | Binary | **Target Variable**: `1` (Will Purchase), `0` (Will Not Purchase) |

---

## 🔬 Classification Algorithms & Metrics

The project trains and evaluates **4 distinct Machine Learning algorithms**:
1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Random Forest Classifier**
4. **K-Nearest Neighbors (KNN)**

### Comparative Evaluation Summary
Each model is evaluated on test set metrics:
- **Accuracy**: Overall correct prediction ratio.
- **Precision**: Ratio of true positive purchases over all positive predictions.
- **Recall**: Ratio of true positive purchases identified out of actual buyers.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **ROC-AUC**: Area Under the Receiver Operating Characteristic curve.

---

## 📁 Directory Structure

```
customer_purchase_prediction/
├── data/
│   └── customer_purchase_data.csv          # Raw customer dataset (1000 rows)
├── database/
│   ├── customer_data.db                    # SQLite database storing records & logs
│   └── schema.sql                          # Database table schemas
├── models/
│   ├── best_model.joblib                   # Serialized best performing model artifact
│   ├── best_model_info.json                # Model metrics JSON leaderboard
│   ├── decision_tree.joblib                # Decision tree classifier
│   ├── k-nearest_neighbors_knn.joblib      # KNN classifier
│   ├── logistic_regression.joblib          # Logistic regression classifier
│   ├── random_forest.joblib                # Random forest classifier
│   ├── scaler.joblib                       # Fitted StandardScaler object
│   ├── imputer.joblib                      # Fitted SimpleImputer object
│   └── label_encoder.joblib                # Fitted LabelEncoder object
├── notebooks/
│   └── customer_purchase_prediction.ipynb  # Step-by-step Jupyter Notebook
├── src/
│   ├── data_processing.py                  # Data cleaning, imputation, scaling & split
│   ├── eda.py                              # Visual EDA & plot export engine
│   ├── train_models.py                     # ML training, evaluation & metrics exporter
│   └── db_manager.py                       # SQLite database manager & log audit
├── static/
│   ├── css/
│   │   └── style.css                       # Dark glassmorphism dashboard CSS
│   ├── js/
│   │   └── main.js                         # Frontend dynamic JS & REST API controller
│   └── plots/                              # Saved high-res EDA and evaluation charts
│       ├── feature_distributions.png
│       ├── correlation_heatmap.png
│       ├── income_vs_spending.png
│       ├── gender_purchase_distribution.png
│       ├── confusion_matrices.png
│       ├── model_comparison.png
│       └── roc_curves.png
├── templates/
│   └── index.html                          # Dashboard Web Application HTML
├── app.py                                  # Flask REST API backend server
├── build_notebook.py                       # Automated Jupyter notebook generator
├── make_zip.py                             # Script to bundle project into ZIP archive
├── requirements.txt                        # Python package requirements
└── README.md                               # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Complete ML Pipeline (Data -> EDA -> Models -> DB -> Notebook)
```bash
python src/data_processing.py
python src/eda.py
python src/train_models.py
python src/db_manager.py
python build_notebook.py
```

### 3. Launch Interactive Web Dashboard
```bash
python app.py
```
Open your browser and navigate to: **`http://localhost:5000`**

### 4. Launch Jupyter Notebook
```bash
jupyter notebook notebooks/customer_purchase_prediction.ipynb
```

---

## 🌐 Web Dashboard API Endpoints

- **`GET /`**: Renders Web Application Dashboard.
- **`GET /api/stats`**: Returns dataset KPIs, purchase conversion rates, and best model metrics.
- **`GET /api/metrics`**: Returns comparative leaderboard evaluation matrix.
- **`GET /api/customers`**: Returns paginated SQLite customer dataset records.
- **`GET /api/prediction_logs`**: Returns history of live customer predictions.
- **`POST /api/predict`**: Accepts JSON payload with customer attributes and returns real-time model decision, probability %, confidence rating, and audit log ID.

---

## 💡 Key Data Insights & Business Findings
1. **Income & Spending Synergy**: Customers with Annual Income > $60k and Spending Score > 50 show a **74% higher conversion probability**.
2. **Loyalty Effect**: Customers with **≥3 previous purchases** demonstrate an **82% repurchase probability**.
3. **Session Engagement**: Visits lasting over **30 minutes** strongly correlate with successful checkouts.
