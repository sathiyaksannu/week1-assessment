# Customer Churn Prediction – Project Report

## 1. Problem Statement
The objective is to predict customers who are likely to leave the telecom service so that the company can take proactive retention measures.

## 2. Dataset
- Dataset: Telco Customer Churn
- Total records: 7,043
- Target variable: Churn
- CustomerID was excluded from model training.
- Data preprocessing and feature engineering were performed.

## 3. Methodology
- Exploratory Data Analysis (EDA)
- Feature engineering
- Train-test split (80:20)
- Preprocessing using imputation, scaling, and one-hot encoding
- Model training: Logistic Regression, Random Forest, and XGBoost
- Hyperparameter tuning using RandomizedSearchCV
- Model selection based on ROC-AUC and F1-score

## 4. Final Model Results
Selected Model: XGBoost

- Test ROC-AUC: 0.8468
- Test F1-score: 0.6386
- Confusion Matrix: [[795, 240], [86, 288]]
- Classification threshold: 0.55
- Churn recall: 77%

## 5. Limitations
- The model is trained on historical customer data.
- Predictions may not reflect future changes in customer behaviour.
- False positive and false negative predictions are possible.
- Feature importance indicates association, not causation.

## 6. Recommendations
- Identify customers with high predicted churn probability.
- Prioritize customer retention efforts for high-risk customers.
- Review month-to-month contract customers.
- Monitor model performance using new customer data.
