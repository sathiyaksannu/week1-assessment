
import pandas as pd
import numpy as np
import joblib
import sys
import os

# Load saved model
artifact = joblib.load("models/churn_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]


def predict_customers(input_file):

    # Read new customer data
    new_data = pd.read_csv(input_file)

    # Preserve customer IDs if available
    if "customerID" in new_data.columns:
        customer_ids = new_data["customerID"]
    else:
        customer_ids = pd.Series(
            range(1, len(new_data) + 1),
            name="CustomerID"
        )

    # Remove target column if present
    new_data = new_data.drop(
        columns=["Churn", "customerID"],
        errors="ignore"
    )

    # Convert TotalCharges to numeric
    if "TotalCharges" in new_data.columns:
        new_data["TotalCharges"] = pd.to_numeric(
            new_data["TotalCharges"],
            errors="coerce"
        )

    # Feature engineering
    new_data["TenureGroup"] = pd.cut(
        new_data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Medium", "Long", "Loyal"],
        include_lowest=True
    )

    new_data["AvgMonthlySpend"] = (
        new_data["TotalCharges"] /
        new_data["tenure"].replace(0, np.nan)
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    new_data["TotalServices"] = (
        new_data[service_columns] == "Yes"
    ).sum(axis=1)

    new_data["IsMonthToMonth"] = (
        new_data["Contract"] == "Month-to-month"
    ).astype(int)

    # Ensure same feature order as training
    new_data = new_data[feature_columns]

    # Predict churn probabilities
    probabilities = model.predict_proba(
        new_data
    )[:, 1]

    # Apply business threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Create output DataFrame
    results = pd.DataFrame({
        "CustomerID": customer_ids,
        "Churn_Probability": probabilities,
        "Churn_Prediction": predictions
    })

    results["Churn_Prediction"] = (
        results["Churn_Prediction"]
        .map({0: "No", 1: "Yes"})
    )

    # Save predictions
    results.to_csv(
        "predictions.csv",
        index=False
    )

    print("Predictions generated successfully!")
    print(results.head())
    print("\nSaved: predictions.csv")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            "Usage: python predict_new.py "
            "<input_csv_file>"
        )
    else:
        predict_customers(sys.argv[1])
