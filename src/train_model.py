import joblib
from src.model_pipeline import build_model_pipeline
from src.data_split import load_data, split_data
import os

MODEL_OUT = "outputs/models/xgb_pipeline.pkl"

if __name__ == "__main__":
    df = load_data()
    if "loan_amount" in df.columns and "loan_amount_k" not in df.columns:
        df["loan_amount_k"] = df["loan_amount"] / 1000
    X_train, X_test, y_train, y_test = split_data(df)

    num_features = ["age", "loan_amount", "is_closed", "loan_amount_k", "loan_per_age", "recent_loan"]
    cat_features = ["employment_status_clients", "bank_account_type", "age_bin", "education_level"]

    pipeline = build_model_pipeline(num_features, cat_features)
    pipeline.fit(X_train, y_train)

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)  
    joblib.dump(pipeline, MODEL_OUT)
    print("Model saved at:", MODEL_OUT)
