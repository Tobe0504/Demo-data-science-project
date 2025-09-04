# import os
# import joblib
# import pandas as pd
# from sklearn.pipeline import Pipeline
# from sklearn.compose import ColumnTransformer
# from sklearn.impute import SimpleImputer
# from sklearn.preprocessing import StandardScaler, OneHotEncoder
# from sklearn.model_selection import train_test_split
# from src.config import OUTPUT_DIR

# OUT_DIR = os.path.join(OUTPUT_DIR, "models")
# os.makedirs(OUT_DIR, exist_ok=True)
# PREPROCESSOR_PATH = os.path.join(OUT_DIR, "preprocessor.joblib")


# def build_preprocessor(num_features, cat_features):
#     num_transformer = StandardScaler()
#     cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)  
#     preprocessor = ColumnTransformer(
#         transformers=[
#             ("num", num_transformer, num_features),
#             ("cat", cat_transformer, cat_features)
#         ]
#     )
#     return preprocessor


# def fit_and_save_preprocessor(df: pd.DataFrame, feature_cols: list, target_col: str = "target_num"):
#     df = df.copy()
#     if target_col not in df.columns:
#         raise ValueError(f"Target column {target_col} not found in dataframe")

#     X = df[feature_cols]
#     y = df[target_col]

#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

#     num_features = X_train.select_dtypes(include=["number"]).columns.tolist()
#     cat_features = [c for c in feature_cols if c not in num_features]

#     print("Numeric features:", num_features)
#     print("Categorical features:", cat_features)

#     pre = build_preprocessor(num_features, cat_features)
#     pre.fit(X_train)

#     joblib.dump({
#         "preprocessor": pre,
#         "num_features": num_features,
#         "cat_features": cat_features
#     }, PREPROCESSOR_PATH)

#     print("Saved preprocessor to:", PREPROCESSOR_PATH)
#     return PREPROCESSOR_PATH


# if __name__ == "__main__":
#     processed_path = os.path.join(OUTPUT_DIR, "processed", "processed_master_featured.csv")
#     if not os.path.exists(processed_path):
#         raise FileNotFoundError(processed_path + " not found. Run preprocessing + feature engineering first.")
#     df = pd.read_csv(processed_path)

#     exclude = ["customerid", "loan_default", "loan_default_str", "target_num"]
#     feature_candidates = [c for c in df.columns if c not in exclude]

#     feature_cols = [c for c in feature_candidates if c in (
#         ["loan_amount", "loan_amount_k", "age", "loan_per_age", "age_bin",
#          "recent_loan", "employment_status_clients", "education_level",
#          "bank_account_type", "is_closed", "missing_count"]
#     )]

#     if not feature_cols:
#         feature_cols = feature_candidates[:8]
#     fit_and_save_preprocessor(df, feature_cols)




import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from joblib import dump

from src.config import PROCESSED_FILE, OUTPUT_DIR

# Where to save preprocessor
PREPROCESSOR_PATH = os.path.join(OUTPUT_DIR, "models", "preprocessor.pkl")
os.makedirs(os.path.dirname(PREPROCESSOR_PATH), exist_ok=True)


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features needed for training."""

    # Loan amount in thousands
    if "loan_amount" in df.columns:
        df["loan_amount_k"] = df["loan_amount"] / 1000

    # Loan per age ratio
    if "loan_amount" in df.columns and "age" in df.columns:
        df["loan_per_age"] = df["loan_amount"] / df["age"].replace(0, np.nan)

    # Recent loan flag: approved within last 365 days
    if "days_since_approved" in df.columns:
        df["recent_loan"] = (df["days_since_approved"] <= 365).astype(int)

    # Age bins
    if "age" in df.columns:
        df["age_bin"] = pd.cut(
            df["age"],
            bins=[18, 25, 35, 45, 60, 100],
            labels=["18-25", "26-35", "36-45", "46-60", "60+"],
            right=False,
        )

    # Education level (rename if needed)
    if "level_of_education_clients" in df.columns:
        df = df.rename(columns={"level_of_education_clients": "education_level"})

    return df


def build_preprocessor(num_features, cat_features):
    """Build preprocessing pipeline."""
    num_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    cat_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("cat", cat_transformer, cat_features),
        ]
    )
    return preprocessor


def run_pipeline(in_path: str = PROCESSED_FILE):
    print(f"Loading data from {in_path}")
    df = pd.read_csv(in_path)

    # Apply feature engineering
    df = feature_engineering(df)

    # Define features
    num_features = ["age", "loan_amount", "loan_amount_k", "loan_per_age", "recent_loan"]
    cat_features = ["employment_status_clients", "bank_account_type", "age_bin", "education_level"]

    # Drop missing targets if any
    df = df.dropna(subset=["target_num"])

    X = df[num_features + cat_features]
    y = df["target_num"]

    print("Numeric features:", num_features)
    print("Categorical features:", cat_features)

    preprocessor = build_preprocessor(num_features, cat_features)

    # Fit preprocessor
    preprocessor.fit(X)

    # Save updated dataset (with engineered features)
    df.to_csv(in_path, index=False)
    print(f"Updated processed file saved at {in_path}")

    # Save preprocessor
    dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Preprocessor saved to {PREPROCESSOR_PATH}")


if __name__ == "__main__":
    run_pipeline()

