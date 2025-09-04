import numpy as np
import pandas as pd
import os
from src.config import OUTPUT_DIR

OUT_DIR = os.path.join(OUTPUT_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)
FEATURED_FILE = os.path.join(OUT_DIR, "processed_master_featured.csv")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "loan_amount" in df.columns:
        df["loan_amount_k"] = df["loan_amount"].astype(float) / 1000.0

    if ("loan_amount" in df.columns) and ("age" in df.columns):
        df["loan_per_age"] = df["loan_amount"] / df["age"].replace({0: np.nan})

    if "age" in df.columns:
        bins = [0, 25, 35, 45, 55, 65, 100]
        labels = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
        df["age_bin"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)

    if "approveddate" in df.columns:
        df["approveddate"] = pd.to_datetime(df["approveddate"], errors="coerce")
        cutoff = pd.Timestamp("today") - pd.Timedelta(days=365 * 2)
        df["recent_loan"] = (df["approveddate"] >= cutoff).astype(int)

    if "bank_account_type" in df.columns:
        df["bank_account_type"] = df["bank_account_type"].astype(str).str.strip().str.title()
        df["is_savings_account"] = df["bank_account_type"].str.contains("saving", case=False, na=False).astype(int)

    if "employment_status_clients" in df.columns:
        df["employment_status_clients"] = df["employment_status_clients"].astype(str).str.title()

    if "level_of_education_clients" in df.columns:
        df["education_level"] = df["level_of_education_clients"].astype(str).str.title()


    return df


def run_features(in_path: str = os.path.join(OUT_DIR, "processed_master.csv"), out_path: str = FEATURED_FILE):
    df = pd.read_csv(in_path, parse_dates=["approveddate", "closeddate"], infer_datetime_format=True)
    df = add_features(df)
    df.to_csv(out_path, index=False)
    print("Saved featured data to:", out_path)
    return df


if __name__ == "__main__":
    run_features()
