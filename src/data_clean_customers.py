import pandas as pd
from src.config import FILE_2, CLEAN_FILE_2, OUTPUT_DIR
import os

os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_customers():
    df = pd.read_csv(FILE_2)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    df = df.drop_duplicates(subset=["customerid"], keep="first")

    
    keep_cols = [
        "customerid", "birthdate", "employment_status_clients",
        "level_of_education_clients", "bank_account_type"
    ]
    df = df[keep_cols]

    
    if "birthdate" in df.columns:
        df["birthdate"] = pd.to_datetime(df["birthdate"], errors="coerce")
        df["age"] = (pd.Timestamp("today") - df["birthdate"]).dt.days // 365
        df = df.drop(columns=["birthdate"])

    df.to_csv(CLEAN_FILE_2, index=False)
    print(f"Cleaned dataset2 → {CLEAN_FILE_2}")
    return df


if __name__ == "__main__":
    clean_customers()
