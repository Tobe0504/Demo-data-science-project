
import os
import pandas as pd
import numpy as np
from datetime import datetime
from src.config import MERGED_FILE, OUTPUT_DIR

OUT_DIR = os.path.join(OUTPUT_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)
PROCESSED_FILE = os.path.join(OUT_DIR, "processed_master.csv")


def load_and_normalize(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def basic_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    if "loan_default" in df.columns:
        df["loan_default_str"] = df["loan_default"]
        df["target_num"] = df["loan_default"].map({"Bad": 1, "Good": 0}).astype(float)

    loan_x = df["loanamount_x"] if "loanamount_x" in df.columns else pd.Series(np.nan, index=df.index)
    loan_y = df["loanamount_y"] if "loanamount_y" in df.columns else pd.Series(np.nan, index=df.index)
    loan   = df["loanamount"]   if "loanamount"   in df.columns else pd.Series(np.nan, index=df.index)
    df["loan_amount"] = loan_x.combine_first(loan_y).combine_first(loan)

    for col in ["loan_amount", "totaldue", "termdays", "age"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    for col in ["employment_status_clients", "level_of_education_clients", "bank_account_type"]:
        if col in df.columns:
            df[col] = df[col].astype("category")

    for dcol in ["approveddate", "closeddate", "creationdate"]:
        if dcol in df.columns:
            df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    if "closeddate" in df.columns:
        df["is_closed"] = (~df["closeddate"].isna()).astype(int)
    if "closeddate" in df.columns and "approveddate" in df.columns:
        df["loan_duration_days"] = (df["closeddate"] - df["approveddate"]).dt.days
    if "approveddate" in df.columns:
        today = pd.Timestamp("today").normalize()
        df["days_since_approved"] = (today - df["approveddate"]).dt.days

    for col in ["systemloanid", "loannumber"]:
        if col in df.columns:
            df = df.drop(columns=col)

    return df



def run_preprocess(in_path: str = MERGED_FILE, out_path: str = PROCESSED_FILE):
    print("Loading:", in_path)
    df = load_and_normalize(in_path)
    df = basic_preprocess(df)
    df.to_csv(out_path, index=False)
    print("Saved processed file to:", out_path)
    return df


if __name__ == "__main__":
    run_preprocess()
