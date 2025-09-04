import pandas as pd
from src.config import FILE_1, FILE_3, CLEAN_FILE_1, CLEAN_FILE_3, OUTPUT_DIR
import os

os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_loans1():
    df = pd.read_csv(FILE_1)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    
    df = df.drop_duplicates(subset=["customerid"], keep="first")

    
    keep_cols = ["customerid", "systemloanid", "loannumber", "loanamount", "good_bad_flag"]
    df = df[keep_cols]

    
    df = df.rename(columns={"good_bad_flag": "loan_default"})

    df.to_csv(CLEAN_FILE_1, index=False)
    print(f"Cleaned dataset1 → {CLEAN_FILE_1}")
    return df


def clean_loans3():
    df = pd.read_csv(FILE_3)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    df = df.drop_duplicates(subset=["customerid"], keep="first")

    
    keep_cols = [
        "customerid", "systemloanid", "loannumber",
        "approveddate", "loanamount", "totaldue", "termdays", "closeddate"
    ]
    df = df[keep_cols]

    df.to_csv(CLEAN_FILE_3, index=False)
    print(f"Cleaned dataset3 → {CLEAN_FILE_3}")
    return df


if __name__ == "__main__":
    clean_loans1()
    clean_loans3()
