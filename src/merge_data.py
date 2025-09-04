import pandas as pd
from src.config import CLEAN_FILE_1, CLEAN_FILE_2, CLEAN_FILE_3, MERGED_FILE, OUTPUT_DIR
import os

os.makedirs(OUTPUT_DIR, exist_ok=True)

def merge_all():
    df1 = pd.read_csv(CLEAN_FILE_1)
    df2 = pd.read_csv(CLEAN_FILE_2)
    df3 = pd.read_csv(CLEAN_FILE_3)

    df = df1.merge(df2, on="customerid", how="left")
    df = df.merge(df3, on=["customerid", "systemloanid", "loannumber"], how="left")

    df = df.dropna(subset=["loan_default"])

    df.to_csv(MERGED_FILE, index=False)
    print(f" Merged dataset → {MERGED_FILE}")
    return df


if __name__ == "__main__":
    merge_all()
