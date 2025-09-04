import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.config import OUTPUT_DIR


EDA_DIR = os.path.join(OUTPUT_DIR, "eda")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing values per column."""
    miss = df.isna().mean().sort_values(ascending=False)
    summary = miss.reset_index()
    summary.columns = ["column", "missing_fraction"]
    summary.to_csv(os.path.join(EDA_DIR, "missingness.csv"), index=False)
    return summary


def class_balance(df: pd.DataFrame, target: str):
    """Check proportion of target classes."""
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    counts = df[target].value_counts(normalize=True).rename("fraction")

    counts.to_csv(os.path.join(EDA_DIR, "class_balance.csv"))

    plt.figure(figsize=(4, 4))
    counts.plot(kind="bar", color=["#1f77b4", "#ff7f0e"])
    plt.title("Class Balance")
    plt.ylabel("Fraction")

    plt.savefig(os.path.join(FIG_DIR, "class_balance.png"))
    plt.close()

    return counts



def numeric_distributions(df: pd.DataFrame, num_cols: list, target: str):
    """Plot histograms and boxplots for numeric columns against the target."""
    for c in num_cols:
        col_data = df[[target, c]].dropna()

        if col_data.empty:
            print(f"Skipping {c} (all values are NaN or dropped)")
            continue

        if col_data[c].nunique() <= 1:
            print(f"Skipping {c} (only one unique value)")
            continue

        if col_data[target].nunique() < 2:
            print(f"Skipping {c} (only one target class has data)")
            continue

        plt.figure(figsize=(6,4))
        sns.histplot(data=col_data, x=c, hue=target, kde=True, multiple="stack")
        plt.title(f"Distribution of {c}")
        plt.savefig(os.path.join(FIG_DIR, f"{c}_hist.png"))
        plt.close()

        plt.figure(figsize=(6,4))
        sns.boxplot(x=target, y=c, data=col_data)
        plt.title(f"{c} by {target}")
        plt.savefig(os.path.join(FIG_DIR, f"{c}_box.png"))
        plt.close()


def categorical_summary(df, cat_cols, target, target_num="target_num"):
    for c in cat_cols:
        freq = df[c].value_counts(dropna=False).reset_index()
        freq.columns = [c, "count"]
        freq.to_csv(os.path.join(EDA_DIR, f"{c}_freq.csv"), index=False)

        tmp = df.groupby(c)[target_num].mean().reset_index()
        tmp.to_csv(os.path.join(EDA_DIR, f"{c}_target_rate.csv"), index=False)


def correlation_heatmap(df: pd.DataFrame, num_cols: list, target: str):
    """Correlation heatmap including target."""
    corr = df[num_cols + [target]].corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"))
    plt.close()
    corr.to_csv(os.path.join(EDA_DIR, "correlation_matrix.csv"))
    return corr
