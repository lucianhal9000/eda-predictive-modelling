import pandas as pd
import numpy as np


def impute(df):
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Imputed [{col}] with median = {median_val:.4f}")
    return df


def remove_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    mask = (df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)
    removed = (~mask).sum()
    if removed > 0:
        print(f"  [{col}] outliers removed: {removed}")
    return df[mask].reset_index(drop=True)


def clean(df):
    print("Imputation:")
    df = impute(df)
    print("\nOutlier removal:")
    for col in ["mean radius", "mean area", "worst area"]:
        df = remove_outliers_iqr(df, col)
    assert df.isnull().sum().sum() == 0, "Nulls remain after cleaning"
    print(f"\nClean dataset shape: {df.shape}")
    return df