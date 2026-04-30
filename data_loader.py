import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer


def load_data():
    raw = load_breast_cancer()
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = raw.target
    rng = np.random.default_rng(42)
    idx_missing = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[idx_missing, "mean radius"] = np.nan
    df.loc[idx_missing[:10], "mean texture"] = np.nan
    return df


def describe(df):
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nBasic stats:\n", df.iloc[:, :5].describe())