from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split

def load_csv(path: str, target: str = "IsBadBuy") -> pd.DataFrame:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available columns: {list(df.columns)}")
    df = df.dropna(subset=[target]).copy()
    labels = pd.to_numeric(df[target], errors="raise")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Target must contain explicit binary labels 0 and 1; 1 is positive.")
    df[target] = labels.astype(int)
    return df

def split_frame(df, target="IsBadBuy", test_size=0.20, random_state=42):
    return train_test_split(
        df.drop(columns=[target]), df[target].astype(int), test_size=test_size,
        random_state=random_state, stratify=df[target],
    )

def column_groups(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    return numeric, [c for c in X.columns if c not in numeric]
