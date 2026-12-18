from __future__ import annotations
import argparse
import json
from time import perf_counter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC
from .data_prep import column_groups, load_csv, split_frame
from .metrics import evaluate_binary

def build_pipeline(X, kernel="rbf"):
    numeric, categorical = column_groups(X)
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    if kernel == "linear":
        model = LinearSVC(class_weight="balanced", random_state=42, max_iter=10000)
    elif kernel == "rbf":
        model = SVC(kernel="rbf", class_weight="balanced")
    else:
        raise ValueError("kernel must be linear or rbf")
    return Pipeline([("preprocess", ColumnTransformer(transformers=transformers)), ("model", model)])

def run_split(split, kernel="rbf"):
    X_train, X_test, y_train, y_test = split
    pipeline = build_pipeline(X_train, kernel)
    start = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    pred = pipeline.predict(X_test)
    predict_seconds = perf_counter() - start
    return {**evaluate_binary(y_test, pred).as_dict(), "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds, "train_rows": len(y_train), "test_rows": len(y_test)}

def run(path, target="IsBadBuy", kernel="rbf"):
    return run_split(split_frame(load_csv(path, target), target), kernel)

def main():
    parser = argparse.ArgumentParser(description="Compare scikit-learn linear or RBF SVM.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="IsBadBuy")
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="rbf")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.target, args.kernel), indent=2))

if __name__ == "__main__":
    main()
