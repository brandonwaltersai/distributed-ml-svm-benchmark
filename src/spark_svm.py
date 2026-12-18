from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from .data_prep import load_csv, split_frame
from .metrics import from_counts

LABEL = "__benchmark_label"
WEIGHT = "__benchmark_weight"

def build_pipeline(df, target="IsBadBuy", reg_param=0.1, max_iter=200):
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LinearSVC
    from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
    from pyspark.sql.types import NumericType
    feature_cols = [c for c in df.columns if c not in {target, LABEL, WEIGHT}]
    numeric = [f.name for f in df.schema.fields if f.name in feature_cols and isinstance(f.dataType, NumericType)]
    categorical = [c for c in feature_cols if c not in numeric]
    stages, assembled = [], []
    if numeric:
        outputs = [f"{c}__imputed" for c in numeric]
        stages.append(Imputer(inputCols=numeric, outputCols=outputs, strategy="median"))
        assembled.extend(outputs)
    if categorical:
        indexed = [f"{c}__idx" for c in categorical]
        encoded = [f"{c}__ohe" for c in categorical]
        stages.extend(StringIndexer(inputCol=c, outputCol=i, handleInvalid="keep") for c, i in zip(categorical, indexed))
        stages.append(OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"))
        assembled.extend(encoded)
    stages += [
        VectorAssembler(inputCols=assembled, outputCol="features_raw", handleInvalid="keep"),
        StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True),
        LinearSVC(featuresCol="features", labelCol=LABEL, weightCol=WEIGHT, regParam=reg_param, maxIter=max_iter),
    ]
    return Pipeline(stages=stages)

def run_split(split, target="IsBadBuy", reg_param=0.1, max_iter=200):
    """Local Spark harness: shared driver-side split, common labels and metrics."""
    from pyspark.sql import SparkSession, functions as F
    X_train, X_test, y_train, y_test = split
    if {LABEL, WEIGHT, target} & set(X_train.columns):
        raise ValueError("Dataset feature names collide with benchmark columns")
    counts = y_train.value_counts()
    weights = {label: len(y_train)/(2*counts[label]) for label in (0, 1)}
    spark = SparkSession.builder.master("local[*]").appName("svm-benchmark").getOrCreate()
    try:
        with TemporaryDirectory() as tmp:
            train_path = str(Path(tmp)/"train.csv")
            test_path = str(Path(tmp)/"test.csv")
            X_train.assign(**{target: y_train}).to_csv(train_path, index=False)
            X_test.assign(**{target: y_test}).to_csv(test_path, index=False)
            train_raw = spark.read.option("header", True).option("inferSchema", True).csv(train_path)
            test_raw = spark.read.option("header", True).schema(train_raw.schema).csv(test_path)
            def prepare(frame):
                return frame.withColumn(LABEL, F.col(target).cast("double")).withColumn(
                    WEIGHT, F.when(F.col(LABEL) == 1.0, F.lit(float(weights[1]))).otherwise(F.lit(float(weights[0]))))
            train, test = prepare(train_raw).cache(), prepare(test_raw).cache()
            train_rows, test_rows = train.count(), test.count()
            start = perf_counter()
            model = build_pipeline(train, target, reg_param, max_iter).fit(train)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            counts = {(int(r[LABEL]), int(r["prediction"])): int(r["count"])
                      for r in model.transform(test).groupBy(LABEL, "prediction").count().collect()}
            predict_seconds = perf_counter() - start
            return {**from_counts(counts.get((0,0),0), counts.get((0,1),0),
                                 counts.get((1,0),0), counts.get((1,1),0)).as_dict(),
                    "fit_seconds": fit_seconds, "predict_and_aggregate_seconds": predict_seconds,
                    "train_rows": train_rows, "test_rows": test_rows}
    finally:
        spark.stop()

def run(path, target="IsBadBuy", reg_param=0.1, max_iter=200):
    return run_split(split_frame(load_csv(path, target), target), target, reg_param, max_iter)

def main():
    parser = argparse.ArgumentParser(description="Train local Spark LinearSVC with the common split.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="IsBadBuy")
    parser.add_argument("--reg-param", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.target, args.reg_param, args.max_iter), indent=2))

if __name__ == "__main__":
    main()
