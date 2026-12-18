"""Run comparable experiments on a shared split; write environment and timing evidence."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from .data_prep import load_csv, split_frame
from .sklearn_svm import run_split

def run(path, target, skip_spark=False, repetitions=3, output_dir="benchmark_runs"):
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    frame = load_csv(path, target)
    split = split_frame(frame, target)
    def fingerprint(indices):
        return hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()
    versions = {}
    for package in ("pandas", "numpy", "scikit-learn", "pyspark"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    with open(path, "rb") as handle:
        dataset_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    results = []
    for repeat in range(repetitions):
        for kernel in ("linear", "rbf"):
            results.append({"model": f"sklearn_{kernel}", "repeat": repeat+1, **run_split(split, kernel)})
        if not skip_spark:
            from .spark_svm import run_split as spark_run
            results.append({"model": "spark_linear", "repeat": repeat+1, **spark_run(split, target)})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]
    report = {"run_id": run_id, "dataset_sha256": dataset_hash, "rows": len(frame),
              "target": target, "positive_label": 1, "stratified_seed": 42,
              "train_index_sha256": fingerprint(split[0].index),
              "test_index_sha256": fingerprint(split[1].index),
              "class_weight": "balanced", "spark_execution": None if skip_spark else "local",
              "python": platform.python_version(), "platform": platform.platform(),
              "cpu_count": os.cpu_count(), "package_versions": versions, "results": results}
    destination = Path(output_dir)/run_id
    destination.mkdir(parents=True)
    (destination/"benchmark.json").write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="IsBadBuy")
    parser.add_argument("--skip-spark", action="store_true")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output-dir", default="benchmark_runs")
    args = parser.parse_args()
    report = run(args.data, args.target, args.skip_spark, args.repetitions, args.output_dir)
    print(json.dumps(report, indent=2))
