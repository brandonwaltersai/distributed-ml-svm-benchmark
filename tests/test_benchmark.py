import importlib.util
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from sklearn.datasets import make_classification
from src.benchmark import run
from src.data_prep import load_csv, split_frame
from src.metrics import from_counts, evaluate_binary

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"sample.csv"
        X, y = make_classification(n_samples=100, n_features=5, weights=[.8,.2], random_state=42)
        pd.DataFrame(X).assign(IsBadBuy=y).to_csv(self.path, index=False)
    def tearDown(self):
        self.tmp.cleanup()
    def test_shared_split(self):
        data = load_csv(self.path)
        a, b = split_frame(data), split_frame(data)
        self.assertTrue(a[0].index.equals(b[0].index))
        self.assertEqual(set(a[0].index) & set(a[1].index), set())
        self.assertEqual(set(a[3]), {0,1})
    def test_metric_conventions(self):
        self.assertEqual(from_counts(1,1,0,2), evaluate_binary([0,0,1,1],[0,1,1,1]))
    def test_sklearn_end_to_end(self):
        report = run(self.path, "IsBadBuy", skip_spark=True, repetitions=1, output_dir=self.tmp.name)
        self.assertEqual(len(report["results"]), 2)
        for result in report["results"]:
            self.assertGreaterEqual(result["fit_seconds"], 0)
            self.assertEqual(result["test_rows"], 20)
            self.assertTrue(0 <= result["recall"] <= 1)
        self.assertTrue((Path(self.tmp.name)/report["run_id"]/"benchmark.json").exists())
    @unittest.skipUnless(importlib.util.find_spec("pyspark"), "PySpark unavailable")
    def test_local_spark_end_to_end(self):
        from src.spark_svm import run_split
        result = run_split(split_frame(load_csv(self.path)), max_iter=20)
        self.assertEqual(result["train_rows"], 80)
        self.assertEqual(result["test_rows"], 20)
        self.assertTrue(0 <= result["recall"] <= 1)
        self.assertGreaterEqual(result["fit_seconds"], 0)

    def test_invalid_labels(self):
        df = pd.read_csv(self.path).replace({"IsBadBuy": {1: 2}})
        df.to_csv(self.path,index=False)
        with self.assertRaises(ValueError):
            load_csv(self.path)

if __name__ == "__main__":
    unittest.main()
