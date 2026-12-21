import unittest

import pandas as pd
from sklearn.dummy import DummyClassifier
from unittest.mock import patch

from src.preprocessing import mask_zero_measurements, split_data
from src.train import benchmark
from test_preprocessing import fixture


class TrainingTests(unittest.TestCase):
    def test_sensitivity_only_changes_cholesterol(self):
        frame = pd.DataFrame({"Cholesterol": [0], "RestingBP": [0], "Oldpeak": [0]})
        changed = mask_zero_measurements(frame, keep_cholesterol=True)
        self.assertEqual(changed.Cholesterol.iloc[0], 0)
        self.assertTrue(changed.RestingBP.isna().all())
        self.assertEqual(changed.Oldpeak.iloc[0], 0)
        self.assertFalse(frame.isna().any().any())

    @patch("src.train.candidates", return_value={"Majority": DummyClassifier()})
    def test_paired_folds(self, _models):
        X, _, y, _, _ = split_data(*fixture())
        scores = benchmark(X, y)
        self.assertEqual(scores.cholesterol_zero.tolist(), ["impute", "retain"])
        folds = scores[[f"fold_{i}" for i in range(1, 6)]]
        self.assertTrue(folds.iloc[0].equals(folds.iloc[1]))
        self.assertTrue(folds.mean(axis=1).equals(scores.mean_accuracy))
