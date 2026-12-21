import unittest

import numpy as np
from sklearn.dummy import DummyClassifier

from src.evaluate import compare, metrics
from src.preprocessing import split_data
from test_preprocessing import fixture


class EvaluationTests(unittest.TestCase):
    def test_positive_label_and_auc(self):
        row = metrics([0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [.1, .2, .4, .6, .7])
        self.assertEqual((row["tn"], row["fp"], row["fn"], row["tp"]), (2, 0, 1, 2))
        self.assertAlmostEqual(row["recall"], 2 / 3)
        self.assertEqual(row["precision"], 1)
        self.assertEqual(row["auc"], 1)

    def test_development_only(self):
        X, _, y, _, _ = split_data(*fixture())
        scores, curves = compare(X, y, {"positive": DummyClassifier(strategy="constant", constant=1)})
        row = scores.loc["positive"]
        self.assertEqual(row.tp, y.sum())
        self.assertEqual(row.fp, len(y) - y.sum())
        self.assertAlmostEqual(row.accuracy, y.mean())
        np.testing.assert_array_equal(curves["positive"][0], [0, 1])
