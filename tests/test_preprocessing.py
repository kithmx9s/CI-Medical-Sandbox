import unittest

import numpy as np
import pandas as pd

from src.preprocessing import split_data, build_preprocessor


def fixture():
    i = np.arange(918)
    data = pd.DataFrame(dict(
        id=i, Age=i % 50 + 30, Sex=np.where(i % 3, "M", "F"),
        ChestPainType="ATA", RestingBP=100 + i % 30, Cholesterol=i % 300,
        FastingBS=i % 2, RestingECG="Normal", MaxHR=160 - i % 40,
        ExerciseAngina="N", Oldpeak=i / 500, ST_Slope="Up",
    ))
    data.loc[::13, "Age"] = np.nan
    data.loc[::17, "Sex"] = np.nan
    return data.iloc[:734].assign(HeartDisease=i[:734] % 2), data.iloc[734:].copy()


class TestPreparation(unittest.TestCase):
    def test_split_and_transform(self):
        train, test = fixture()
        X, val, y, labels, external = split_data(train, test[test.columns[::-1]])
        self.assertEqual((len(X), len(val), len(external)), (587, 147, 184))
        self.assertTrue(X.index.equals(split_data(train, test)[0].index))
        self.assertFalse(set(X.index) & set(val.index))
        self.assertAlmostEqual(y.mean(), labels.mean(), places=2)
        self.assertFalse({"id", "HeartDisease"} & set(X))
        self.assertTrue(X.columns.equals(external.columns))
        prep = build_preprocessor(X).fit(X)
        self.assertIn("FastingBS", prep.transformers_[1][2])
        external["Sex"] = "unseen"
        external["Age"] = 999
        for frame in (X, val, external):
            self.assertTrue(np.isfinite(prep.transform(frame)).all())
        self.assertEqual(prep.named_transformers_["num"][1].statistics_[0], X.Age.median())
        self.assertNotIn("unseen", prep.named_transformers_["cat"][1].categories_[0])

    def test_zero_measurements(self):
        X, _, _, _, _ = split_data(*fixture())
        X.iloc[0, X.columns.get_loc("RestingBP")] = 0
        prep = build_preprocessor(X).fit(X)
        numeric = prep.named_transformers_["num"]
        masked = numeric[0].transform(X[numeric.feature_names_in_])
        for field in ("Cholesterol", "RestingBP"):
            self.assertEqual(masked[field].isna().sum(), X[field].eq(0).sum())
            self.assertEqual(numeric[1].statistics_[masked.columns.get_loc(field)],
                             X.loc[X[field] > 0, field].median())
        self.assertTrue(masked.Oldpeak.equals(X.Oldpeak))

    def test_bad_schema_and_missing_label(self):
        train, test = fixture()
        with self.assertRaises(ValueError):
            split_data(train, test.rename(columns={"Age": "years"}))
        train.loc[0, "HeartDisease"] = np.nan
        with self.assertRaises(ValueError):
            split_data(train, test)
