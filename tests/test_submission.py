import unittest

import pandas as pd

from src.submission import assemble


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.sample = pd.DataFrame({"id": range(184), "target": 1})

    def test_preserves_template_order(self):
        result = assemble(self.sample, [0, 1] * 92)
        self.assertTrue(result.id.equals(self.sample.id))
        self.assertEqual(result.target.tolist(), [0, 1] * 92)

    def test_rejects_invalid_files(self):
        for template in (self.sample.iloc[::-1], self.sample.rename(columns={"target": "HeartDisease"})):
            with self.assertRaises(ValueError):
                assemble(template, [0] * 184)
        for predictions in ([0] * 183, [0.5] * 184):
            with self.assertRaises(ValueError):
                assemble(self.sample, predictions)
