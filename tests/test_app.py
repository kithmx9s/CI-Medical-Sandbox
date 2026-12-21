import unittest

from streamlit.testing.v1 import AppTest

from src.train import ROOT


class DemoTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data/raw/train.csv").exists(), "requires competition training CSV")
    def test_case(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input) + len(app.selectbox), 11)
        before = app.metric[0].value
        app.number_input[0].set_value(74).run()
        self.assertFalse(app.exception)
        self.assertNotEqual(app.metric[0].value, before)
        self.assertEqual(len(app.metric), 5)
