"""Browser model loading and training safeguards."""
import unittest
from unittest.mock import patch

from src import predict


class BrowserModelTests(unittest.TestCase):
    @patch.object(predict, "IS_BROWSER", True)
    @patch.object(predict, "save_model")
    @patch.object(predict, "train")
    @patch.object(predict, "_load_bundle", side_effect=ValueError("incompatible model"))
    def test_failed_browser_load_never_trains_or_saves(self, load, train, save):
        with self.assertRaisesRegex(predict.AttritionModelUnavailable, "original attrition model"):
            predict.load_model()
        load.assert_called_once()
        train.assert_not_called()
        save.assert_not_called()

    @patch.object(predict, "IS_BROWSER", True)
    @patch.object(predict, "train")
    def test_browser_retrain_is_rejected(self, train):
        with self.assertRaisesRegex(RuntimeError, "unavailable in the browser"):
            predict.retrain_model()
        train.assert_not_called()
