import unittest
from unittest.mock import Mock

from ai4bharat.IndicLID import IndicLID


class TestMultilineInput(unittest.TestCase):
    def setUp(self):
        self.lid = IndicLID.__new__(IndicLID)
        self.lid.input_threshold = 0.5
        self.lid.model_threshold = 0.6

    def test_newline_counts_as_one_space(self):
        for text in ("ab\nकल", "ab\r\nकल", "ab\n\nकल", "ab कल"):
            with self.subTest(text=text):
                self.assertEqual(self.lid.char_percent_check(text), 0.5)

    def test_fasttext_gets_one_line_but_results_keep_original_text(self):
        self.lid.IndicLID_FTR = Mock()
        self.lid.IndicLID_FTN = Mock()
        self.lid.IndicLID_FTR.predict.return_value = ([["__label__eng_Latn"]], [[0.9]])
        self.lid.IndicLID_FTN.predict.return_value = ([["__label__hin_Deva"]], [[0.8]])

        results = self.lid.batch_predict(["one\ntwo", "ab\nकल"], batch_size=2)

        self.lid.IndicLID_FTR.predict.assert_called_once_with(["one two"])
        self.lid.IndicLID_FTN.predict.assert_called_once_with(["ab कल"])
        self.assertEqual(results, [
            ("one\ntwo", "eng_Latn", 0.9, "IndicLID-FTR"),
            ("ab\nकल", "hin_Deva", 0.8, "IndicLID-FTN"),
        ])
