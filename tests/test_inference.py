import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import inference


class InferenceChecks(unittest.TestCase):
    def test_join_keeps_predictions_without_cards(self):
        data = inference.load_records()
        self.assertEqual(len(data), 19393)
        self.assertEqual(int(data.has_card.sum()), 16443)
        self.assertEqual(int((~data.has_card).sum()), 2950)
        self.assertTrue(data.incident_id.is_unique)

    def test_default_matches_provided_decisions_and_confusion(self):
        data = inference.classify(inference.load_records(), .18)
        source = pd.read_parquet(inference.ROOT / "data/raw/MODEL_PREDICTIONS_target.parquet")
        actual = data.set_index("incident_id")
        source = source.set_index("incident_id").loc[actual.index]
        np.testing.assert_array_equal(actual.decision.astype(int), source.y_pred)
        valid = source.y.isin([0, 1])
        np.testing.assert_array_equal(actual.loc[valid, "outcome"], source.loc[valid, "confusion"])
        m = inference.metrics(data)
        self.assertEqual([m[k] for k in ["tp", "fn", "fp", "tn"]], [1331, 335, 2563, 11610])
        self.assertEqual(m["labeled"], 15839)
        self.assertAlmostEqual(m["miss_rate"], 335/1666)

    def test_threshold_equality_and_non_binary_labels(self):
        frame = pd.DataFrame({"y": [1, 0, 1, 0, -1, np.nan], "y_pred_proba": [.18, .18, .1, .1, .9, .9]})
        result = inference.classify(frame, .18)
        self.assertEqual(result.outcome.tolist(), ["TP", "FP", "FN", "TN", "—", "—"])
        self.assertEqual(inference.metrics(result)["labeled"], 4)

    def test_endpoints_and_empty_slice(self):
        data = inference.load_records()
        last_day = data.date.max()
        selected = inference.select(data, last_day, last_day)
        self.assertEqual(len(selected), int(data.date.eq(last_day).sum()))
        empty = inference.select(data, "2030-01-01", "2030-01-02")
        empty = inference.classify(empty, .18)
        self.assertIsNone(inference.metrics(empty)["miss_rate"])
        for fig in [inference.matrix(empty), inference.monthly(empty), inference.tradeoff(empty, .18), inference.latency(empty)]:
            self.assertFalse(fig.layout.xaxis.visible)
            self.assertTrue(len(fig.layout.annotations))

    def test_threshold_extremes(self):
        data = inference.load_records()
        low = inference.metrics(inference.classify(data, 0))
        high = inference.metrics(inference.classify(data, 1))
        self.assertEqual(low["fn"], 0)
        self.assertEqual(low["alerts"], len(data))
        self.assertEqual(high["fn"], 1666)
        self.assertEqual(high["alerts"], 0)
        self.assertIsNone(high["precision"])



if __name__ == "__main__":
    unittest.main()
