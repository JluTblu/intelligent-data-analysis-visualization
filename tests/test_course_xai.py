import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import course_xai as xai


class ShapChecks(unittest.TestCase):
    def test_all_sets_have_eight_cards_and_two_of_each_outcome(self):
        counts = xai.META.groupby(["team", "outcome"]).size()
        self.assertEqual(len(xai.TEAM_IMPORTANCE), 40)
        self.assertTrue(counts.eq(2).all())
        self.assertEqual(len(xai.META), 320)
        self.assertEqual(len(xai.FEATURES), 73)

    def test_sum_reconstructs_all_exported_scores_and_outcomes(self):
        proba = xai.sigmoid(xai.SHAP.base + xai.SHAP[xai.FEATURES].sum(axis=1))
        self.assertLess(float(abs(proba-xai.SHAP.proba).max()), 1e-6)
        expected = xai.SHAP.outcome.isin(["TP", "FP"])
        np.testing.assert_array_equal(proba >= xai.THRESHOLD, expected)
        np.testing.assert_allclose(xai.META.proba, xai.SHAP.loc[xai.META.index, "proba"], atol=0, rtol=0)
        np.testing.assert_array_equal(xai.META.outcome, xai.SHAP.loc[xai.META.index, "outcome"])

    def test_control_cards_and_feature_registry_match_the_pack(self):
        control = pd.read_csv(xai.ROOT / "cards_control.csv", sep=";")
        registry = pd.read_csv(xai.ROOT / "feature_mapping.csv", sep=";")
        self.assertEqual(control.EntityId.nunique(), 80)
        self.assertTrue(set(control.EntityId).isdisjoint(xai.META.index))
        self.assertEqual(set(xai.META.index) | set(control.EntityId), set(xai.RAW.index))
        self.assertTrue(set(xai.FEATURES).issubset(registry.source_column))

    def test_waterfall_preserves_all_73_contributions(self):
        for card_id in xai.META.index:
            fig = xai.waterfall(card_id)
            trace = fig.data[0]
            actual = sum(trace.x[:-1])
            expected = xai.SHAP.loc[card_id, "base"] + xai.SHAP.loc[card_id, xai.FEATURES].sum()
            self.assertAlmostEqual(actual, expected, places=10)

    def test_cohort_excludes_selected_card(self):
        for card_id in xai.META.index:
            group, _ = xai.similar(card_id)
            self.assertNotIn(card_id, group.index)

    def test_top_bars_preserve_signed_contributions(self):
        for card_id in [522884, 526940]:
            expected = xai.contributions(card_id).head(10)
            trace = xai.top_contributions(card_id).data[0]
            np.testing.assert_array_equal(trace.x, expected.values)
            self.assertTrue(any(value < 0 for value in trace.x))
            self.assertTrue(any(value > 0 for value in trace.x))

    def test_importance_compares_means_on_the_same_features(self):
        fig = xai.importance(9)
        team, practice = fig.data
        top = xai.TEAM_IMPORTANCE[9].nlargest(5).index.union(xai.GLOBAL_IMPORTANCE.nlargest(5).index, sort=False)
        np.testing.assert_allclose(team.x, xai.SHAP.loc[xai.META.team.eq(9), top].abs().mean())
        np.testing.assert_allclose(practice.x, xai.SHAP[top].abs().mean())
        self.assertEqual(list(team.y), list(practice.y))

    def test_evidence_uses_raw_fields_and_training_frequency(self):
        self.assertEqual(xai.source_value(522221, "Наименование"), "Nad_Possible_Attack_Detected")
        self.assertAlmostEqual(xai.source_value(522221, "freq_Наименование"), .07382640999662277)
        self.assertEqual(xai.source_value(525452, "len_Значение Инцидента (группировка)"), 0)
        self.assertEqual(xai.display(xai.source_value(525452, "Hostname атакующего")), "Нет данных")



if __name__ == "__main__":
    unittest.main()
