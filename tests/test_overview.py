import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from data import NO_VERDICT, filter_cards
from pages import overview


class OverviewChecks(unittest.TestCase):
    def test_default_view_counts_entire_source_in_each_chart_and_table(self):
        self.assertEqual(overview.kpi_total, "259 218")
        self.assertEqual(overview.kpi_positive, "30 583")
        self.assertEqual(overview.kpi_fp, "167 163")
        self.assertEqual(overview.kpi_other, "6 753")
        self.assertEqual(overview.kpi_unlabeled, "54 719")
        self.assertEqual(len(overview.cards_table), 259218)
        self.assertEqual(overview.period, "12.04.2024 — 20.11.2025 · UTC · 259 218 карточек")

        self.assertEqual(sum(sum(trace.y) for trace in overview.fig_monthly.data), 259218)
        verdicts = overview.fig_verdicts.data[0]
        self.assertEqual(sum(verdicts.x), 259218)
        self.assertIn("Закрыт из родительской атаки", verdicts.y)
        self.assertEqual(sum(overview.fig_criticality.data[0].x), 259218)

    def test_filter_and_table_use_specific_verdicts_and_unlabeled_cards(self):
        for verdict, count in (("Дубликат", 6064), (NO_VERDICT, 54719)):
            with self.subTest(verdict=verdict):
                self.assertIn(verdict, overview.verdict_lov)
                cards = filter_cards(
                    overview._cards, overview._first_day, overview._last_day, [], [], [verdict]
                )
                self.assertEqual(len(cards), count)
                view = overview._view(cards, overview._first_day, overview._last_day)
                self.assertEqual(view["cards_table"]["Вердикт"].unique().tolist(), [verdict])
                self.assertEqual(sum(view["fig_verdicts"].data[0].x), count)
