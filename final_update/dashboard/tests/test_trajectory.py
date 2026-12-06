"""Saved-score rendering independent of the reader and selection panel."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1]


def selection_chart(result):
    from trajectory import render_selection_similarity
    render_selection_similarity(result)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        if str(DASHBOARD) not in sys.path:
            sys.path.insert(0, str(DASHBOARD))
            self.addCleanup(sys.path.remove, str(DASHBOARD))
        self.trajectory = importlib.import_module("trajectory")
        self.result = SimpleNamespace(
            chain_count=1, datasets=("alpha",), sources=("Human",), conditions=("chatgpt",),
            scores=pd.DataFrame({
                "bleu": [73.25, 60.0, 48.0, 32.0],
                "rougeL_f1": [.91, .8, .65, .5],
                "bertscore_f1": [.88, .7, .3, -.1],
                "sbert_cosine": [1.0000001, .9, .8, .7],
            }),
            metric_counts={name: 1 for name in ("bleu", "rougeL_f1", "bertscore_f1", "sbert_cosine")},
            coverage=pd.DataFrame({
                "truncated_chains": [0] * 8, "unknown_chains": [0] * 8,
                "eligible_chains": [1] * 8, "input_limit": [512] * 8,
            }, index=pd.MultiIndex.from_product(
                [range(4), ("bertscore", "sbert")], names=["depth", "metric"]
            )),
            issues=(),
        )

    def start(self, result):
        app = AppTest.from_function(selection_chart, args=(result,), default_timeout=10).run()
        self.assertFalse(app.exception)
        return app

    def test_no_applied_selection_draws_no_line(self):
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(None)
            chart.assert_not_called()
            self.assertTrue(app.info)

    def test_one_panel_keeps_exact_saved_values_and_native_scale_for_all_metrics(self):
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            for label, column in (("BLEU", "bleu"), ("ROUGE-L", "rougeL_f1"),
                                  ("BERTScore", "bertscore_f1"), ("SBERT", "sbert_cosine")):
                with self.subTest(metric=label):
                    chart.reset_mock()
                    app.multiselect(key="trajectory_metrics").set_value([label]).run()
                    self.assertFalse(app.exception)
                    chart.assert_called_once()
                    frame = chart.call_args.args[0]
                    self.assertEqual(frame["Stage"].tolist(), ["T0", "T1", "T2", "T3"])
                    self.assertEqual(frame["Score"].tolist(), self.result.scores[column].tolist())
                    domain = chart.call_args.args[1]["encoding"]["y"]["scale"]["domain"]
                    self.assertLessEqual(domain[0], frame["Score"].min())
                    self.assertGreaterEqual(domain[1], frame["Score"].max())

    def test_all_four_panels_keep_separate_scores_units_and_unique_keys(self):
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            self.assertEqual(app.multiselect(key="trajectory_metrics").value,
                             list(self.trajectory.METRIC_OPTIONS))
            self.assertEqual(chart.call_count, 4)
            keys = [call.kwargs["key"] for call in chart.call_args_list]
            self.assertEqual(len(set(keys)), 4)
            for call, (label, (column, axis_title, _)) in zip(
                    chart.call_args_list, self.trajectory.METRIC_OPTIONS.items()):
                with self.subTest(metric=label):
                    self.assertEqual(call.kwargs["key"], f"similarity_{column}")
                    self.assertEqual(call.args[0]["Stage"].tolist(), ["T0", "T1", "T2", "T3"])
                    self.assertEqual(call.args[0]["Score"].tolist(), self.result.scores[column].tolist())
                    axis = call.args[1]["encoding"]["y"]
                    self.assertEqual(axis["title"], axis_title)
                    self.assertLessEqual(axis["scale"]["domain"][0], self.result.scores[column].min())
                    self.assertGreaterEqual(axis["scale"]["domain"][1], self.result.scores[column].max())
        # Exercise real Streamlit chart creation too; duplicate element keys
        # are runtime errors that a patched chart function would not detect.
        app = self.start(self.result)
        self.assertEqual(len(app.get("vega_lite_chart")), 4)

    def test_subsets_use_canonical_order_and_empty_selection_draws_no_panels(self):
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            for labels in (["SBERT", "BLEU"], ["SBERT", "BERTScore", "ROUGE-L"]):
                chart.reset_mock()
                app.multiselect(key="trajectory_metrics").set_value(labels).run()
                self.assertFalse(app.exception)
                expected = [f"similarity_{details[0]}"
                            for label, details in self.trajectory.METRIC_OPTIONS.items() if label in labels]
                self.assertEqual([call.kwargs["key"] for call in chart.call_args_list], expected)
            chart.reset_mock()
            app.multiselect(key="trajectory_metrics").set_value([]).run()
            self.assertFalse(app.exception)
            chart.assert_not_called()
            self.assertTrue(app.info)

    def test_unavailable_metric_does_not_disable_valid_metrics_or_invent_values(self):
        self.result.scores["bertscore_f1"] = float("nan")
        self.result.metric_counts["bertscore_f1"] = 0
        self.result.issues = ("Some BERTScore measurements are unavailable.",)
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            self.assertEqual(chart.call_count, 3)
            self.assertEqual([call.kwargs["key"] for call in chart.call_args_list],
                             ["similarity_bleu", "similarity_rougeL_f1", "similarity_sbert_cosine"])
            self.assertTrue(any("BERTScore" in item.value for item in app.info))
            chart.reset_mock()
            app.multiselect(key="trajectory_metrics").set_value(["BERTScore"]).run()
            self.assertFalse(app.exception)
            chart.assert_not_called()
            self.assertTrue(app.info)
            app.multiselect(key="trajectory_metrics").set_value(["ROUGE-L"]).run()
            chart.assert_called_once()

    def test_nonfinite_metric_values_only_disable_the_affected_panel(self):
        self.result.scores.loc[2, "sbert_cosine"] = float("inf")
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            self.assertEqual(chart.call_count, 3)
            self.assertTrue(any("SBERT" in item.value for item in app.info))
            self.assertNotIn("similarity_sbert_cosine", [call.kwargs["key"] for call in chart.call_args_list])

    def test_mean_labels_count_only_metric_eligible_chains_and_keeps_four_stages(self):
        self.result.chain_count = 3
        self.result.metric_counts = {name: 3 for name in self.result.metric_counts}
        self.result.metric_counts["bertscore_f1"] = 2
        with patch.object(self.trajectory.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            chart.reset_mock()
            app.multiselect(key="trajectory_metrics").set_value(["BERTScore"]).run()
            self.assertFalse(app.exception)
            chart.assert_called_once()
            caption = " ".join(item.value for item in app.caption)
            self.assertIn("Using 2 of 3 selected chains", caption)
            self.assertIn("Mean across 2 chains", caption)
            self.assertIn("equal weight per chain", caption)
            self.assertIn("same chains contribute at T0–T3", caption)
            self.assertEqual(chart.call_args.args[0]["Score"].tolist(),
                             self.result.scores.bertscore_f1.tolist())

    def test_semantic_note_counts_affected_comparisons_per_metric_and_unknown_coverage(self):
        coverage = self.result.coverage
        # T0 truncation affects every T0-reference pair, while another chain's
        # truncated T3 increases only the final pair's count.
        for depth in range(4):
            coverage.loc[(depth, "bertscore"), "truncated_chains"] = 1
        coverage.loc[(3, "bertscore"), "truncated_chains"] = 2
        note = self.trajectory.selection_coverage_note(self.result, "BERTScore")
        self.assertIn("T0→T0: 1", note)
        self.assertIn("T0→T3: 2", note)
        self.assertIn("512-token", note)
        self.assertIn("Either text in a pair", note)
        self.assertIn("All compared texts fit", self.trajectory.selection_coverage_note(self.result, "SBERT"))
        coverage.loc[(2, "sbert"), "unknown_chains"] = 1
        self.assertIn("coverage is unavailable", self.trajectory.selection_coverage_note(self.result, "SBERT"))
        self.result.coverage = coverage.drop(index=(2, "sbert"))
        self.assertIn("coverage is unavailable", self.trajectory.selection_coverage_note(self.result, "SBERT"))
        self.assertIsNone(self.trajectory.selection_coverage_note(self.result, "BLEU"))


if __name__ == "__main__":
    unittest.main()
