"""A single complete profile, with exact values and fixed signed color scales."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1]


def heatmap_app(result):
    from feature_heatmap import render_feature_heatmap
    render_feature_heatmap(result)


def comparison_app(result):
    from feature_heatmap import render_feature_comparison
    render_feature_comparison(result)


def dataset_comparison_app(result, paraphraser, depth):
    from feature_heatmap import render_dataset_feature_comparison
    render_dataset_feature_comparison(result, paraphraser, depth)


def author_comparison_app(result, paraphraser, depth):
    from feature_heatmap import render_author_feature_comparison
    render_author_feature_comparison(result, paraphraser, depth)


class FeatureHeatmapTests(unittest.TestCase):
    def setUp(self):
        if str(DASHBOARD) not in sys.path:
            sys.path.insert(0, str(DASHBOARD))
            self.addCleanup(sys.path.remove, str(DASHBOARD))
        self.display = importlib.import_module("feature_heatmap")
        families = (["POS frequencies"] * 17 + ["Dependency structure"] * 4
                    + ["Sentence length"] + ["Lexical style"] * 5)
        rows = []
        for feature, family in enumerate(families):
            for depth, change in enumerate([0.0, -4.5, 0.0, 1.25]):
                baseline = 10.0 + feature
                rows.append({
                    "feature": f"f{feature}", "label": f"Feature {feature}",
                    "family": family, "unit": "tokens", "definition": f"Definition {feature}",
                    "depth": depth, "baseline_mean": baseline,
                    "stage_mean": baseline + change * 2,
                    "raw_change": change * 2, "standardized_change": change,
                    "eligible_chains": 2, "reference_scale": 2.0, "reference_count": 7,
                })
        self.result = SimpleNamespace(
            chain_count=2, cells=pd.DataFrame(rows), reference_text_count=7, issues=(),
        )

    def start(self, result):
        app = AppTest.from_function(heatmap_app, args=(result,), default_timeout=10).run()
        self.assertFalse(app.exception)
        return app

    def assert_feature_explanations(self, data, spec, *, compact=False):
        """Definitions remain attached to every row, independently of cell availability."""
        labels = [layer for layer in spec["layer"] if layer["mark"]["type"] == "text"]
        self.assertEqual(len(labels), 1)
        labels = labels[0]
        expected = data.drop_duplicates("feature")[["Feature", "label"]]
        self.assertEqual(
            [{key: row[key] for key in ("Feature", "label")} for row in labels["data"]["values"]],
            expected.to_dict("records"),
        )
        self.assertEqual(len(labels["data"]["values"]), 27)
        self.assertEqual(labels["encoding"]["text"]["field"], "Feature")
        self.assertEqual({item["field"] for item in labels["encoding"]["tooltip"]},
                         {"label", "meaning", "example"})
        self.assertNotIn("transform", labels)
        self.assertEqual(labels["encoding"]["x"], {"value": -8})
        self.assertEqual(labels["mark"]["align"], "right")
        self.assertEqual(labels["mark"]["baseline"], "middle")
        self.assertEqual(labels["mark"]["cursor"], "help")
        self.assertFalse(labels["mark"]["clip"])
        self.assertEqual(labels["mark"]["limit"], 260 if compact else 420)
        self.assertEqual(spec["encoding"]["y"]["axis"]["labelOpacity"], 0)
        self.assertEqual(spec["encoding"]["y"]["axis"]["labelPadding"], 8)

    def test_renders_one_complete_heatmap_with_no_feature_or_mode_controls(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            chart.assert_called_once()
            data = chart.call_args.args[0]
            self.assertEqual(len(data), 108)
            self.assertEqual(data.feature.nunique(), 27)
            self.assertEqual(data.groupby("feature").Stage.agg(list).iloc[0],
                             ["T0", "T1", "T2", "T3"])
            self.assertEqual(chart.call_args.kwargs["key"], "feature_change_heatmap")
            self.assertEqual(chart.call_args.kwargs["width"], "stretch")
            self.assertEqual(chart.call_args.kwargs["height"], 702)
            self.assertFalse(app.selectbox)
            self.assertFalse(app.multiselect)
            self.assertFalse(app.radio)
        app = self.start(self.result)
        self.assertEqual(len(app.get("vega_lite_chart")), 1)

    def test_preserves_exact_signed_raw_and_out_of_color_range_values(self):
        original = self.result.cells.copy(deep=True)
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            data, spec = chart.call_args.args
            pd.testing.assert_frame_equal(data[original.columns], original)
            self.assertEqual(data.loc[data.depth.eq(1), "standardized_change"].iloc[0], -4.5)
            self.assertTrue(data.loc[data.depth.eq(0), "standardized_change"].eq(0).all())
            scale = spec["layer"][1]["encoding"]["color"]["scale"]
            self.assertEqual(scale["domain"], [-3, 3])
            self.assertEqual(scale["domainMid"], 0)
            self.assertTrue(scale["clamp"])
            self.assertEqual(scale["range"], ["#2166ac", "#f7f7f5", "#b2182b"])
            self.assertTrue(any("saturate beyond ±3" in item.value for item in app.caption))
            self.assertTrue(any("balance out" in item.value for item in app.caption))
        pd.testing.assert_frame_equal(self.result.cells, original)

    def test_zero_scale_and_missing_values_remain_gray_with_raw_details(self):
        zero = self.result.cells.feature.eq("f0")
        self.result.cells.loc[zero, "reference_scale"] = 0
        self.result.cells.loc[zero, "standardized_change"] = float("nan")
        missing = self.result.cells.feature.eq("f1")
        self.result.cells.loc[missing, ["baseline_mean", "stage_mean", "raw_change", "standardized_change"]] = float("nan")
        self.result.cells.loc[missing, "eligible_chains"] = 0
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start(self.result)
            data, spec = chart.call_args.args
            self.assertTrue(data.loc[zero, "standardized_change"].isna().all())
            self.assertEqual(data.loc[zero & data.depth.eq(1), "raw_change"].iloc[0], -9)
            self.assertEqual(data.loc[zero & data.depth.eq(1), "stage_mean"].iloc[0], 1)
            self.assertFalse(data.loc[zero | missing, "available"].any())
            self.assertTrue(data.loc[zero, "status"].str.contains("no variation").all())
            self.assertTrue(data.loc[missing, "status"].str.contains("no chains").all())
            self.assertEqual(spec["layer"][0]["mark"]["color"], "#e0e3e8")
            self.assertEqual(spec["layer"][1]["transform"],
                             [{"filter": {"field": "available", "equal": True}}])
            self.assert_feature_explanations(data, spec)
            self.assertTrue(app.info)

    def test_fixed_order_family_boundaries_and_separate_explanation_tooltips(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            self.start(self.result)
            data, spec = chart.call_args.args
            order = data.drop_duplicates("feature").Feature.tolist()
            self.assertEqual(spec["encoding"]["x"]["sort"], ["T0", "T1", "T2", "T3"])
            self.assertEqual(spec["encoding"]["y"]["sort"], order)
            self.assertEqual(spec["encoding"]["y"]["scale"]["domain"], order)
            self.assertTrue(order[0].startswith("POS · "))
            self.assertTrue(order[17].startswith("Dependency · "))
            self.assertTrue(order[21].startswith("Sentence length · "))
            self.assertTrue(order[22].startswith("Lexical style · "))
            self.assertEqual(spec["layer"][2]["data"]["values"],
                             [{"Feature": order[i]} for i in (17, 21, 22)])
            fields = {item["field"] for item in spec["encoding"]["tooltip"]}
            self.assertEqual(fields, {"label", "Stage", "status", "standardized_change", "eligible_chains"})
            self.assert_feature_explanations(data, spec)
            legend = spec["layer"][1]["encoding"]["color"]["legend"]
            self.assertEqual(legend["orient"], "top")
            self.assertEqual(legend["direction"], "horizontal")

    def test_no_applied_selection_draws_no_heatmap(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start(None)
            chart.assert_not_called()
            self.assertTrue(app.info)

    def comparison(self, conditions=("chatgpt", "dipper")):
        frames = []
        for condition in conditions:
            frame = self.result.cells.copy()
            frame["paraphraser"] = condition
            frame["mean_absolute_change"] = frame.standardized_change.abs() + frame.depth.ne(0)
            frame["increase_fraction"] = frame.depth.ne(0) * 0.5
            frame["decrease_fraction"] = frame.depth.ne(0) * 0.5
            frame["unchanged_fraction"] = frame.depth.eq(0).astype(float)
            frames.append(frame)
        return SimpleNamespace(
            selected_chain_count=2 * len(conditions), matched_original_count=2,
            excluded_chain_count=0, paraphrasers=conditions,
            cells=pd.concat(frames, ignore_index=True), reference_text_count=7, issues=(),
        )

    def start_comparison(self, result):
        app = AppTest.from_function(comparison_app, args=(result,), default_timeout=10).run()
        self.assertFalse(app.exception)
        return app

    def test_paraphraser_panels_keep_same_rows_stages_scales_and_exact_values(self):
        result = self.comparison()
        original = result.cells.copy(deep=True)
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_comparison(result)
            self.assertEqual(chart.call_count, 2)
            self.assertEqual(len(app.columns), 2)
            self.assertFalse(app.multiselect)
            self.assertFalse(app.selectbox)
            self.assertFalse(app.radio)
            for call, condition in zip(chart.call_args_list, result.paraphrasers):
                data, spec = call.args
                self.assertEqual(len(data), 108)
                self.assertEqual(data.paraphraser.unique().tolist(), [condition])
                self.assertEqual(data.feature.nunique(), 27)
                self.assertEqual(spec["encoding"]["x"]["sort"], ["T0", "T1", "T2", "T3"])
                self.assertEqual(spec["encoding"]["y"]["sort"], data.drop_duplicates("feature").Feature.tolist())
                self.assertEqual(spec["encoding"]["y"]["axis"]["labelLimit"], 260)
                self.assert_feature_explanations(data, spec, compact=True)
                self.assertEqual(call.kwargs["key"], f"feature_change_heatmap_{condition}")
                self.assertEqual(call.kwargs["height"], 702)
                scale = spec["layer"][1]["encoding"]["color"]["scale"]
                self.assertEqual(scale["domain"], [-2, 2])
                self.assertEqual(scale["domainMid"], 0)
                self.assertTrue(scale["clamp"])
                legend = spec["layer"][1]["encoding"]["color"]["legend"]
                self.assertEqual(legend["values"], [-2, -1, 0, 1, 2])
                self.assertEqual(legend["format"], ".0f")
                self.assertEqual(data.loc[data.depth.eq(1), "standardized_change"].iloc[0], -4.5)
                pd.testing.assert_frame_equal(data[original.columns], original.loc[original.paraphraser.eq(condition)])
            self.assertTrue(any("same original texts" in item.value for item in app.caption))
            self.assertTrue(any("−2 to +2" in item.value for item in app.caption))
        pd.testing.assert_frame_equal(result.cells, original)

    def test_one_paraphraser_uses_full_width_and_multiple_keep_settings_distinct(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_comparison(self.comparison(("chatgpt",)))
            self.assertEqual(len(app.columns), 1)
            chart.assert_called_once()
            self.assertEqual(chart.call_args.kwargs["width"], "stretch")
            self.assertEqual(chart.call_args.args[1]["encoding"]["y"]["axis"]["labelLimit"], 420)
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            conditions = ("dipper", "dipper(high)", "dipper(low)")
            app = self.start_comparison(self.comparison(conditions))
            self.assertEqual(chart.call_count, 3)
            self.assertEqual(len(app.columns), 4)
            self.assertEqual(len({call.kwargs["key"] for call in chart.call_args_list}), 3)
            self.assertEqual([item.value for item in app.markdown],
                             ["#### Dipper", "#### Dipper (high)", "#### Dipper (low)"])

    def test_comparison_tooltips_reveal_cancellation_and_eligibility(self):
        result = self.comparison()
        result.excluded_chain_count = 3
        result.selected_chain_count += 3
        result.cells.loc[result.cells.feature.eq("f0"), "eligible_chains"] = 1
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_comparison(result)
            data, spec = chart.call_args.args
            fields = {item["field"]: item for item in spec["encoding"]["tooltip"]}
            self.assertEqual(set(fields), {"label", "Stage", "status", "increase_fraction",
                                          "decrease_fraction", "unchanged_fraction", "standardized_change",
                                          "eligible_chains"})
            self.assertEqual(fields["increase_fraction"]["format"], ".1%")
            # A zero net mean can still have substantial absolute movement.
            zero = data.loc[data.depth.eq(2)].iloc[0]
            self.assertEqual(zero.standardized_change, 0)
            self.assertEqual(zero.mean_absolute_change, 1)
            self.assertEqual(zero.increase_fraction, 0.5)
            self.assertTrue(any("3 selected chains are omitted" in item.value for item in app.caption))
            self.assertTrue(any("same originals are excluded" in item.value for item in app.info))

    def test_no_matched_originals_and_no_selection_show_explanation_without_chart(self):
        for result in (None, self.comparison()):
            if result is not None:
                result.matched_original_count = 0
            with patch.object(self.display.st, "vega_lite_chart") as chart:
                app = self.start_comparison(result)
                chart.assert_not_called()
                self.assertTrue(app.info)
                if result is not None:
                    self.assertIn("No shared originals", app.info[0].value)

    def test_actual_comparison_charts_are_valid_streamlit_elements(self):
        app = self.start_comparison(self.comparison())
        self.assertEqual(len(app.get("vega_lite_chart")), 2)

    def dataset_comparison(self, datasets=("cmv", "sci_gen", "xsum")):
        frames = []
        for dataset in datasets:
            frame = self.comparison().cells.copy()
            frame["dataset"] = dataset
            frame["chain_count"] = 2
            frames.append(frame)
        return SimpleNamespace(
            selected_chain_count=len(datasets) * 4, datasets=datasets,
            paraphrasers=("chatgpt", "dipper"), cells=pd.concat(frames, ignore_index=True),
            reference_text_count=7, issues=(),
        )

    def start_dataset_comparison(self, result, paraphraser="dipper", depth=3):
        app = AppTest.from_function(dataset_comparison_app,
                                   args=(result, paraphraser, depth), default_timeout=10).run()
        self.assertFalse(app.exception)
        return app

    def test_dataset_chart_has_one_column_per_dataset_at_only_the_chosen_stage_and_paraphraser(self):
        result = self.dataset_comparison()
        original = result.cells.copy(deep=True)
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_dataset_comparison(result, "dipper", 1)
            chart.assert_called_once()
            data, spec = chart.call_args.args
            self.assertEqual(len(data), 27 * 3)
            self.assertEqual(data.feature.nunique(), 27)
            self.assertEqual(data.paraphraser.unique().tolist(), ["dipper"])
            self.assertEqual(data.depth.unique().tolist(), [1])
            self.assertEqual(data.Stage.unique().tolist(), ["T1"])
            self.assertTrue(data.standardized_change.eq(-4.5).all())
            pd.testing.assert_frame_equal(data[original.columns], original.loc[
                original.paraphraser.eq("dipper") & original.depth.eq(1)])
            self.assertEqual(spec["encoding"]["x"]["field"], "Dataset")
            self.assertEqual(spec["encoding"]["x"]["sort"], ["CMV", "SciGen", "XSum"])
            self.assertEqual(spec["encoding"]["x"]["scale"]["domain"], ["CMV", "SciGen", "XSum"])
            self.assertEqual(spec["encoding"]["y"]["sort"], data.drop_duplicates("feature").Feature.tolist())
            color = spec["layer"][1]["encoding"]["color"]
            self.assertEqual(color["scale"]["domain"], [-2, 2])
            self.assertEqual(color["legend"]["values"], [-2, -1, 0, 1, 2])
            self.assertTrue(color["scale"]["clamp"])
            self.assertEqual(chart.call_args.kwargs["width"], "stretch")
            self.assertEqual(chart.call_args.kwargs["height"], 702)
            self.assertEqual(app.subheader[0].value, "Dipper across datasets")
            self.assertTrue(any("T1 compared" in item.value for item in app.caption))
            self.assertTrue(any("CMV 2 · SciGen 2 · XSum 2" in item.value for item in app.caption))
            self.assertFalse(app.selectbox)
            self.assertFalse(app.radio)
        pd.testing.assert_frame_equal(result.cells, original)

    def test_dataset_hover_keeps_only_column_status_change_direction_and_count(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            self.start_dataset_comparison(self.dataset_comparison())
            data, spec = chart.call_args.args
            fields = {item["field"] for item in spec["encoding"]["tooltip"]}
            self.assertEqual(fields, {"label", "Dataset", "status", "eligible_chains",
                                      "standardized_change", "increase_fraction",
                                      "decrease_fraction", "unchanged_fraction"})
            self.assert_feature_explanations(data, spec)

    def test_dataset_empty_group_stays_gray_and_missing_features_do_not_erase_dataset(self):
        result = self.dataset_comparison()
        absent = result.cells.dataset.eq("xsum") & result.cells.paraphraser.eq("dipper")
        result.cells.loc[absent, ["chain_count", "eligible_chains"]] = 0
        result.cells.loc[absent, ["standardized_change", "mean_absolute_change", "baseline_mean",
                                  "stage_mean", "raw_change", "increase_fraction", "decrease_fraction",
                                  "unchanged_fraction"]] = float("nan")
        missing = (result.cells.dataset.eq("sci_gen") & result.cells.paraphraser.eq("dipper")
                   & result.cells.feature.eq("f0"))
        result.cells.loc[missing, "eligible_chains"] = 0
        result.cells.loc[missing, "standardized_change"] = float("nan")
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_dataset_comparison(result)
            data, spec = chart.call_args.args
            self.assertEqual(len(data), 81)
            absent_cells = data.loc[data.dataset.eq("xsum")]
            self.assertFalse(absent_cells.available.any())
            self.assertTrue(absent_cells.standardized_change.isna().all())
            self.assertTrue(absent_cells.status.str.contains("no selected chains").all())
            self.assertIn("XSum", spec["encoding"]["x"]["scale"]["domain"])
            self.assertTrue(any("No selected Dipper chains in XSum" in item.value for item in app.info))
            self.assertTrue(any("Some features use fewer chains" in item.value for item in app.info))

    def test_dataset_single_column_is_available_and_invalid_choices_do_not_draw(self):
        app = self.start_dataset_comparison(self.dataset_comparison(("xsum",)))
        self.assertEqual(len(app.get("vega_lite_chart")), 1)
        self.assertTrue(any("One dataset is selected" in item.value for item in app.info))
        for result, paraphraser, depth in ((None, "dipper", 3),
                                          (self.dataset_comparison(), "unknown", 3),
                                          (self.dataset_comparison(), "dipper", 0)):
            with self.subTest(paraphraser=paraphraser, depth=depth):
                with patch.object(self.display.st, "vega_lite_chart") as chart:
                    app = self.start_dataset_comparison(result, paraphraser, depth)
                    chart.assert_not_called()
                    self.assertTrue(app.info)

    def author_comparison(self, authors=("Human", "OpenAI", "PaLM"), datasets=("cmv", "xsum")):
        frames = []
        for author in authors:
            frame = self.comparison().cells.copy()
            frame["source"] = author
            frame["chain_count"] = 2
            frame["dataset_counts"] = "cmv: 1 · xsum: 1" if len(datasets) > 1 else f"{datasets[0]}: 2"
            frame["eligible_dataset_counts"] = frame.dataset_counts
            frames.append(frame)
        return SimpleNamespace(
            selected_chain_count=len(authors) * 4, datasets=datasets, authors=authors,
            paraphrasers=("chatgpt", "dipper"), cells=pd.concat(frames, ignore_index=True),
            reference_text_count=7, issues=(),
        )

    def start_author_comparison(self, result, paraphraser="dipper", depth=3):
        app = AppTest.from_function(author_comparison_app,
                                   args=(result, paraphraser, depth), default_timeout=10).run()
        self.assertFalse(app.exception)
        return app

    def test_author_chart_preserves_author_order_chosen_stage_and_exact_values(self):
        result = self.author_comparison()
        original = result.cells.copy(deep=True)
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_author_comparison(result, "dipper", 1)
            chart.assert_called_once()
            data, spec = chart.call_args.args
            self.assertEqual(len(data), 27 * 3)
            self.assertEqual(data.feature.nunique(), 27)
            self.assertEqual(data.paraphraser.unique().tolist(), ["dipper"])
            self.assertEqual(data.depth.unique().tolist(), [1])
            self.assertEqual(data.Stage.unique().tolist(), ["T1"])
            self.assertTrue(data.standardized_change.eq(-4.5).all())
            pd.testing.assert_frame_equal(data[original.columns], original.loc[
                original.paraphraser.eq("dipper") & original.depth.eq(1)])
            self.assertEqual(spec["encoding"]["x"]["field"], "source")
            self.assertEqual(spec["encoding"]["x"]["sort"], list(result.authors))
            self.assertEqual(spec["encoding"]["x"]["scale"]["domain"], list(result.authors))
            order = data.drop_duplicates("feature").Feature.tolist()
            self.assertEqual(spec["encoding"]["y"]["sort"], order)
            self.assertEqual(spec["layer"][2]["data"]["values"],
                             [{"Feature": order[i]} for i in (17, 21, 22)])
            color = spec["layer"][1]["encoding"]["color"]
            self.assertEqual(color["scale"]["domain"], [-2, 2])
            self.assertEqual(color["legend"]["values"], [-2, -1, 0, 1, 2])
            self.assertTrue(color["scale"]["clamp"])
            self.assertEqual(chart.call_args.kwargs["key"], "author_feature_change_heatmap")
            self.assertEqual(chart.call_args.kwargs["width"], "stretch")
            self.assertEqual(chart.call_args.kwargs["height"], 702)
            self.assertEqual(app.subheader[0].value, "Dipper across T0 authors")
            self.assertTrue(any("T1 compared" in item.value for item in app.caption))
            self.assertTrue(any("Human 2 · OpenAI 2 · PaLM 2" in item.value for item in app.caption))
            self.assertTrue(any("Datasets pooled: CMV, XSum" in item.value for item in app.caption))
            self.assertTrue(any("different dataset proportions" in item.value for item in app.caption))
            self.assertFalse(app.selectbox)
            self.assertFalse(app.radio)
        pd.testing.assert_frame_equal(result.cells, original)

    def test_author_hover_is_concise_while_full_data_and_row_definitions_remain_available(self):
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            self.start_author_comparison(self.author_comparison())
            data, spec = chart.call_args.args
            fields = {item["field"]: item for item in spec["encoding"]["tooltip"]}
            self.assertEqual(set(fields), {"label", "source", "status", "eligible_chains", "standardized_change",
                                          "increase_fraction", "decrease_fraction", "unchanged_fraction"})
            self.assertEqual(fields["source"]["title"], "T0 author")
            self.assertTrue(data.dataset_counts.eq("cmv: 1 · xsum: 1").all())
            self.assertTrue(data.eligible_dataset_counts.eq(data.dataset_counts).all())
            self.assert_feature_explanations(data, spec)

    def test_author_absent_scope_group_and_missing_features_remain_gray(self):
        result = self.author_comparison(datasets=("xsum",))
        absent = result.cells.source.eq("PaLM") & result.cells.paraphraser.eq("dipper")
        result.cells.loc[absent, ["chain_count", "eligible_chains"]] = 0
        result.cells.loc[absent, ["standardized_change", "mean_absolute_change", "baseline_mean",
                                 "stage_mean", "raw_change", "increase_fraction", "decrease_fraction",
                                 "unchanged_fraction"]] = float("nan")
        result.cells.loc[absent, ["dataset_counts", "eligible_dataset_counts"]] = "None"
        missing = (result.cells.source.eq("OpenAI") & result.cells.paraphraser.eq("dipper")
                   & result.cells.feature.eq("f0"))
        result.cells.loc[missing, "eligible_chains"] = 0
        result.cells.loc[missing, "standardized_change"] = float("nan")
        result.cells.loc[missing, "eligible_dataset_counts"] = "None"
        with patch.object(self.display.st, "vega_lite_chart") as chart:
            app = self.start_author_comparison(result)
            data, spec = chart.call_args.args
            self.assertEqual(len(data), 81)
            blank = data.loc[data.source.eq("PaLM")]
            self.assertFalse(blank.available.any())
            self.assertTrue(blank.standardized_change.isna().all())
            self.assertTrue(blank.status.str.contains("no selected chains").all())
            self.assertIn("PaLM", spec["encoding"]["x"]["scale"]["domain"])
            self.assert_feature_explanations(data, spec)
            self.assertTrue(any("No selected Dipper chains for PaLM in this dataset scope" in item.value
                                for item in app.info))
            self.assertTrue(any("Some features use fewer chains" in item.value for item in app.info))
            self.assertTrue(any("Dataset: XSum" in item.value for item in app.caption))
            self.assertFalse(any("Datasets pooled:" in item.value for item in app.caption))

    def test_author_single_column_is_valid_and_invalid_choices_do_not_draw(self):
        app = self.start_author_comparison(self.author_comparison(("Human",), ("xsum",)))
        self.assertEqual(len(app.get("vega_lite_chart")), 1)
        self.assertTrue(any("One T0 author is selected" in item.value for item in app.info))
        for result, paraphraser, depth in ((None, "dipper", 3),
                                          (self.author_comparison(), "unknown", 3),
                                          (self.author_comparison(), "dipper", 0)):
            with self.subTest(paraphraser=paraphraser, depth=depth):
                with patch.object(self.display.st, "vega_lite_chart") as chart:
                    app = self.start_author_comparison(result, paraphraser, depth)
                    chart.assert_not_called()
                    self.assertTrue(app.info)


if __name__ == "__main__":
    unittest.main()
