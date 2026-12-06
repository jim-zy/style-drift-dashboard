"""Separate measurement selection/results screens and explicit plot application."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1]


class MeasurementSelectionTests(unittest.TestCase):
    def setUp(self):
        if str(DASHBOARD) not in sys.path:
            sys.path.insert(0, str(DASHBOARD))
            self.addCleanup(sys.path.remove, str(DASHBOARD))
        self.view = importlib.import_module("measurement_view")
        rows = []
        for dataset in ("alpha", "beta"):
            for source in ("Human", "OpenAI"):
                for setting in ("chatgpt", "palm"):
                    for key in ("doc1", "doc2", "doc3", "literal.[key]"):
                        chain_id = f"{dataset}-{source}-{setting}-{key}"
                        rows.append(dict(dataset=dataset, source=source, paraphraser=setting,
                                         key=key, chain_id=chain_id,
                                         **{f"t{depth}_id": f"{chain_id}-{depth}" for depth in range(4)}))
        self.catalog = pd.DataFrame(rows)
        self.catalog_version = ("catalog", 1)
        self.metric_version = ("metrics", 1)
        self.style_version = ("style", 1)
        patches = {
            "catalog_signature": dict(side_effect=lambda _: self.catalog_version),
            "aggregate_signature": dict(side_effect=lambda _: self.metric_version),
            "load_chain_catalog": dict(side_effect=lambda _: self.catalog.copy()),
            "aggregate_selection": dict(side_effect=self.aggregate),
            "render_selection_similarity": dict(wraps=self.view.render_selection_similarity),
            "style_signature": dict(side_effect=lambda _: self.style_version),
            "load_style_population": dict(side_effect=lambda *_: SimpleNamespace(signature=self.style_version)),
            "aggregate_style_comparison": dict(side_effect=self.aggregate_style),
            "render_feature_comparison": {},
            "aggregate_dataset_style_comparison": dict(side_effect=self.aggregate_style),
            "render_dataset_feature_comparison": {},
            "aggregate_author_style_comparison": dict(side_effect=self.aggregate_author_style),
            "render_author_feature_comparison": {},
        }
        self.mocks = {}
        for name, options in patches.items():
            item = patch.object(self.view, name, **options)
            self.mocks[name] = item.start()
            self.addCleanup(item.stop)

    def aggregate(self, directory, catalog, chain_ids):
        rows = catalog.loc[catalog.chain_id.isin(chain_ids)]
        columns = ("bleu", "rougeL_f1", "bertscore_f1", "sbert_cosine")
        coverage = pd.DataFrame(
            {"truncated_chains": 0, "unknown_chains": 0,
             "eligible_chains": len(chain_ids), "input_limit": 512},
            index=pd.MultiIndex.from_product([range(4), ("bertscore", "sbert")],
                                             names=["depth", "metric"]),
        )
        return SimpleNamespace(
            chain_count=len(chain_ids), selection=frozenset(chain_ids), signature=self.metric_version,
            datasets=tuple(sorted(rows.dataset.unique())), sources=tuple(sorted(rows.source.unique())),
            conditions=tuple(sorted(rows.paraphraser.unique())),
            scores=pd.DataFrame({name: ([100, 80, 60, 40] if name == "bleu" else [1, .8, .6, .4])
                                 for name in columns}),
            metric_counts={name: len(chain_ids) for name in columns}, coverage=coverage, issues=(),
        )

    def aggregate_style(self, population, catalog, chain_ids):
        rows = catalog.loc[catalog.chain_id.isin(chain_ids)]
        return SimpleNamespace(
            selected_chain_count=len(chain_ids), selection=frozenset(chain_ids),
            paraphrasers=tuple(sorted(rows.paraphraser.unique())),
            datasets=tuple(sorted(rows.dataset.unique())),
            signature=population.signature, issues=(),
        )

    def aggregate_author_style(self, population, catalog, chain_ids, dataset=None):
        applied = catalog.loc[catalog.chain_id.isin(chain_ids)]
        rows = applied if dataset is None else applied.loc[applied.dataset.eq(dataset)]
        return SimpleNamespace(
            selected_chain_count=len(rows), selection=frozenset(rows.chain_id),
            applied=frozenset(chain_ids), dataset_scope=dataset,
            paraphrasers=tuple(sorted(applied.paraphraser.unique())),
            authors=tuple(sorted(applied.source.unique(), key=lambda value: (value != "Human", value))),
            datasets=tuple(sorted(rows.dataset.unique())),
            signature=population.signature, issues=(),
        )

    def apply_first_chain(self, app):
        first = self.catalog.chain_id.iloc[0]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        return first

    def app(self):
        app = AppTest.from_string(
            "from pathlib import Path\n"
            "from measurement_view import render_measurements_view\n"
            "render_measurements_view(Path('/unused-test-bundle'))\n",
            default_timeout=10,
        ).run()
        self.assertFalse(app.exception)
        return app

    def selected(self, app):
        self.assertFalse(app.exception)
        return app.session_state["_measurements_draft"]

    def test_add_all_includes_other_pages_and_filters_preserve_selection(self):
        app = self.app()
        self.assertEqual(len(app.checkbox), 10)
        self.assertEqual(self.selected(app), set())
        self.mocks["aggregate_selection"].assert_not_called()
        app.multiselect(key="measurements_datasets").set_value(["alpha"]).run()
        app.button(key="measurements_add_all").click().run()
        alpha = set(self.catalog.loc[self.catalog.dataset.eq("alpha"), "chain_id"])
        self.assertEqual(self.selected(app), alpha)
        self.assertEqual(len(alpha), 16)
        app.multiselect(key="measurements_datasets").set_value(["beta"]).run()
        self.assertEqual(self.selected(app), alpha)
        self.assertIn("16 selected chains are outside the current filters.", [item.value for item in app.caption])
        beta_first = self.catalog.loc[self.catalog.dataset.eq("beta"), "chain_id"].iloc[0]
        app.checkbox(key=f"measurements_row_{beta_first}").set_value(True).run()
        self.assertEqual(self.selected(app), alpha | {beta_first})
        app.button(key="measurements_add_all").click().run()
        self.assertEqual(self.selected(app), set(self.catalog.chain_id))
        self.mocks["aggregate_selection"].assert_not_called()
        self.assertEqual(self.mocks["load_chain_catalog"].call_count, 1)

    def test_only_update_commits_and_empty_update_clears_without_aggregation(self):
        app = self.app()
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.mocks["render_selection_similarity"].assert_not_called()
        first, second = self.catalog.chain_id.iloc[:2]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        self.assertIsNone(app.session_state["_measurements_result"])
        app.button(key="measurements_update").click().run()
        original = app.session_state["_measurements_result"]
        self.assertEqual(original.selection, {first})
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        self.assertEqual(app.session_state["_measurements_screen"], "results")
        self.assertEqual(len(app.get("vega_lite_chart")), 4)
        self.assertEqual([item.key for item in app.multiselect], ["trajectory_metrics"])
        self.assertEqual(len(app.text_input), 0)
        self.assertEqual(len(app.checkbox), 0)
        self.assertNotIn("measurements_update", [item.key for item in app.button])
        app.run()
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        app.button(key="measurements_edit_selection").click().run()
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertTrue(app.button(key="measurements_update").disabled)
        app.checkbox(key=f"measurements_row_{second}").set_value(True).run()
        self.assertIs(app.session_state["_measurements_result"], original)
        self.assertEqual(app.session_state["_measurements_applied"], {first})
        app.button(key="measurements_next").click().run()
        app.button(key="measurements_prev").click().run()
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        app.button(key="measurements_update").click().run()
        self.assertEqual(app.session_state["_measurements_applied"], {first, second})
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)
        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_clear").click().run()
        self.assertEqual(self.selected(app), set())
        self.assertEqual(app.session_state["_measurements_applied"], {first, second})
        app.button(key="measurements_update").click().run()
        self.assertIsNone(app.session_state["_measurements_result"])
        self.assertEqual(app.session_state["_measurements_applied"], frozenset())
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertEqual(len(app.get("vega_lite_chart")), 0)

    def test_navigation_preserves_filters_review_page_and_metric_without_aggregation(self):
        app = self.app()
        app.multiselect(key="measurements_datasets").set_value(["alpha"]).run()
        app.text_input(key="measurements_search").input("doc").run()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_review").click().run()
        app.button(key="measurements_next").click().run()
        chosen = self.selected(app).copy()
        self.assertEqual(len(chosen), 12)
        self.assertEqual(app.session_state["_measurements_page"], 1)
        app.button(key="measurements_update").click().run()
        for metrics in (["ROUGE-L"], [], ["BERTScore", "SBERT"]):
            app.multiselect(key="trajectory_metrics").set_value(metrics).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("vega_lite_chart")), len(metrics))
        app.button(key="measurements_edit_selection").click().run()
        self.assertEqual(app.multiselect(key="measurements_datasets").value, ["alpha"])
        self.assertEqual(app.text_input(key="measurements_search").value, "doc")
        self.assertTrue(app.session_state["_measurements_review"])
        self.assertEqual(app.session_state["_measurements_page"], 1)
        self.assertEqual(self.selected(app), chosen)
        self.assertTrue(all(item.value for item in app.checkbox))
        app.run()  # Let Streamlit finish cleaning up the hidden metric widget.
        app.button(key="measurements_view_results").click().run()
        self.assertEqual(app.multiselect(key="trajectory_metrics").value, ["BERTScore", "SBERT"])
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        app.multiselect(key="trajectory_metrics").set_value([]).run()
        app.button(key="measurements_edit_selection").click().run()
        app.run()
        app.button(key="measurements_view_results").click().run()
        self.assertEqual(app.multiselect(key="trajectory_metrics").value, [])
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        self.assertEqual(self.mocks["load_chain_catalog"].call_count, 1)

    def test_return_to_current_plot_does_not_apply_pending_selection(self):
        app = self.app()
        first, second = self.catalog.chain_id.iloc[:2]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        app.button(key="measurements_update").click().run()
        original = app.session_state["_measurements_result"]
        app.button(key="measurements_edit_selection").click().run()
        app.checkbox(key=f"measurements_row_{second}").set_value(True).run()
        app.button(key="measurements_view_results").click().run()
        self.assertEqual(self.selected(app), {first, second})
        self.assertEqual(app.session_state["_measurements_applied"], {first})
        self.assertIs(app.session_state["_measurements_result"], original)
        self.assertEqual(len(app.get("vega_lite_chart")), 4)
        self.assertTrue(any("selection" in item.value.lower()
                            for item in [*app.info, *app.warning, *app.caption]))
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

    def test_failed_update_keeps_selection_screen_and_previous_result(self):
        app = self.app()
        first, second = self.catalog.chain_id.iloc[:2]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        app.button(key="measurements_update").click().run()
        original = app.session_state["_measurements_result"]
        app.button(key="measurements_edit_selection").click().run()
        app.checkbox(key=f"measurements_row_{second}").set_value(True).run()
        self.mocks["aggregate_selection"].side_effect = self.view.DataReadError("Saved scores cannot be read.")
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertEqual(self.selected(app), {first, second})
        self.assertIs(app.session_state["_measurements_result"], original)
        self.assertEqual(app.session_state["_measurements_applied"], {first})
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertTrue(any("Cannot update the plot" in item.value for item in app.error))

    def test_full_identity_and_checkbox_choices_survive_pagination(self):
        app = self.app()
        first = self.catalog.chain_id.iloc[0]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        app.button(key="measurements_next").click().run()
        later = self.catalog.chain_id.iloc[10]
        app.checkbox(key=f"measurements_row_{later}").set_value(True).run()
        app.button(key="measurements_prev").click().run()
        self.assertTrue(app.checkbox(key=f"measurements_row_{first}").value)
        self.assertEqual(self.selected(app), {first, later})
        # A repeated document key never selects another source/condition/dataset.
        self.assertEqual(len(self.selected(app)), 2)
        app.checkbox(key=f"measurements_row_{first}").set_value(False).run()
        self.assertEqual(self.selected(app), {later})

    def test_literal_search_empty_filters_all_shortcut_and_global_review(self):
        app = self.app()
        app.text_input(key="measurements_search").input("literal.[key]").run()
        app.button(key="measurements_add_all").click().run()
        expected = set(self.catalog.loc[self.catalog.key.eq("literal.[key]"), "chain_id"])
        self.assertEqual(self.selected(app), expected)
        app.multiselect(key="measurements_datasets").set_value([]).run()
        self.assertTrue(app.button(key="measurements_add_all").disabled)
        self.assertEqual(len(app.checkbox), 0)
        app.button(key="measurements_review").click().run()
        self.assertEqual(len(app.checkbox), len(expected))
        self.assertNotIn("measurements_add_all", [button.key for button in app.button])
        app.button(key="measurements_datasets_all").click().run()
        self.assertEqual(app.multiselect(key="measurements_datasets").value, ["alpha", "beta"])
        self.assertFalse(app.session_state["_measurements_review"])
        self.assertEqual(self.selected(app), expected)

    def test_export_changes_invalidate_applied_result_and_prune_removed_ids(self):
        app = self.app()
        first = self.catalog.chain_id.iloc[0]
        app.checkbox(key=f"measurements_row_{first}").set_value(True).run()
        app.button(key="measurements_update").click().run()
        self.metric_version = ("metrics", 2)
        app.run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["_measurements_result"])
        self.assertTrue(app.session_state["_measurements_needs_refresh"])
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        if "measurements_edit_selection" in [item.key for item in app.button]:
            app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_update").click().run()
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)
        self.catalog = self.catalog.loc[self.catalog.chain_id.ne(first)].copy()
        self.catalog_version = ("catalog", 2)
        app.run()
        self.assertEqual(self.selected(app), set())
        self.assertIsNone(app.session_state["_measurements_result"])
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertEqual(self.mocks["load_chain_catalog"].call_count, 2)
        self.assertTrue(any("1 unavailable chains" in item.value for item in app.info))

    def test_heatmap_loads_lazily_and_switches_reuse_applied_results(self):
        app = self.app()
        self.mocks["load_style_population"].assert_not_called()
        first = self.apply_first_chain(app)
        self.assertEqual(app.radio(key="measurement_plot_view").value, "Similarity metrics")
        self.mocks["load_style_population"].assert_not_called()
        self.mocks["aggregate_style_comparison"].assert_not_called()
        app.multiselect(key="trajectory_metrics").set_value(["ROUGE-L", "SBERT"]).run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("vega_lite_chart")), 0)
        self.assertEqual(len(app.multiselect), 0)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 1)
        rendered = self.mocks["render_feature_comparison"].call_args.args[0]
        self.assertEqual(rendered.selection, {first})
        app.run()  # Allow cleanup of the hidden metric multiselect.
        app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
        self.assertEqual(app.multiselect(key="trajectory_metrics").value, ["ROUGE-L", "SBERT"])
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertIs(self.mocks["render_feature_comparison"].call_args.args[0], rendered)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

    def test_heatmap_uses_applied_selection_until_update_and_reuses_population(self):
        app = self.app()
        first = self.apply_first_chain(app)
        second = self.catalog.chain_id.iloc[1]
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        rendered = self.mocks["render_feature_comparison"].call_args.args[0]
        app.button(key="measurements_edit_selection").click().run()
        app.checkbox(key=f"measurements_row_{second}").set_value(True).run()
        app.run()
        app.button(key="measurements_view_results").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="measurement_plot_view").value, "27-feature changes")
        self.assertEqual(self.selected(app), {first, second})
        self.assertIs(self.mocks["render_feature_comparison"].call_args.args[0], rendered)
        self.assertEqual(rendered.selection, {first})
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 1)
        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.mocks["render_feature_comparison"].call_args.args[0].selection, {first, second})
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)

    def test_previous_pooled_heatmap_cache_is_replaced_without_reloading_features(self):
        app = self.app()
        first = self.apply_first_chain(app)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertFalse(app.exception)
        previous = SimpleNamespace(chain_count=1, description="Old pooled heatmap")
        # A live session can retain the old aggregator's result after a code reload.
        app.session_state["_measurements_style_result"] = (
            (self.style_version, frozenset({first})), previous,
        )
        app.run()
        self.assertFalse(app.exception)
        current = self.mocks["render_feature_comparison"].call_args.args[0]
        self.assertIsNot(current, previous)
        self.assertEqual(current.selection, {first})
        self.assertEqual(current.paraphrasers, ("chatgpt",))
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        app.run()
        self.assertIs(self.mocks["render_feature_comparison"].call_args.args[0], current)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 2)

    def test_style_export_change_refreshes_only_heatmap_and_errors_can_recover(self):
        app = self.app()
        first = self.apply_first_chain(app)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        previous = self.mocks["render_feature_comparison"].call_args.args[0]
        self.style_version = ("style", 2)
        app.run()
        self.assertFalse(app.exception)
        current = self.mocks["render_feature_comparison"].call_args.args[0]
        self.assertIsNot(current, previous)
        self.assertEqual(current.signature, self.style_version)
        self.assertEqual(current.selection, {first})
        self.assertEqual(self.mocks["load_style_population"].call_count, 2)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

        self.style_version = ("style", 3)
        self.mocks["load_style_population"].side_effect = self.view.DataReadError("Saved features unavailable.")
        self.mocks["render_feature_comparison"].reset_mock()
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.mocks["render_feature_comparison"].assert_not_called()
        app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("vega_lite_chart")), 4)
        self.assertFalse(app.error)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        self.mocks["load_style_population"].side_effect = lambda *_: SimpleNamespace(signature=self.style_version)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(self.mocks["render_feature_comparison"].call_args.args[0].signature, self.style_version)

    def test_dataset_mode_reuses_saved_population_and_aggregates_for_stage_and_paraphraser_choices(self):
        app = self.app()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_update").click().run()
        self.mocks["aggregate_dataset_style_comparison"].assert_not_called()
        self.mocks["load_style_population"].assert_not_called()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare paraphrasers")
        self.mocks["aggregate_dataset_style_comparison"].assert_not_called()
        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "chatgpt")
        self.assertEqual(app.radio(key="feature_dataset_stage").value, "T3")
        rendered = self.mocks["render_dataset_feature_comparison"].call_args.args[0]
        self.assertEqual(rendered.selection, set(self.catalog.chain_id))
        self.assertEqual(rendered.datasets, ("alpha", "beta"))
        self.assertEqual(self.mocks["render_dataset_feature_comparison"].call_args.args[1:], ("chatgpt", 3))

        app.radio(key="feature_dataset_stage").set_value("T1").run()
        app.selectbox(key="feature_dataset_paraphraser").set_value("palm").run()
        self.assertEqual(self.mocks["render_dataset_feature_comparison"].call_args.args[1:], ("palm", 1))
        self.assertIs(self.mocks["render_dataset_feature_comparison"].call_args.args[0], rendered)
        app.radio(key="feature_comparison_mode").set_value("Compare paraphrasers").run()
        app.run()
        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "palm")
        self.assertEqual(app.radio(key="feature_dataset_stage").value, "T1")
        app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
        app.run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare datasets")
        self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "palm")
        self.assertEqual(app.radio(key="feature_dataset_stage").value, "T1")
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 1)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

    def test_dataset_mode_keeps_applied_scope_then_resets_unavailable_paraphraser_after_update(self):
        app = self.app()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_update").click().run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        app.selectbox(key="feature_dataset_paraphraser").set_value("palm").run()
        app.radio(key="feature_dataset_stage").set_value("T2").run()
        previous = self.mocks["render_dataset_feature_comparison"].call_args.args[0]
        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_clear").click().run()
        app.multiselect(key="measurements_conditions").set_value(["chatgpt"]).run()
        app.button(key="measurements_add_all").click().run()
        expected = set(self.catalog.loc[self.catalog.paraphraser.eq("chatgpt"), "chain_id"])
        self.assertEqual(self.selected(app), expected)
        app.run()
        app.button(key="measurements_view_results").click().run()
        self.assertIs(self.mocks["render_dataset_feature_comparison"].call_args.args[0], previous)
        self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "palm")
        self.assertEqual(app.radio(key="feature_dataset_stage").value, "T2")
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 1)
        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare datasets")
        self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "chatgpt")
        self.assertEqual(len(app.selectbox(key="feature_dataset_paraphraser").options), 1)
        self.assertEqual(app.radio(key="feature_dataset_stage").value, "T2")
        self.assertEqual(self.mocks["render_dataset_feature_comparison"].call_args.args[0].selection, expected)
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)

    def test_style_export_refresh_invalidates_both_comparison_modes_without_rescoring(self):
        app = self.app()
        first = self.apply_first_chain(app)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        previous = self.mocks["render_dataset_feature_comparison"].call_args.args[0]
        self.style_version = ("style", 2)
        app.run()
        self.assertFalse(app.exception)
        current = self.mocks["render_dataset_feature_comparison"].call_args.args[0]
        self.assertIsNot(current, previous)
        self.assertEqual(current.signature, self.style_version)
        self.assertEqual(current.selection, {first})
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["load_style_population"].call_count, 2)
        app.radio(key="feature_comparison_mode").set_value("Compare paraphrasers").run()
        self.assertEqual(self.mocks["render_feature_comparison"].call_args.args[0].signature, self.style_version)
        self.assertEqual(self.mocks["aggregate_style_comparison"].call_count, 2)
        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        self.assertIs(self.mocks["render_dataset_feature_comparison"].call_args.args[0], current)
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 2)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)
        self.catalog_version = ("catalog", 2)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertNotIn("_measurements_dataset_style_result", app.session_state)
        self.assertIsNone(app.session_state["_measurements_result"])
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare datasets")
        self.assertEqual(self.mocks["aggregate_dataset_style_comparison"].call_count, 3)
        self.assertEqual(self.mocks["load_style_population"].call_count, 3)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)

    def test_author_mode_caches_dataset_scopes_and_preserves_display_choices(self):
        app = self.app()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_update").click().run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.mocks["aggregate_author_style_comparison"].assert_not_called()
        app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "chatgpt")
        self.assertEqual(app.radio(key="feature_author_stage").value, "T3")
        self.assertIsNone(app.selectbox(key="feature_author_dataset").value)
        rendered = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertEqual(rendered.authors, ("Human", "OpenAI"))
        self.assertEqual(rendered.selection, set(self.catalog.chain_id))
        self.assertEqual(self.mocks["render_author_feature_comparison"].call_args.args[1:], ("chatgpt", 3))

        app.selectbox(key="feature_author_paraphraser").set_value("palm").run()
        app.radio(key="feature_author_stage").set_value("T1").run()
        self.assertIs(self.mocks["render_author_feature_comparison"].call_args.args[0], rendered)
        self.assertEqual(self.mocks["render_author_feature_comparison"].call_args.args[1:], ("palm", 1))
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 1)

        app.selectbox(key="feature_author_dataset").set_value("alpha").run()
        alpha = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertEqual(alpha.selection, set(self.catalog.loc[self.catalog.dataset.eq("alpha"), "chain_id"]))
        self.assertEqual(alpha.applied, set(self.catalog.chain_id))
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_args.kwargs, {"dataset": "alpha"})
        app.selectbox(key="feature_author_dataset").set_value("beta").run()
        beta = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertEqual(beta.datasets, ("beta",))
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 3)
        app.selectbox(key="feature_author_dataset").set_value(None).run()
        self.assertFalse(app.exception)
        self.assertIs(self.mocks["render_author_feature_comparison"].call_args.args[0], rendered)
        app.selectbox(key="feature_author_dataset").set_value("alpha").run()
        self.assertIs(self.mocks["render_author_feature_comparison"].call_args.args[0], alpha)
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 3)

        app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
        app.run()  # Hidden author widgets have been cleaned up.
        app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "palm")
        self.assertEqual(app.radio(key="feature_author_stage").value, "T1")
        self.assertEqual(app.selectbox(key="feature_author_dataset").value, "alpha")
        app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
        app.run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare T0 authors")
        self.assertEqual(app.selectbox(key="feature_author_dataset").value, "alpha")
        self.assertIs(self.mocks["render_author_feature_comparison"].call_args.args[0], alpha)
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 3)
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

    def test_author_mode_uses_applied_scope_until_update_then_resets_invalid_choices(self):
        app = self.app()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_update").click().run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
        app.selectbox(key="feature_author_paraphraser").set_value("palm").run()
        app.selectbox(key="feature_author_dataset").set_value("beta").run()
        app.radio(key="feature_author_stage").set_value("T2").run()
        previous = self.mocks["render_author_feature_comparison"].call_args.args[0]
        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_clear").click().run()
        app.multiselect(key="measurements_datasets").set_value(["alpha"]).run()
        app.multiselect(key="measurements_sources").set_value(["OpenAI"]).run()
        app.multiselect(key="measurements_conditions").set_value(["chatgpt"]).run()
        app.button(key="measurements_add_all").click().run()
        expected = set(self.catalog.loc[
            self.catalog.dataset.eq("alpha") & self.catalog.source.eq("OpenAI")
            & self.catalog.paraphraser.eq("chatgpt"), "chain_id"])
        self.assertEqual(self.selected(app), expected)
        app.run()
        app.button(key="measurements_view_results").click().run()
        self.assertFalse(app.exception)
        self.assertIs(self.mocks["render_author_feature_comparison"].call_args.args[0], previous)
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "palm")
        self.assertEqual(app.selectbox(key="feature_author_dataset").value, "beta")
        self.assertEqual(app.radio(key="feature_author_stage").value, "T2")
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 2)

        app.button(key="measurements_edit_selection").click().run()
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "chatgpt")
        self.assertIsNone(app.selectbox(key="feature_author_dataset").value)
        self.assertEqual(app.radio(key="feature_author_stage").value, "T2")
        current = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertEqual(current.selection, expected)
        self.assertEqual(current.authors, ("OpenAI",))
        self.assertEqual(current.datasets, ("alpha",))
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").options, ["ChatGPT"])
        self.assertNotIn("beta", app.selectbox(key="feature_author_dataset").options)
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 3)
        self.assertEqual(set(app.session_state["_measurements_author_style_results"]), {None})
        self.assertEqual(self.mocks["load_style_population"].call_count, 1)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)

    def test_author_mode_export_changes_invalidate_all_scope_caches(self):
        app = self.app()
        app.button(key="measurements_add_all").click().run()
        app.button(key="measurements_update").click().run()
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
        all_before = self.mocks["render_author_feature_comparison"].call_args.args[0]
        app.selectbox(key="feature_author_dataset").set_value("alpha").run()
        alpha_before = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.style_version = ("style", 2)
        app.run()
        self.assertFalse(app.exception)
        alpha_after = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertIsNot(alpha_after, alpha_before)
        self.assertEqual(alpha_after.signature, self.style_version)
        self.assertEqual(set(app.session_state["_measurements_author_style_results"]), {"alpha"})
        app.selectbox(key="feature_author_dataset").set_value(None).run()
        all_after = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertIsNot(all_after, all_before)
        self.assertEqual(all_after.signature, self.style_version)
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 4)
        self.assertEqual(self.mocks["load_style_population"].call_count, 2)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 1)

        self.catalog_version = ("catalog", 2)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["_measurements_screen"], "selection")
        self.assertNotIn("_measurements_author_style_results", app.session_state)
        app.button(key="measurements_update").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare T0 authors")
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 5)
        self.assertEqual(self.mocks["load_style_population"].call_count, 3)
        self.assertEqual(self.mocks["aggregate_selection"].call_count, 2)

    def test_author_mode_accepts_a_single_applied_chain(self):
        app = self.app()
        first = self.apply_first_chain(app)
        app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
        app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
        self.assertFalse(app.exception)
        result = self.mocks["render_author_feature_comparison"].call_args.args[0]
        self.assertEqual(result.selection, {first})
        self.assertEqual(result.authors, ("Human",))
        self.assertEqual(app.selectbox(key="feature_author_paraphraser").options, ["ChatGPT"])
        self.assertEqual(len(app.selectbox(key="feature_author_dataset").options), 2)
        self.assertEqual(self.mocks["aggregate_author_style_comparison"].call_count, 1)


if __name__ == "__main__":
    unittest.main()
