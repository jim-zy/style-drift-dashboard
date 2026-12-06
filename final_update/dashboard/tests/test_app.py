"""Integration checks for eligible-chain selection, literal text, and navigation."""

from hashlib import sha256
from html import escape
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest


DASHBOARD = Path(__file__).resolve().parents[1]


def identity_id(kind, *parts):
    return kind + "_" + sha256(json.dumps(parts).encode()).hexdigest()


class ChainReaderAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        environment = patch.dict(os.environ, {"APP_DATA_DIR": str(self.directory)})
        environment.start()
        self.addCleanup(environment.stop)
        if str(DASHBOARD) not in sys.path:
            sys.path.insert(0, str(DASHBOARD))
            self.addCleanup(sys.path.remove, str(DASHBOARD))

        self.original = "\n  café 漢字\r\n<script>alert('literal')</script>\n\t" + "long passage " * 1500 + "end  "
        self.chain_rows = []
        self.text_rows = {}
        for source in ("Human", "OpenAI"):
            for key in ("k1", "k2"):
                for setting in ("chatgpt", "palm"):
                    self.add_chain("alpha", source, key, setting)
        # This original survives because palm is complete. There is no accepted
        # chatgpt branch, so reconstructing choices from T0 would be incorrect.
        self.add_chain("alpha", "Human", "shared", "palm")
        self.add_chain("beta", "Human", "b1", "chatgpt")
        self.write_tables()
        (self.directory / "manifest").mkdir()
        (self.directory / "manifest" / "preparation.json").write_text(json.dumps({
            "schema_version": 1,
            "datasets": ["alpha", "beta", "empty"],
        }))

    def add_chain(self, dataset, source, key, setting):
        chain = {
            "dataset": dataset, "source": source, "key": key, "condition": setting,
            "chain_id": identity_id("chain", dataset, key, source, setting),
            "complete_chain": True,
        }
        for depth in range(4):
            condition = "original" if depth == 0 else setting
            text_id = identity_id("text", dataset, key, source, condition, depth)
            chain[f"t{depth}_id"] = text_id
            if depth == 0:
                text = self.original if (dataset, source, key) == ("alpha", "Human", "k1") else f"{source} {key} original"
            else:
                text = f"{source} {key} {setting} T{depth} <em>& literal</em>"
            self.text_rows[text_id] = {
                "dataset": dataset, "source": source, "key": key, "condition": condition,
                "depth": depth, "text_id": text_id, "text": text,
                "text_sha256": sha256(text.encode()).hexdigest(),
                "version_name": "original" if depth == 0 else "_".join([setting] * depth),
                "stage": ("H" if source == "Human" else "M") + str(depth),
                "origin": "H" if source == "Human" else "M",
                "blank": False, "character_count": len(text),
            }
        self.chain_rows.append(chain)

    def write_tables(self):
        pd.DataFrame(self.chain_rows).to_parquet(self.directory / "chains.parquet", index=False)
        pd.DataFrame(self.text_rows.values()).to_parquet(self.directory / "texts.parquet", index=False)

    def start_app(self, *, reader=True):
        app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=10).run()
        self.assertFalse(app.exception)
        if reader:
            app.button(key="home_reader").click().run()
            self.assertFalse(app.exception)
        return app

    def passages(self, app):
        self.assertFalse(app.exception)
        return [element.value for element in app.get("html") if element.value.startswith('<pre class="passage-text">')]

    def passage_html(self, text):
        return f'<pre class="passage-text"><span>{escape(text)}</span></pre>'

    def test_home_has_two_entry_points_without_loading_passages_or_measurements(self):
        components = importlib.import_module("components")
        measurement_view = importlib.import_module("measurement_view")
        with patch.object(components, "load_prepared_dataset") as passages, \
                patch.object(measurement_view, "render_measurements_view") as measurements:
            app = self.start_app(reader=False)
            self.assertEqual(app.radio(key="app_view").value, "Home")
            self.assertIsNotNone(app.button(key="home_reader"))
            self.assertIsNotNone(app.button(key="home_measurements"))
            passages.assert_not_called()
            measurements.assert_not_called()
            self.assertEqual(self.passages(app), [])
            self.assertEqual(len(app.get("vega_lite_chart")), 0)

    def test_reader_loads_only_text_and_navigation_keeps_its_selection(self):
        saved_measurements = importlib.import_module("measurements")
        measurement_view = importlib.import_module("measurement_view")
        with patch.object(saved_measurements, "load_dataset_measurements") as load, \
                patch.object(measurement_view, "render_measurements_view") as measurements:
            app = self.start_app()
            app.selectbox(key="chain_source").select("OpenAI").run()
            app.selectbox(key="chain_paraphraser").select("palm").run()
            app.selectbox(key="chain_key").select("k2").run()
            app.button(key="stage_next").click().run()
            identity = app.session_state["selected_chain"]
            expected_passages = self.passages(app)
            app.radio(key="app_view").set_value("Home").run()
            self.assertEqual(self.passages(app), [])
            app.button(key="home_measurements").click().run()
            measurements.assert_called_once()
            self.assertEqual(self.passages(app), [])
            app.radio(key="app_view").set_value("Read texts").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["selected_chain"], identity)
            self.assertEqual(app.session_state["active_stage"], "T2")
            self.assertEqual(self.passages(app), expected_passages)
            self.assertEqual(app.selectbox(key="chain_dataset").value, "alpha")
            self.assertEqual(app.selectbox(key="chain_source").value, "OpenAI")
            self.assertEqual(app.selectbox(key="chain_paraphraser").value, "palm")
            self.assertEqual(app.selectbox(key="chain_key").value, "k2")
            self.assertEqual(len(app.get("vega_lite_chart")), 0)
            load.assert_not_called()

    def test_reader_and_measurement_selections_remain_independent_across_pages(self):
        app = self.start_app()
        app.selectbox(key="chain_source").select("OpenAI").run()
        app.selectbox(key="chain_paraphraser").select("palm").run()
        app.selectbox(key="chain_key").select("k2").run()
        app.button(key="stage_next").click().run()
        original_identity = app.session_state["selected_chain"]
        original_passages = self.passages(app)
        app.radio(key="app_view").set_value("Measurements").run()
        self.assertFalse(app.exception)
        self.assertEqual(self.passages(app), [])
        app.multiselect(key="measurements_datasets").set_value(["beta"]).run()
        app.button(key="measurements_add_all").click().run()
        self.assertFalse(app.exception)
        expected = {identity_id("chain", "beta", "b1", "Human", "chatgpt")}
        self.assertEqual(app.session_state["_measurements_draft"], expected)
        app.radio(key="app_view").set_value("Read texts").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["selected_chain"], original_identity)
        self.assertEqual(app.session_state["active_stage"], "T2")
        self.assertEqual(self.passages(app), original_passages)
        self.assertEqual(app.selectbox(key="chain_dataset").value, "alpha")
        app.radio(key="app_view").set_value("Measurements").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect(key="measurements_datasets").value, ["beta"])
        self.assertEqual(app.session_state["_measurements_draft"], expected)
        self.assertEqual(self.passages(app), [])

    def test_measurement_steps_preserve_choices_and_result_across_home_and_reader(self):
        view = importlib.import_module("measurement_view")
        columns = ("bleu", "rougeL_f1", "bertscore_f1", "sbert_cosine")

        def aggregate(directory, catalog, chain_ids):
            return SimpleNamespace(
                chain_count=len(chain_ids), datasets=("beta",), sources=("Human",),
                conditions=("chatgpt",), issues=(),
                scores=pd.DataFrame({name: ([100, 80, 60, 40] if name == "bleu" else [1, .8, .6, .4])
                                     for name in columns}),
                metric_counts={name: len(chain_ids) for name in columns},
                coverage=pd.DataFrame(
                    {"truncated_chains": 0, "unknown_chains": 0,
                     "eligible_chains": len(chain_ids), "input_limit": 512},
                    index=pd.MultiIndex.from_product([range(4), ("bertscore", "sbert")],
                                                     names=["depth", "metric"]),
                ),
            )

        with patch.object(view, "aggregate_selection", side_effect=aggregate) as calculate, \
                patch.object(view, "style_signature", return_value=("style", 1)), \
                patch.object(view, "load_style_population", return_value=SimpleNamespace(signature=("style", 1))) as load_style, \
                patch.object(view, "aggregate_style_comparison", side_effect=lambda *args: SimpleNamespace(
                    selected_chain_count=len(args[2]), selection=frozenset(args[2]), issues=())) as calculate_style, \
                patch.object(view, "render_feature_comparison") as render_style, \
                patch.object(view, "aggregate_dataset_style_comparison", side_effect=lambda *args: SimpleNamespace(
                    selected_chain_count=len(args[2]), selection=frozenset(args[2]),
                    datasets=("beta",), paraphrasers=("chatgpt",), issues=())) as calculate_dataset_style, \
                patch.object(view, "render_dataset_feature_comparison") as render_dataset_style, \
                patch.object(view, "aggregate_author_style_comparison", side_effect=lambda *args, **kwargs: SimpleNamespace(
                    selected_chain_count=len(args[2]), selection=frozenset(args[2]),
                    datasets=("beta",), authors=("Human",), paraphrasers=("chatgpt",),
                    dataset_scope=kwargs.get("dataset"), issues=())) as calculate_author_style, \
                patch.object(view, "render_author_feature_comparison") as render_author_style:
            app = self.start_app()
            app.selectbox(key="chain_key").select("k2").run()
            app.button(key="stage_next").click().run()
            identity = app.session_state["selected_chain"]
            app.radio(key="app_view").set_value("Measurements").run()
            app.multiselect(key="measurements_datasets").set_value(["beta"]).run()
            app.multiselect(key="measurements_sources").set_value(["Human"]).run()
            app.multiselect(key="measurements_conditions").set_value(["chatgpt"]).run()
            app.text_input(key="measurements_search").input("b1").run()
            app.button(key="measurements_add_all").click().run()
            expected = app.session_state["_measurements_draft"].copy()
            app.button(key="measurements_update").click().run()
            self.assertFalse(app.exception)
            applied = app.session_state["_measurements_result"]
            app.multiselect(key="trajectory_metrics").set_value(["BERTScore", "SBERT"]).run()
            app.radio(key="measurement_plot_view").set_value("27-feature changes").run()
            self.assertFalse(app.exception)
            self.assertEqual(render_style.call_args.args[0].selection, expected)
            app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
            app.radio(key="feature_dataset_stage").set_value("T1").run()
            self.assertFalse(app.exception)
            self.assertEqual(render_dataset_style.call_args.args[0].selection, expected)
            self.assertEqual(render_dataset_style.call_args.args[1:], ("chatgpt", 1))
            app.radio(key="feature_comparison_mode").set_value("Compare T0 authors").run()
            app.radio(key="feature_author_stage").set_value("T2").run()
            app.selectbox(key="feature_author_dataset").set_value("beta").run()
            self.assertFalse(app.exception)
            self.assertEqual(render_author_style.call_args.args[0].selection, expected)
            self.assertEqual(render_author_style.call_args.args[0].dataset_scope, "beta")
            self.assertEqual(render_author_style.call_args.args[1:], ("chatgpt", 2))

            app.radio(key="app_view").set_value("Home").run()
            app.run()  # Hidden widget state is cleaned up before returning.
            app.button(key="home_measurements").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["_measurements_screen"], "results")
            self.assertEqual(app.radio(key="measurement_plot_view").value, "27-feature changes")
            self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare T0 authors")
            self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "chatgpt")
            self.assertEqual(app.radio(key="feature_author_stage").value, "T2")
            self.assertEqual(app.selectbox(key="feature_author_dataset").value, "beta")
            self.assertEqual(len(app.get("vega_lite_chart")), 0)
            self.assertEqual(len(app.multiselect), 0)
            app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
            self.assertEqual(app.multiselect(key="trajectory_metrics").value, ["BERTScore", "SBERT"])
            self.assertEqual([item.key for item in app.multiselect], ["trajectory_metrics"])
            self.assertEqual(len(app.get("vega_lite_chart")), 2)
            self.assertIs(app.session_state["_measurements_result"], applied)
            app.radio(key="measurement_plot_view").set_value("27-feature changes").run()

            app.button(key="measurements_edit_selection").click().run()
            app.radio(key="app_view").set_value("Read texts").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["selected_chain"], identity)
            self.assertEqual(app.session_state["active_stage"], "T2")
            self.assertEqual(len(app.get("vega_lite_chart")), 0)
            app.run()
            app.radio(key="app_view").set_value("Measurements").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["_measurements_screen"], "selection")
            self.assertEqual(app.multiselect(key="measurements_datasets").value, ["beta"])
            self.assertEqual(app.multiselect(key="measurements_sources").value, ["Human"])
            self.assertEqual(app.multiselect(key="measurements_conditions").value, ["chatgpt"])
            self.assertEqual(app.text_input(key="measurements_search").value, "b1")
            self.assertEqual(app.session_state["_measurements_draft"], expected)
            self.assertEqual(len(app.get("vega_lite_chart")), 0)
            app.button(key="measurements_view_results").click().run()
            self.assertEqual(app.radio(key="measurement_plot_view").value, "27-feature changes")
            self.assertEqual(app.radio(key="feature_comparison_mode").value, "Compare T0 authors")
            self.assertEqual(app.selectbox(key="feature_author_paraphraser").value, "chatgpt")
            self.assertEqual(app.radio(key="feature_author_stage").value, "T2")
            self.assertEqual(app.selectbox(key="feature_author_dataset").value, "beta")
            self.assertEqual(render_author_style.call_args.args[0].selection, expected)
            self.assertEqual(render_author_style.call_args.args[1:], ("chatgpt", 2))
            app.radio(key="feature_comparison_mode").set_value("Compare datasets").run()
            self.assertEqual(app.selectbox(key="feature_dataset_paraphraser").value, "chatgpt")
            self.assertEqual(app.radio(key="feature_dataset_stage").value, "T1")
            self.assertEqual(render_dataset_style.call_args.args[0].selection, expected)
            self.assertEqual(render_dataset_style.call_args.args[1:], ("chatgpt", 1))
            app.radio(key="measurement_plot_view").set_value("Similarity metrics").run()
            self.assertEqual(app.multiselect(key="trajectory_metrics").value, ["BERTScore", "SBERT"])
            self.assertIs(app.session_state["_measurements_result"], applied)
            calculate.assert_called_once()
            load_style.assert_called_once()
            calculate_style.assert_called_once()
            calculate_dataset_style.assert_called_once()
            self.assertEqual(calculate_author_style.call_count, 2)


    def test_manual_selection_keeps_full_literal_text_and_only_active_pair(self):
        app = self.start_app()
        self.assertIsNone(app.session_state["selected_chain"])
        self.assertTrue(app.button(key="stage_next").disabled)
        app.selectbox(key="chain_key").select("k1").run()
        self.assertEqual(self.passages(app), [
            self.passage_html(self.original),
            self.passage_html("Human k1 chatgpt T1 <em>& literal</em>"),
        ])
        identity = app.session_state["selected_chain"]
        self.assertEqual((identity.dataset, identity.key, identity.source, identity.paraphraser),
                         ("alpha", "k1", "Human", "chatgpt"))
        self.assertEqual(identity.chain_id, identity_id("chain", "alpha", "k1", "Human", "chatgpt"))
        self.assertFalse(any(self.original in element.value for element in app.markdown))

    def test_navigation_preserves_t0_and_chain_and_stops_at_both_ends(self):
        app = self.start_app()
        app.selectbox(key="chain_key").select("k1").run()
        identity = app.session_state["selected_chain"]
        self.assertTrue(app.button(key="stage_previous").disabled)
        for button, stage in (("stage_next", "T2"), ("stage_next", "T3"),
                              ("stage_previous", "T2"), ("stage_previous", "T1")):
            app.button(key=button).click().run()
            self.assertEqual(app.session_state["active_stage"], stage)
            self.assertEqual(app.session_state["selected_chain"], identity)
            self.assertEqual(self.passages(app), [
                self.passage_html(self.original),
                self.passage_html(f"Human k1 chatgpt {stage} <em>& literal</em>"),
            ])
            self.assertEqual(app.button(key="stage_next").disabled, stage == "T3")
            self.assertEqual(app.button(key="stage_previous").disabled, stage == "T1")

    def test_random_uses_current_eligible_choices_and_stays_selected(self):
        app = self.start_app()
        app.selectbox(key="chain_source").select("OpenAI").run()
        app.selectbox(key="chain_paraphraser").select("palm").run()
        app.button(key="chain_random").click().run()
        self.assertFalse(app.exception)
        identity = app.session_state["selected_chain"]
        self.assertEqual((identity.dataset, identity.source, identity.paraphraser),
                         ("alpha", "OpenAI", "palm"))
        self.assertIn(identity.key, ("k1", "k2"))
        self.assertEqual(identity.chain_id, identity_id("chain", "alpha", identity.key, "OpenAI", "palm"))
        self.assertEqual(app.selectbox(key="chain_key").value, identity.key)
        app.button(key="stage_next").click().run()
        app.run()
        self.assertEqual(app.session_state["selected_chain"], identity)
        self.assertEqual(app.selectbox(key="chain_key").value, identity.key)
        self.assertEqual(app.session_state["active_stage"], "T2")

    def test_shared_original_does_not_make_rejected_branch_selectable(self):
        app = self.start_app()
        self.assertEqual(app.selectbox(key="chain_key").options, ["k1", "k2"])
        components = importlib.import_module("components")
        with patch.object(components, "choice", side_effect=lambda options: options[-1]) as choose:
            app.button(key="chain_random").click().run()
            self.assertNotIn("shared", choose.call_args.args[0])
            self.assertNotEqual(app.session_state["selected_chain"].key, "shared")
        app.selectbox(key="chain_paraphraser").select("palm").run()
        self.assertEqual(app.selectbox(key="chain_key").options, ["k1", "k2", "shared"])
        app.selectbox(key="chain_key").select("shared").run()
        self.assertEqual(app.session_state["selected_chain"].paraphraser, "palm")
        self.assertEqual(len(self.passages(app)), 2)

    def test_changing_dataset_source_or_setting_clears_old_pair(self):
        app = self.start_app()
        for widget, value in (("chain_source", "OpenAI"),
                              ("chain_paraphraser", "palm"), ("chain_dataset", "beta")):
            app.selectbox(key="chain_key").select("k1").run()
            app.button(key="stage_next").click().run()
            app.selectbox(key=widget).select(value).run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.session_state["selected_chain"])
            self.assertIsNone(app.selectbox(key="chain_key").value)
            self.assertEqual(app.session_state["active_stage"], "T1")
            self.assertEqual(self.passages(app), [])
        self.assertEqual(app.selectbox(key="chain_key").options, ["b1"])

    def test_selected_dataset_is_reused_until_choice_changes(self):
        components = importlib.import_module("components")
        with patch.object(components, "load_prepared_dataset", wraps=components.load_prepared_dataset) as load:
            app = self.start_app()
            app.selectbox(key="chain_key").select("k1").run()
            app.button(key="stage_next").click().run()
            app.button(key="chain_random").click().run()
            self.assertEqual(load.call_count, 1)
            app.selectbox(key="chain_dataset").select("beta").run()
            self.assertFalse(app.exception)
            self.assertEqual(load.call_count, 2)
            cached = app.session_state["_dataset_cache"][1]
            self.assertEqual(set(cached.chains.dataset), {"beta"})
            self.assertEqual(set(cached.texts.dataset), {"beta"})


    def test_invalid_prepared_chain_is_never_rendered(self):
        text_id = identity_id("text", "alpha", "k1", "Human", "chatgpt", 2)
        original = self.text_rows[text_id].copy()
        for invalid in (None, "", " \t\r\n "):
            with self.subTest(invalid=invalid):
                if invalid is None:
                    del self.text_rows[text_id]
                else:
                    self.text_rows[text_id] = {**original, "text": invalid}
                self.write_tables()
                app = self.start_app()
                self.assertTrue(app.error)
                self.assertIsNone(app.session_state["selected_chain"])
                self.assertEqual(self.passages(app), [])
                self.text_rows[text_id] = original.copy()

    def test_changed_prepared_text_invalidates_cached_selected_chain(self):
        app = self.start_app()
        app.selectbox(key="chain_key").select("k1").run()
        self.assertEqual(len(self.passages(app)), 2)
        text_id = identity_id("text", "alpha", "k1", "Human", "chatgpt", 3)
        self.text_rows[text_id]["text"] = "   "
        self.write_tables()
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIsNone(app.session_state["selected_chain"])
        self.assertEqual(self.passages(app), [])

    def test_empty_dataset_disables_selection_without_crashing(self):
        app = self.start_app()
        app.selectbox(key="chain_dataset").select("empty").run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["selected_chain"])
        self.assertTrue(app.selectbox(key="chain_source").disabled)
        self.assertTrue(app.selectbox(key="chain_paraphraser").disabled)
        self.assertTrue(app.selectbox(key="chain_key").disabled)
        self.assertTrue(app.button(key="chain_random").disabled)


if __name__ == "__main__":
    unittest.main()
