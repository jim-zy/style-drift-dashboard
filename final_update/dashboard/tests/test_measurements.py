"""Saved-result joins, unavailable states, and bounded dataset reads."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final_update.dashboard import measurements, prepared
from final_update.dashboard.data import DataReadError


class MeasurementReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.features = [f"feature_{index}" for index in range(27)]
        definitions = [dict(feature=name, label=name, family="test family",
                            unit="fraction", definition="Fixture measurement.")
                       for name in self.features]
        self.write_json("style_feature_definitions.json", definitions)
        self.write_json("metrics_config.json", {"settings": {
            name: {"input_limit": 512} for name in measurements.SEMANTIC_METRICS}})
        self.write_json("metrics_summary.json", {"status": "complete"})
        self.write_json("style_summary.json", {"status": "complete", "configuration": {
            "feature_names": self.features}})
        self.write_json("manifest/preparation.json", {
            "schema_version": 1, "datasets": ["alpha", "beta"]})
        chains, texts, scores, styles, semantics, coverage = [], {}, [], [], [], []
        for dataset in ("alpha", "beta"):
            for setting in ("chatgpt", "palm"):
                chain = dict(dataset=dataset, source="Human", key="k1", condition=setting,
                             chain_id=f"{dataset}-{setting}")
                for depth in range(4):
                    condition = setting if depth else "original"
                    text_id = f"{dataset}-{condition}-{depth}"
                    chain[f"t{depth}_id"] = text_id
                    text = f"Exact {text_id} passage."
                    texts[text_id] = dict(dataset=dataset, source="Human", key="k1",
                        condition=condition, depth=depth, text_id=text_id, text=text,
                        text_sha256=sha256(text.encode()).hexdigest(), version_name=condition)
                chains.append(chain)
                coverage.append(dict(dataset=dataset, source="Human", condition=setting,
                    observed_chains=1, retained_chains=1, excluded_chains=0,
                    chains_with_empty_text=0, chains_missing_stages=0))
                for depth in range(4):
                    original, candidate = texts[chain["t0_id"]], texts[chain[f"t{depth}_id"]]
                    scores.append(dict(dataset=dataset, chain_id=chain["chain_id"], depth=depth,
                        reference_mode="baseline", reference_depth=0,
                        reference_id=original["text_id"], candidate_id=candidate["text_id"],
                        reference_sha256=original["text_sha256"], candidate_sha256=candidate["text_sha256"],
                        available=True, bleu=73.25 if depth == 0 else 50-depth,
                        rougeL_f1=.91 if depth == 0 else .5,
                        bertscore_f1=.88 if depth == 0 else -.3,
                        sbert_cosine=1.0000001 if depth == 0 else .7))
                # Same chain/stage key but wrong reference: the adjacent view must be excluded.
                scores.append({**scores[-3], "reference_mode": "adjacent",
                               "reference_id": "not-a-baseline-reference", "bleu": 999.0})
        for text in texts.values():
            styles.append({**{key: text[key] for key in ("dataset", "text_id", "text_sha256")},
                           "style_status": "ok", **{name: i + text["depth"] / 10
                                                      for i, name in enumerate(self.features)}})
            for metric in measurements.SEMANTIC_METRICS:
                truncated = text["depth"] == 0 or (text["depth"] == 2 and metric == "sbert")
                semantics.append({**{key: text[key] for key in ("dataset", "text_id", "text_sha256")},
                    "metric": metric, "blank": False, "truncated": truncated,
                    "content_fraction_retained": .5 if truncated else 1.,
                    "content_tokens": 1020 if truncated else 20, "input_limit": 512,
                    "retained_content_tokens": 510 if truncated else 20,
                    "token_count": 1022 if truncated else 22})
        self.tables = {"chains": pd.DataFrame(chains), "texts": pd.DataFrame(texts.values()),
            "pair_scores": pd.DataFrame(scores), "style_features": pd.DataFrame(styles),
            "semantic_coverage": pd.DataFrame(semantics), "coverage": pd.DataFrame(coverage),
            "rejected_chains": pd.DataFrame(columns=measurements.REJECTION_COLUMNS)}
        for name, table in self.tables.items():
            self.write_table(name, table)
        self.passages = prepared.load_prepared_dataset(self.directory, "alpha")

    def write_json(self, name, value):
        path = self.directory / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value))

    def write_table(self, name, frame):
        frame.to_parquet(self.directory / f"{name}.parquet", index=False)

    def load(self):
        return measurements.load_dataset_measurements(self.directory, "alpha", self.passages)

    def select(self, loaded=None, chain="alpha-chatgpt"):
        return measurements.select_chain_measurements(loaded or self.load(), self.passages, chain)

    def test_split_score_table_preserves_legacy_measurement_reader(self):
        expected = self.load()
        path = self.directory / "pair_scores.parquet"
        path.unlink()
        path.mkdir()
        frame = self.tables["pair_scores"]
        midpoint = len(frame) // 2
        for index, part in enumerate((frame.iloc[:midpoint], frame.iloc[midpoint:])):
            part.to_parquet(path / f"part-{index:05}.parquet", index=False)
        actual = self.load()
        pd.testing.assert_frame_equal(actual.scores, expected.scores)
        self.assertEqual(actual.issues, expected.issues)
        self.assertNotEqual(actual.signature, expected.signature)

    def test_baseline_only_preserves_values_and_shared_original(self):
        loaded = self.load()
        self.assertEqual(loaded.issues, ())
        self.assertEqual(len(loaded.scores), 8)
        self.assertEqual(len(loaded.style), 7)
        self.assertEqual(len(loaded.semantic_coverage), 14)
        selected = self.select(loaded)
        other = self.select(loaded, "alpha-palm")
        self.assertEqual(selected.scores.shape, (4, 4))
        self.assertEqual(selected.style.shape, (4, 27))
        self.assertEqual(selected.scores.loc[0, "bleu"], 73.25)
        self.assertEqual(selected.scores.loc[0, "sbert_cosine"], 1.0000001)
        self.assertEqual(selected.scores.loc[1, "bertscore_f1"], -.3)
        self.assertNotIn(999., selected.scores.bleu.tolist())
        pd.testing.assert_series_equal(selected.style.loc[0], other.style.loc[0])
        self.assertEqual(selected.issues, ())

    def test_semantic_coverage_retains_reference_and_candidate_separately(self):
        coverage = self.select().semantic_coverage
        self.assertEqual(coverage.shape, (8, 7))
        for metric in measurements.SEMANTIC_METRICS:
            self.assertTrue(coverage.loc[(0, metric), "truncated"])
            self.assertFalse(coverage.loc[(3, metric), "truncated"])
        self.assertFalse(coverage.loc[(2, "bertscore"), "truncated"])
        self.assertTrue(coverage.loc[(2, "sbert"), "truncated"])
        self.assertEqual(coverage.loc[(0, "sbert"), "content_fraction_retained"], .5)

    def test_missing_rows_nan_and_failed_status_are_unavailable_not_zero(self):
        scores = self.tables["pair_scores"].copy()
        scores = scores.loc[~(scores.chain_id.eq("alpha-chatgpt") & scores.depth.eq(3))]
        target = scores.chain_id.eq("alpha-chatgpt") & scores.reference_mode.eq("baseline")
        scores.loc[target & scores.depth.eq(1), "bertscore_f1"] = np.nan
        scores.loc[target & scores.depth.eq(2), "available"] = False
        self.write_table("pair_scores", scores)
        style = self.tables["style_features"].copy()
        style.loc[style.text_id.eq("alpha-chatgpt-2"), "style_status"] = "failed"
        self.write_table("style_features", style)
        coverage = self.tables["semantic_coverage"]
        self.write_table("semantic_coverage", coverage.loc[~(
            coverage.text_id.eq("alpha-chatgpt-3") & coverage.metric.eq("sbert"))])
        selected = self.select()
        self.assertTrue(pd.isna(selected.scores.loc[1, "bertscore_f1"]))
        self.assertTrue(selected.scores.loc[2:].isna().all().all())
        self.assertTrue(selected.style.loc[2].isna().all())
        self.assertTrue(selected.semantic_coverage.loc[(3, "sbert")].isna().all())
        self.assertTrue(selected.issues)

    def test_missing_files_do_not_invent_measurements(self):
        for name in measurements.MEASUREMENT_FILES:
            path = self.directory / name
            path.unlink()
        selected = self.select()
        self.assertTrue(selected.scores.isna().all().all())
        self.assertEqual(selected.style.shape, (4, 0))
        self.assertTrue(selected.semantic_coverage.isna().all().all())
        self.assertTrue(selected.issues)
        # The already validated passages remain usable independently.
        self.assertEqual(len(self.passages.texts), 7)

    def test_component_completion_and_missing_config_do_not_disable_other_results(self):
        self.write_json("metrics_summary.json", {"status": "running"})
        selected = self.select()
        self.assertTrue(selected.scores.isna().all().all())
        self.assertTrue(selected.semantic_coverage.isna().all().all())
        self.assertTrue(selected.style.notna().all().all())
        self.write_json("metrics_summary.json", {"status": "complete"})
        self.write_json("style_summary.json", {"status": "running", "configuration": {
            "feature_names": self.features}})
        selected = self.select()
        self.assertTrue(selected.style.isna().all().all())
        self.assertTrue(selected.scores.notna().all().all())
        self.write_json("style_summary.json", {"status": "complete", "configuration": {
            "feature_names": self.features}})
        (self.directory / "metrics_config.json").unlink()
        selected = self.select()
        self.assertTrue(selected.scores.isna().all().all())
        self.assertTrue(selected.style.notna().all().all())

    def test_bad_reference_hash_or_duplicate_rows_fail_instead_of_pairing(self):
        for column in ("reference_id", "candidate_id", "reference_sha256", "candidate_sha256"):
            with self.subTest(column=column):
                scores = self.tables["pair_scores"].copy()
                scores.loc[0, column] = "wrong"
                self.write_table("pair_scores", scores)
                with self.assertRaisesRegex(DataReadError, "mismatched"):
                    self.load()
        self.write_table("pair_scores", self.tables["pair_scores"])
        for name in ("pair_scores", "style_features", "semantic_coverage"):
            with self.subTest(duplicate=name):
                table = self.tables[name]
                self.write_table(name, pd.concat([table, table.iloc[[0]]], ignore_index=True))
                with self.assertRaisesRegex(DataReadError, "duplicate"):
                    self.load()
                self.write_table(name, table)
        for name in ("style_features", "semantic_coverage"):
            with self.subTest(hash=name):
                table = self.tables[name].copy()
                table.loc[0, "text_sha256"] = "wrong"
                self.write_table(name, table)
                with self.assertRaisesRegex(DataReadError, "hash"):
                    self.load()
                self.write_table(name, self.tables[name])

    def test_empty_saved_measurement_tables_are_unavailable_without_crashing(self):
        for name in ("pair_scores", "style_features", "semantic_coverage"):
            # An exporter may write an empty table before its first saved batch.
            self.write_table(name, pd.DataFrame(columns=self.tables[name].columns))
        selected = self.select()
        self.assertTrue(selected.scores.isna().all().all())
        self.assertTrue(selected.style.isna().all().all())
        self.assertTrue(selected.semantic_coverage.isna().all().all())
        self.assertTrue(selected.issues)

    def test_malformed_nested_metadata_has_a_readable_error(self):
        cases = (("metrics_config.json", {"settings": []}),
                 ("metrics_config.json", {"settings": {"sbert": None}}),
                 ("style_summary.json", {"status": "complete", "configuration": []}),
                 ("style_feature_definitions.json", []))
        for name, value in cases:
            with self.subTest(name=name, value=value):
                path = self.directory / name
                original = path.read_text()
                self.write_json(name, value)
                with self.assertRaises(DataReadError):
                    self.load()
                path.write_text(original)

    def test_reads_project_one_dataset_and_chain_selection_reads_no_files(self):
        with patch.object(measurements, "read_parquet", wraps=measurements.read_parquet) as read:
            loaded = self.load()
            self.assertEqual(read.call_count, 5)
            for call in read.call_args_list:
                self.assertIn(("dataset", "=", "alpha"), call.kwargs["filters"])
                self.assertNotIn("text", call.kwargs["columns"])
                self.assertNotIn("rougeL_precision", call.kwargs["columns"])
            score_call = next(call for call in read.call_args_list
                              if Path(call.args[0]).name == "pair_scores.parquet")
            self.assertIn(("reference_mode", "=", "baseline"), score_call.kwargs["filters"])
            read.reset_mock()
            self.select(loaded)
            self.select(loaded, "alpha-palm")
            read.assert_not_called()

    def test_configuration_and_missing_file_appearance_invalidate_signature(self):
        for name in measurements.METADATA_FILES:
            with self.subTest(name=name):
                before = measurements.measurement_signature(self.directory, "alpha")
                path = self.directory / name
                path.write_text(path.read_text() + "\n")
                self.assertNotEqual(measurements.measurement_signature(self.directory, "alpha"), before)
        path = self.directory / "pair_scores.parquet"
        path.unlink()
        before = measurements.measurement_signature(self.directory, "alpha")
        self.write_table("pair_scores", self.tables["pair_scores"])
        self.assertNotEqual(measurements.measurement_signature(self.directory, "alpha"), before)

    def test_stale_passages_and_wrong_chain_cannot_be_joined(self):
        loaded = self.load()
        with self.assertRaisesRegex(DataReadError, "not in"):
            self.select(loaded, "beta-chatgpt")
        path = self.directory / "manifest/preparation.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "changed"):
            self.load()
        fresh = prepared.load_prepared_dataset(self.directory, "alpha")
        with self.assertRaisesRegex(DataReadError, "different export"):
            measurements.select_chain_measurements(loaded, fresh, "alpha-chatgpt")


if __name__ == "__main__":
    unittest.main()
