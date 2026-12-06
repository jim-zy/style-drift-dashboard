"""Whole-catalog identity checks and equal-chain aggregation regressions."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final_update.dashboard import cohorts
from final_update.dashboard.data import DataReadError


class CohortTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.json("manifest/preparation.json", {"schema_version": 1, "datasets": ["alpha", "beta"]})
        self.json("metrics_config.json", {"settings": {
            metric: {"input_limit": 512} for metric in cohorts.SEMANTIC_METRICS}})
        self.json("metrics_summary.json", {"status": "complete"})
        chains, texts, scores, coverage = [], {}, [], []
        for dataset, source, condition, value in (
            ("alpha", "Human", "chatgpt", 10), ("alpha", "Human", "palm", 20),
            ("alpha", "Human", "dipper", 30), ("beta", "OpenAI", "chatgpt", 90),
        ):
            chain = dict(dataset=dataset, source=source, key="same-key", condition=condition,
                         chain_id=f"{dataset}-{condition}", complete_chain=True)
            for depth in range(4):
                setting = condition if depth else "original"
                text_id = f"{dataset}-{source}-{setting}-{depth}"
                chain[f"t{depth}_id"] = text_id
                text = f"Full passage {text_id}: this must not be loaded by the measurement page."
                texts[text_id] = dict(dataset=dataset, source=source, key="same-key", condition=setting,
                    depth=depth, text_id=text_id, text=text, text_sha256=sha256(text.encode()).hexdigest(),
                    blank=False, character_count=len(text))
            chains.append(chain)
            for depth in range(4):
                original, candidate = texts[chain["t0_id"]], texts[chain[f"t{depth}_id"]]
                scores.append(dict(dataset=dataset, chain_id=chain["chain_id"], depth=depth,
                    reference_mode="baseline", reference_depth=0, reference_id=original["text_id"],
                    candidate_id=candidate["text_id"], reference_sha256=original["text_sha256"],
                    candidate_sha256=candidate["text_sha256"], available=True,
                    bleu=100. if depth == 0 else value - (depth - 1),
                    rougeL_f1=1. if depth == 0 else value / 100 - depth / 100,
                    bertscore_f1=.8 if depth == 0 else value / 100 - .5 - depth / 100,
                    sbert_cosine=1.0000001 if depth == 0 else value / 100))
            scores.append({**scores[-3], "reference_mode": "adjacent", "reference_id": "wrong-adjacent-id", "bleu": 999.})
        for text in texts.values():
            for metric in cohorts.SEMANTIC_METRICS:
                truncated = (metric == "bertscore" and text["dataset"] == "alpha" and text["depth"] == 0) or (
                    metric == "sbert" and text["dataset"] == "beta" and text["depth"] == 3)
                coverage.append({key: text[key] for key in ("text_id", "text_sha256")}
                                | dict(metric=metric, truncated=truncated, input_limit=512))
        self.tables = {"chains": pd.DataFrame(chains), "texts": pd.DataFrame(texts.values()),
                       "pair_scores": pd.DataFrame(scores), "semantic_coverage": pd.DataFrame(coverage)}
        for name, frame in self.tables.items():
            self.write(name, frame)
        self.catalog = cohorts.load_chain_catalog(self.directory)

    def json(self, name, value):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def write(self, name, frame):
        frame.to_parquet(self.directory / f"{name}.parquet", index=False)

    def aggregate(self, ids=None):
        return cohorts.aggregate_selection(self.directory, self.catalog,
            self.catalog.chain_id if ids is None else ids)

    def test_all_datasets_weight_chains_equally_not_dataset_means(self):
        result = self.aggregate()
        self.assertEqual(result.chain_count, 4)
        self.assertEqual(result.datasets, ("alpha", "beta"))
        self.assertEqual(result.sources, ("Human", "OpenAI"))
        self.assertEqual(result.metric_counts, {metric: 4 for metric in cohorts.METRICS})
        np.testing.assert_allclose(result.scores.bleu, [100, 37.5, 36.5, 35.5])
        self.assertNotEqual(result.scores.loc[1, "bleu"], 55)  # Unweighted mean of two dataset means.
        self.assertEqual(result.scores.loc[0, "sbert_cosine"], 1.0000001)
        self.assertLess(result.scores.loc[1, "bertscore_f1"], 0)
        self.assertEqual(result.issues, ())

    def test_split_catalog_scores_and_coverage_preserve_aggregated_results(self):
        expected = self.aggregate()
        for name, frame in self.tables.items():
            path = self.directory / f"{name}.parquet"
            path.unlink()
            path.mkdir()
            midpoint = len(frame) // 2
            for index, part in enumerate((frame.iloc[:midpoint], frame.iloc[midpoint:])):
                part.to_parquet(path / f"part-{index:05}.parquet", index=False)
        self.catalog = cohorts.load_chain_catalog(self.directory)
        actual = self.aggregate()
        pd.testing.assert_frame_equal(actual.scores, expected.scores)
        pd.testing.assert_frame_equal(actual.coverage, expected.coverage)
        self.assertEqual(actual.metric_counts, expected.metric_counts)
        self.assertEqual(actual.chain_count, expected.chain_count)
        self.assertEqual(actual.issues, expected.issues)

        before = cohorts.aggregate_signature(self.directory)
        part = self.directory / "pair_scores.parquet/part-00001.parquet"
        changed = pd.read_parquet(part)
        changed.loc[changed.index[0], "bleu"] = 42.
        changed.to_parquet(part, index=False)
        self.assertNotEqual(cohorts.aggregate_signature(self.directory), before)

    def test_one_chain_reproduces_saved_values_and_duplicate_selection_is_deduplicated(self):
        result = self.aggregate(["alpha-chatgpt", "alpha-chatgpt"])
        expected = self.tables["pair_scores"].loc[
            self.tables["pair_scores"].chain_id.eq("alpha-chatgpt") & self.tables["pair_scores"].reference_mode.eq("baseline")
        ].sort_values("depth")
        np.testing.assert_allclose(result.scores.to_numpy(), expected[list(cohorts.METRICS)].to_numpy())
        self.assertEqual(result.chain_count, 1)
        self.assertEqual(result.metric_counts["bleu"], 1)

    def test_missing_stage_excludes_only_that_metrics_chain_at_every_depth(self):
        frame = self.tables["pair_scores"].copy()
        frame.loc[frame.chain_id.eq("alpha-dipper") & frame.depth.eq(2), "bertscore_f1"] = np.nan
        self.write("pair_scores", frame)
        result = self.aggregate()
        self.assertEqual(result.chain_count, 4)
        self.assertEqual(result.metric_counts["bertscore_f1"], 3)
        self.assertEqual(result.metric_counts["bleu"], 4)
        expected = frame.loc[frame.reference_mode.eq("baseline") & ~frame.chain_id.eq("alpha-dipper")].groupby("depth").bertscore_f1.mean()
        np.testing.assert_allclose(result.scores.bertscore_f1, expected)
        self.assertEqual(result.coverage.xs("bertscore", level="metric").eligible_chains.tolist(), [3] * 4)

    def test_semantic_counts_include_shared_t0_and_candidate_and_unknown_coverage(self):
        result = self.aggregate()
        self.assertEqual(result.coverage.xs("bertscore", level="metric").truncated_chains.tolist(), [3] * 4)
        self.assertEqual(result.coverage.xs("sbert", level="metric").truncated_chains.tolist(), [0, 0, 0, 1])
        frame = self.tables["semantic_coverage"]
        self.write("semantic_coverage", frame.loc[~(frame.text_id.eq("alpha-Human-original-0") & frame.metric.eq("sbert"))])
        result = self.aggregate()
        self.assertEqual(result.coverage.xs("sbert", level="metric").unknown_chains.tolist(), [3] * 4)
        self.assertEqual(result.metric_counts["sbert_cosine"], 4)

    def test_metadata_catalog_keeps_same_key_branches_and_never_projects_passages(self):
        with patch.object(cohorts, "read_parquet", wraps=cohorts.read_parquet) as read:
            catalog = cohorts.load_chain_catalog(self.directory)
        self.assertEqual(len(catalog), 4)
        self.assertEqual(catalog.key.nunique(), 1)
        self.assertEqual(catalog.t0_id.nunique(), 2)
        self.assertIn("paraphraser", catalog)
        for call in read.call_args_list:
            self.assertNotIn("text", call.kwargs["columns"])
        with patch.object(cohorts, "_selected_batches", wraps=cohorts._selected_batches) as batches:
            self.aggregate()
        self.assertEqual({call.args[0].name for call in batches.call_args_list}, {"pair_scores.parquet", "semantic_coverage.parquet"})
        for call in batches.call_args_list:
            self.assertNotIn("text", call.args[1])

    def test_catalog_rejects_wrong_stage_identity_or_blank_flag(self):
        for column, value in (("source", "wrong"), ("condition", "palm"), ("blank", True)):
            with self.subTest(column=column):
                frame = self.tables["texts"].copy()
                frame.loc[frame.text_id.eq("alpha-Human-chatgpt-1"), column] = value
                self.write("texts", frame)
                with self.assertRaises(DataReadError):
                    cohorts.load_chain_catalog(self.directory)
        self.write("texts", self.tables["texts"])

    def test_score_identity_hash_and_duplicates_fail_instead_of_silently_averaging(self):
        for column in ("reference_id", "candidate_id", "reference_sha256", "candidate_sha256"):
            with self.subTest(column=column):
                frame = self.tables["pair_scores"].copy()
                frame.loc[0, column] = "wrong"
                self.write("pair_scores", frame)
                with self.assertRaisesRegex(DataReadError, "mismatched"):
                    self.aggregate()
        for name in ("pair_scores", "semantic_coverage"):
            self.write("pair_scores", self.tables["pair_scores"])
            with self.subTest(duplicate=name):
                frame = self.tables[name]
                self.write(name, pd.concat([frame, frame.iloc[[0]]], ignore_index=True))
                with self.assertRaisesRegex(DataReadError, "duplicate"):
                    self.aggregate()
                self.write(name, frame)

    def test_empty_unknown_missing_and_incomplete_results_are_explicit(self):
        empty = self.aggregate([])
        self.assertEqual(empty.chain_count, 0)
        self.assertTrue(empty.scores.isna().all().all())
        with self.assertRaisesRegex(DataReadError, "outside"):
            self.aggregate(["unknown"])
        self.json("metrics_summary.json", {"status": "running"})
        incomplete = self.aggregate()
        self.assertEqual(incomplete.chain_count, 4)
        self.assertTrue(incomplete.scores.isna().all().all())
        self.assertTrue(incomplete.issues)
        self.json("metrics_summary.json", {"status": "complete"})
        (self.directory / "pair_scores.parquet").unlink()
        missing = self.aggregate()
        self.assertTrue(missing.scores.isna().all().all())
        self.assertEqual(missing.metric_counts["bleu"], 0)

    def test_unselected_score_rows_do_not_enter_or_block_the_selected_trajectory(self):
        frame = self.tables["pair_scores"].copy()
        frame.loc[frame.chain_id.eq("beta-chatgpt"), "reference_id"] = "unselected-bad-reference"
        self.write("pair_scores", frame)
        result = self.aggregate(["alpha-chatgpt"])
        self.assertEqual(result.metric_counts["bleu"], 1)
        np.testing.assert_allclose(result.scores.bleu, [100, 10, 9, 8])

    def test_malformed_metric_configuration_has_a_readable_error(self):
        for value in ({"settings": []}, {"settings": {"sbert": None}},
                      {"settings": {"sbert": {"input_limit": [512]}}}):
            with self.subTest(value=value):
                self.json("metrics_config.json", value)
                with self.assertRaises(DataReadError):
                    self.aggregate()

    def test_signature_changes_and_stale_catalog_are_detected(self):
        before = cohorts.aggregate_signature(self.directory)
        config = self.directory / "metrics_config.json"
        config.write_text(config.read_text() + "\n")
        self.assertNotEqual(before, cohorts.aggregate_signature(self.directory))
        self.assertEqual(self.catalog.attrs["signature"], cohorts.catalog_signature(self.directory))
        manifest = self.directory / "manifest/preparation.json"
        manifest.write_text(manifest.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "catalog changed"):
            self.aggregate()


if __name__ == "__main__":
    unittest.main()
