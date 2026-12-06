"""Reference-scale and paired signed-change checks for the 27-feature heatmap."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from final_update.dashboard import cohorts, parquet_io, style_cohorts
from final_update.dashboard.data import DataReadError


class StyleCohortTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.features = [f"feature-{i:02}" for i in range(27)]
        self.definitions = [dict(feature=name, label=f"Feature {i}", family="Example family",
                                 unit="count", definition=f"Definition of feature {i}.")
                            for i, name in enumerate(self.features)]
        self.summary = dict(status="complete", configuration=dict(feature_names=self.features, full_passage=True))
        self.json("manifest/preparation.json", dict(schema_version=1, datasets=["alpha", "beta"]))
        self.json("style_feature_definitions.json", self.definitions)
        self.json("style_summary.json", self.summary)
        chains, texts, styles = [], {}, {}
        for dataset, condition, base, change in (
            ("alpha", "chatgpt", 2., 2.), ("alpha", "palm", 2., -2.),
            ("alpha", "dipper", 2., 4.), ("beta", "chatgpt", 6., 12.),
        ):
            chain = dict(dataset=dataset, key="same-key", source="Human", condition=condition,
                         chain_id=f"{dataset}-{condition}", complete_chain=True)
            for depth in range(4):
                setting = condition if depth else "original"
                text_id = f"{dataset}-{setting}-{depth}"
                chain[f"t{depth}_id"] = text_id
                text = f"Full text for {text_id}."
                metadata = dict(text_id=text_id, dataset=dataset, key="same-key", source="Human",
                                condition=setting, depth=depth, text_sha256=sha256(text.encode()).hexdigest())
                texts[text_id] = dict(metadata, text=text, blank=False, character_count=len(text))
                values = {name: base + change * depth + i for i, name in enumerate(self.features)}
                values[self.features[1]] = 9 + change * depth  # Constant T0 scale, nonzero changes.
                styles[text_id] = dict(metadata, **values, style_status="ok")
            chains.append(chain)
        self.styles = pd.DataFrame(styles.values())
        self.write("chains", pd.DataFrame(chains))
        self.write("texts", pd.DataFrame(texts.values()))
        self.write("style_features", self.styles)
        self.catalog = cohorts.load_chain_catalog(self.directory)

    def json(self, name, value):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def write(self, name, frame):
        frame.to_parquet(self.directory / f"{name}.parquet", index=False)

    def load(self):
        return style_cohorts.load_style_population(self.directory, self.catalog)

    def aggregate(self, population=None, ids=None):
        return style_cohorts.aggregate_style_selection(population or self.load(), self.catalog,
            self.catalog.chain_id if ids is None else ids)

    def cells(self, result, feature=0):
        return result.cells.loc[result.cells.feature.eq(self.features[feature])].set_index("depth")

    def test_fixed_reference_deduplicates_shared_t0_and_never_refits_selection(self):
        population = self.load()
        self.assertEqual(population.reference_text_count, 2)
        self.assertEqual(population.reference_counts.iloc[0], 2)
        self.assertEqual(population.scales.iloc[0], 2.)  # Population SD of [2, 6].
        self.assertNotEqual(population.scales.iloc[0], np.std([2, 2, 2, 6]))
        one = self.cells(self.aggregate(population, ["alpha-chatgpt"]))
        beta = self.cells(self.aggregate(population, ["beta-chatgpt"]))
        self.assertEqual(one.reference_scale.tolist(), [2.] * 4)
        self.assertEqual(beta.reference_scale.tolist(), [2.] * 4)
        np.testing.assert_allclose(one.standardized_change, [0, 1, 2, 3])
        np.testing.assert_allclose(beta.standardized_change, [0, 6, 12, 18])

    def test_signed_changes_cancel_and_group_weight_is_per_chain_not_per_dataset(self):
        population = self.load()
        cancel = self.cells(self.aggregate(population, ["alpha-chatgpt", "alpha-palm"]))
        np.testing.assert_allclose(cancel.standardized_change, [0, 0, 0, 0])
        all_chains = self.cells(self.aggregate(population))
        np.testing.assert_allclose(all_chains.raw_change, [0, 4, 8, 12])
        np.testing.assert_allclose(all_chains.standardized_change, [0, 2, 4, 6])
        np.testing.assert_allclose(all_chains.baseline_mean, [3, 3, 3, 3])
        np.testing.assert_allclose(all_chains.stage_mean, [3, 7, 11, 15])
        self.assertNotAlmostEqual(all_chains.loc[1, "raw_change"], (4 / 3 + 12) / 2)

    def test_complete_27_by_4_cells_and_one_chain_preserve_raw_values(self):
        result = self.aggregate(ids=["alpha-chatgpt", "alpha-chatgpt"])
        self.assertEqual(result.chain_count, 1)
        self.assertEqual(len(result.cells), 108)
        self.assertEqual(result.cells.feature.drop_duplicates().tolist(), self.features)
        np.testing.assert_allclose(self.cells(result).stage_mean, [2, 4, 6, 8])
        self.assertTrue(result.cells.eligible_chains.eq(1).all())
        self.assertEqual(result.cells.definition.iloc[0], self.definitions[0]["definition"])

    def test_missing_and_nonfinite_feature_values_use_fixed_feature_specific_cohort(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                frame = self.styles.copy()
                frame.loc[frame.text_id.eq("alpha-dipper-2"), self.features[0]] = value
                self.write("style_features", frame)
                result = self.aggregate()
                missing = self.cells(result)
                self.assertEqual(missing.eligible_chains.tolist(), [3] * 4)
                np.testing.assert_allclose(missing.raw_change, [0, 4, 8, 12])
                np.testing.assert_allclose(missing.baseline_mean, [10 / 3] * 4)
                self.assertEqual(self.cells(result, 2).eligible_chains.tolist(), [4] * 4)

    def test_zero_scale_is_unavailable_including_t0_but_raw_values_remain(self):
        result = self.aggregate(ids=["alpha-chatgpt"])
        constant = self.cells(result, 1)
        self.assertTrue(constant.standardized_change.isna().all())
        self.assertTrue(constant.reference_scale.eq(0).all())
        np.testing.assert_allclose(constant.baseline_mean, [9] * 4)
        np.testing.assert_allclose(constant.stage_mean, [9, 11, 13, 15])
        np.testing.assert_allclose(constant.raw_change, [0, 2, 4, 6])

    def test_missing_rows_and_failed_status_are_not_zero(self):
        for missing_row in (True, False):
            with self.subTest(missing_row=missing_row):
                frame = self.styles.copy()
                if missing_row:
                    frame = frame.loc[frame.text_id.ne("beta-chatgpt-3")]
                else:
                    frame.loc[frame.text_id.eq("beta-chatgpt-3"), "style_status"] = "failed"
                self.write("style_features", frame)
                result = self.aggregate(ids=["beta-chatgpt"])
                self.assertTrue(result.cells.eligible_chains.eq(0).all())
                self.assertTrue(result.cells.stage_mean.isna().all())
                self.assertTrue(result.cells.standardized_change.isna().all())
                self.assertTrue(result.issues)

    def test_unknown_metadata_hash_and_duplicates_fail_clearly(self):
        for column, value in (("dataset", "wrong"), ("key", "wrong"), ("source", "wrong"),
                              ("condition", "wrong"), ("depth", 8), ("text_sha256", "wrong"),
                              ("text_id", "outside"), ("style_status", None)):
            with self.subTest(column=column):
                frame = self.styles.copy()
                frame.loc[0, column] = value
                self.write("style_features", frame)
                with self.assertRaises(DataReadError):
                    self.load()
        self.write("style_features", pd.concat([self.styles, self.styles.iloc[[0]]], ignore_index=True))
        with self.assertRaisesRegex(DataReadError, "duplicate"):
            self.load()

    def test_missing_incomplete_and_mismatched_configuration_are_unavailable(self):
        for summary in ({"status": "running"}, {"status": "complete", "configuration": []},
                        {"status": "complete", "configuration": {"feature_names": self.features[:-1]}},
                        {"status": "complete", "configuration": {"feature_names": self.features, "full_passage": False}}):
            with self.subTest(summary=summary):
                self.json("style_summary.json", summary)
                with self.assertRaises(DataReadError):
                    self.load()
        self.json("style_summary.json", self.summary)
        self.json("style_feature_definitions.json", self.definitions[:-1])
        with self.assertRaisesRegex(DataReadError, "27 unique"):
            self.load()
        self.json("style_feature_definitions.json", self.definitions)
        (self.directory / "style_features.parquet").unlink()
        with self.assertRaisesRegex(DataReadError, "Cannot read"):
            self.load()

    def test_nonnumeric_feature_fails_instead_of_becoming_a_zero(self):
        frame = self.styles.copy()
        frame[self.features[0]] = frame[self.features[0]].astype(str)
        frame.loc[0, self.features[0]] = "not-a-number"
        self.write("style_features", frame)
        with self.assertRaisesRegex(DataReadError, "nonnumeric"):
            self.load()

    def test_empty_unknown_and_stale_selection(self):
        population = self.load()
        empty = self.aggregate(population, [])
        self.assertEqual(empty.chain_count, 0)
        self.assertEqual(len(empty.cells), 108)
        self.assertTrue(empty.cells.standardized_change.isna().all())
        with self.assertRaisesRegex(DataReadError, "outside"):
            self.aggregate(population, ["unknown"])
        summary = self.directory / "style_summary.json"
        summary.write_text(summary.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "style data changed"):
            self.aggregate(population)
        manifest = self.directory / "manifest/preparation.json"
        manifest.write_text(manifest.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "catalog changed"):
            self.load()

    def test_parquet_scan_is_bounded_and_never_projects_full_text(self):
        original = pq.ParquetFile
        calls = []

        class RecordingFile:
            def __init__(self, *args, **kwargs):
                self.source = original(*args, **kwargs)
            def __enter__(self):
                self.source.__enter__()
                return self
            def __exit__(self, *args):
                return self.source.__exit__(*args)
            @property
            def schema_arrow(self):
                return self.source.schema_arrow
            def iter_batches(self, **kwargs):
                calls.append(kwargs)
                return self.source.iter_batches(**kwargs)

        with patch.object(parquet_io.pq, "ParquetFile", RecordingFile):
            self.load()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["batch_size"], 4096)
        self.assertNotIn("text", calls[0]["columns"])
        self.assertEqual(set(calls[0]["columns"]), set(style_cohorts.TEXT_FIELDS) | {"style_status"} | set(self.features))

    def test_split_features_preserve_reference_scales_and_changes(self):
        expected_population = self.load()
        expected = self.aggregate(expected_population)
        path = self.directory / "style_features.parquet"
        path.unlink()
        path.mkdir()
        midpoint = len(self.styles) // 2
        for index, frame in enumerate((self.styles.iloc[:midpoint], self.styles.iloc[midpoint:])):
            frame.to_parquet(path / f"part-{index:05}.parquet", index=False)
        actual_population = self.load()
        actual = self.aggregate(actual_population)
        pd.testing.assert_frame_equal(actual_population.values, expected_population.values)
        pd.testing.assert_series_equal(actual_population.scales, expected_population.scales)
        pd.testing.assert_frame_equal(actual.cells, expected.cells)
        self.assertEqual(actual.issues, expected.issues)


if __name__ == "__main__":
    unittest.main()
