"""Across-dataset feature summaries keep each dataset's own selected originals."""

import unittest

import numpy as np
import pandas as pd

from final_update.dashboard import cohorts, style_cohorts
from final_update.dashboard.data import DataReadError, PARAPHRASERS
from final_update.dashboard.tests import test_style_cohorts as style_fixture


class DatasetStyleCohortTests(unittest.TestCase):
    setUp = style_fixture.StyleCohortTests.setUp
    json = style_fixture.StyleCohortTests.json
    write = style_fixture.StyleCohortTests.write
    load = style_fixture.StyleCohortTests.load

    def compare(self, population=None, ids=None, catalog=None):
        return style_cohorts.aggregate_dataset_style_comparison(
            population or self.load(), self.catalog if catalog is None else catalog,
            self.catalog.chain_id if ids is None else ids,
        )

    def cells(self, result, dataset="alpha", paraphraser="chatgpt", feature=0):
        frame = result.cells
        return frame.loc[frame.dataset.eq(dataset) & frame.paraphraser.eq(paraphraser)
                         & frame.feature.eq(self.features[feature])].set_index("depth")

    def add_alpha_original(self, key="second-key", source="Human", base=6., change=-2.):
        chains = pd.read_parquet(self.directory / "chains.parquet")
        texts = pd.read_parquet(self.directory / "texts.parquet")
        chain = chains.loc[chains.chain_id.eq("alpha-chatgpt")].copy()
        chain["key"], chain["source"], chain["chain_id"] = key, source, "extra-chain"
        new_texts, new_styles = [], []
        for depth in range(4):
            original_id = f"alpha-{'chatgpt' if depth else 'original'}-{depth}"
            new_id = f"extra-{depth}"
            chain[f"t{depth}_id"] = new_id
            for frame, target in ((texts, new_texts), (self.styles, new_styles)):
                row = frame.loc[frame.text_id.eq(original_id)].copy()
                row["text_id"], row["key"], row["source"] = new_id, key, source
                if frame is self.styles:
                    for index, name in enumerate(self.features):
                        row[name] = base + index + change * depth
                    row[self.features[1]] = 9 + change * depth
                target.append(row)
        self.styles = pd.concat([self.styles, *new_styles], ignore_index=True)
        self.write("style_features", self.styles)
        self.write("chains", pd.concat([chains, chain], ignore_index=True))
        self.write("texts", pd.concat([texts, *new_texts], ignore_index=True))
        self.catalog = cohorts.load_chain_catalog(self.directory)

    def test_same_document_key_in_two_datasets_is_never_matched_or_pooled(self):
        result = self.compare()
        self.assertEqual(result.selected_chain_count, 4)
        self.assertEqual(result.datasets, ("alpha", "beta"))
        self.assertEqual(result.paraphrasers, tuple(p for p in PARAPHRASERS
                                                  if p in {"chatgpt", "palm", "dipper"}))
        self.assertEqual(len(result.cells), 2 * 3 * 27 * 4)
        np.testing.assert_allclose(self.cells(result).standardized_change, [0, 1, 2, 3])
        np.testing.assert_allclose(self.cells(result, "beta").standardized_change, [0, 6, 12, 18])
        self.assertTrue(self.cells(result).baseline_mean.eq(2).all())
        self.assertTrue(self.cells(result, "beta").baseline_mean.eq(6).all())

    def test_only_applied_chains_contribute_without_intersecting_other_paraphrasers(self):
        result = self.compare(ids=["alpha-palm", "beta-chatgpt", "beta-chatgpt"])
        self.assertEqual(result.selected_chain_count, 2)
        self.assertTrue(self.cells(result, "alpha", "palm").eligible_chains.eq(1).all())
        self.assertTrue(self.cells(result, "beta", "chatgpt").eligible_chains.eq(1).all())
        # Catalog branches for alpha-chatgpt are not silently added.
        empty = self.cells(result, "alpha", "chatgpt")
        self.assertTrue(empty.chain_count.eq(0).all())
        self.assertTrue(empty.eligible_chains.eq(0).all())
        self.assertTrue(empty.standardized_change.isna().all())
        self.assertTrue(empty.baseline_mean.isna().all())

    def test_signed_mean_cancellation_and_absolute_change_within_each_group(self):
        self.add_alpha_original()
        population = self.load()
        result = self.compare(population)
        alpha = self.cells(result)
        self.assertTrue(alpha.chain_count.eq(2).all())
        np.testing.assert_allclose(alpha.raw_change, [0, 0, 0, 0])
        np.testing.assert_allclose(alpha.mean_absolute_change,
                                   np.array([0, 2, 4, 6]) / population.scales.iloc[0])
        np.testing.assert_allclose(alpha.increase_fraction, [0, .5, .5, .5])
        np.testing.assert_allclose(alpha.decrease_fraction, [0, .5, .5, .5])
        np.testing.assert_allclose(alpha.unchanged_fraction, [1, 0, 0, 0])
        self.assertTrue(self.cells(result, "beta").chain_count.eq(1).all())

    def test_same_dataset_and_key_with_different_authors_remain_distinct_originals(self):
        self.add_alpha_original(key="same-key", source="OpenAI", change=4.)
        population = self.load()
        result = self.compare(population, ["alpha-chatgpt", "extra-chain"])
        self.assertEqual(result.datasets, ("alpha",))
        cells = self.cells(result)
        self.assertTrue(cells.eligible_chains.eq(2).all())
        np.testing.assert_allclose(cells.baseline_mean, [4] * 4)
        np.testing.assert_allclose(cells.raw_change, [0, 3, 6, 9])
        only_machine = self.compare(population, ["extra-chain"])
        np.testing.assert_allclose(self.cells(only_machine).raw_change, [0, 4, 8, 12])

    def test_missing_stage_uses_fixed_eligible_chains_without_affecting_other_groups(self):
        self.add_alpha_original(change=4.)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                frame = self.styles.copy()
                frame.loc[frame.text_id.eq("extra-2"), self.features[0]] = value
                self.write("style_features", frame)
                result = self.compare()
                alpha = self.cells(result)
                self.assertTrue(alpha.chain_count.eq(2).all())
                self.assertTrue(alpha.eligible_chains.eq(1).all())
                np.testing.assert_allclose(alpha.raw_change, [0, 2, 4, 6])
                self.assertTrue(self.cells(result, feature=2).eligible_chains.eq(2).all())
                np.testing.assert_allclose(self.cells(result, "beta").raw_change, [0, 12, 24, 36])

    def test_fixed_reference_scale_and_t0_remain_consistent(self):
        population = self.load()
        for selected in (["alpha-chatgpt"], ["beta-chatgpt"], list(self.catalog.chain_id)):
            result = self.compare(population, selected)
            self.assertEqual(result.reference_text_count, 2)
            finite = result.cells.loc[result.cells.reference_scale.gt(0)
                                      & result.cells.eligible_chains.gt(0)]
            self.assertTrue(finite.reference_scale.eq(2).all())
            t0 = finite.loc[finite.depth.eq(0)]
            self.assertTrue(t0.standardized_change.eq(0).all())
            self.assertTrue(t0.mean_absolute_change.eq(0).all())
            self.assertTrue(t0.unchanged_fraction.eq(1).all())
        zero = self.cells(self.compare(population), feature=1)
        self.assertTrue(zero.standardized_change.isna().all())
        self.assertTrue(zero.mean_absolute_change.isna().all())
        np.testing.assert_allclose(zero.raw_change, [0, 2, 4, 6])

    def test_empty_unknown_conflicting_and_stale_selections(self):
        population = self.load()
        empty = self.compare(population, [])
        self.assertEqual(empty.selected_chain_count, 0)
        self.assertEqual(empty.datasets, ())
        self.assertEqual(empty.paraphrasers, ())
        self.assertEqual(tuple(empty.cells.columns), style_cohorts.DATASET_COMPARISON_COLUMNS)
        with self.assertRaisesRegex(DataReadError, "outside"):
            self.compare(population, ["unknown"])
        altered = self.catalog.copy()
        altered.loc[altered.chain_id.eq("alpha-palm"), "t0_id"] = "beta-original-0"
        with self.assertRaisesRegex(DataReadError, "conflicting identities"):
            self.compare(population, catalog=altered)
        altered = self.catalog.copy()
        altered.loc[altered.chain_id.eq("alpha-chatgpt"), "t2_id"] = "missing"
        with self.assertRaisesRegex(DataReadError, "missing from the cached"):
            self.compare(population, catalog=altered)
        altered = self.catalog.copy()
        altered.attrs["signature"] = ("changed",)
        with self.assertRaisesRegex(DataReadError, "catalog changed"):
            self.compare(population, catalog=altered)
        summary = self.directory / "style_summary.json"
        summary.write_text(summary.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "style data changed"):
            self.compare(population)


if __name__ == "__main__":
    unittest.main()
