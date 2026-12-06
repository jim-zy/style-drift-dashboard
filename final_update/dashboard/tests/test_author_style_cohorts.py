"""Author comparisons preserve applied chains and each chain's own T0."""

import unittest

import numpy as np

from final_update.dashboard import style_cohorts
from final_update.dashboard.data import DataReadError, PARAPHRASERS
from final_update.dashboard.tests import test_dataset_style_cohorts as dataset_fixture
from final_update.dashboard.tests import test_style_cohorts as style_fixture


class AuthorStyleCohortTests(unittest.TestCase):
    setUp = style_fixture.StyleCohortTests.setUp
    json = style_fixture.StyleCohortTests.json
    write = style_fixture.StyleCohortTests.write
    load = style_fixture.StyleCohortTests.load
    add_alpha_original = dataset_fixture.DatasetStyleCohortTests.add_alpha_original

    def compare(self, population=None, ids=None, catalog=None, dataset=None):
        return style_cohorts.aggregate_author_style_comparison(
            population or self.load(), self.catalog if catalog is None else catalog,
            self.catalog.chain_id if ids is None else ids, dataset=dataset,
        )

    def cells(self, result, author="Human", paraphraser="chatgpt", feature=0):
        frame = result.cells
        return frame.loc[frame.source.eq(author) & frame.paraphraser.eq(paraphraser)
                         & frame.feature.eq(self.features[feature])].set_index("depth")

    def test_same_key_with_distinct_author_originals_keeps_own_t0_and_all_branches(self):
        self.add_alpha_original(key="same-key", source="OpenAI", base=6., change=4.)
        population = self.load()
        result = self.compare(population, ["alpha-chatgpt", "extra-chain", "alpha-palm"])
        self.assertEqual(result.selected_chain_count, 3)
        self.assertEqual(result.datasets, ("alpha",))
        self.assertEqual(result.authors, ("Human", "OpenAI"))
        self.assertEqual(result.paraphrasers, tuple(p for p in PARAPHRASERS
                                                  if p in {"chatgpt", "palm"}))
        self.assertEqual(len(result.cells), 2 * 2 * 27 * 4)
        human, machine = self.cells(result), self.cells(result, "OpenAI")
        np.testing.assert_allclose(human.raw_change, [0, 2, 4, 6])
        np.testing.assert_allclose(machine.raw_change, [0, 4, 8, 12])
        self.assertTrue(human.baseline_mean.eq(2).all())
        self.assertTrue(machine.baseline_mean.eq(6).all())
        self.assertTrue(self.cells(result, paraphraser="palm").eligible_chains.eq(1).all())
        missing = self.cells(result, "OpenAI", "palm")
        self.assertTrue(missing.chain_count.eq(0).all())
        self.assertTrue(missing.standardized_change.isna().all())

    def test_pooled_mean_weights_chains_not_datasets_and_preserves_direction_details(self):
        self.add_alpha_original(change=-2.)
        population = self.load()
        result = self.compare(population)
        pooled = self.cells(result)
        self.assertEqual(result.selected_chain_count, 5)
        self.assertEqual(result.datasets, ("alpha", "beta"))
        self.assertTrue(pooled.chain_count.eq(3).all())
        self.assertTrue(pooled.dataset_counts.eq("alpha: 2 · beta: 1").all())
        self.assertTrue(pooled.eligible_dataset_counts.eq("alpha: 2 · beta: 1").all())
        np.testing.assert_allclose(pooled.raw_change, [0, 4, 8, 12])
        self.assertNotEqual(pooled.loc[1, "raw_change"], (0 + 12) / 2)
        np.testing.assert_allclose(pooled.mean_absolute_change,
                                   np.array([0, 16 / 3, 32 / 3, 16]) / population.scales.iloc[0])
        np.testing.assert_allclose(pooled.increase_fraction, [0, 2 / 3, 2 / 3, 2 / 3])
        np.testing.assert_allclose(pooled.decrease_fraction, [0, 1 / 3, 1 / 3, 1 / 3])

    def test_dataset_scope_uses_applied_chains_and_keeps_absent_author_columns(self):
        self.add_alpha_original(source="OpenAI", change=4.)
        population = self.load()
        selected = ["extra-chain", "beta-chatgpt", "alpha-palm"]
        beta = self.compare(population, selected, dataset="beta")
        self.assertEqual(beta.selected_chain_count, 1)
        self.assertEqual(beta.datasets, ("beta",))
        self.assertEqual(beta.authors, ("Human", "OpenAI"))
        human = self.cells(beta)
        np.testing.assert_allclose(human.raw_change, [0, 12, 24, 36])
        self.assertTrue(human.dataset_counts.eq("beta: 1").all())
        absent = self.cells(beta, "OpenAI")
        self.assertTrue(absent.eligible_chains.eq(0).all())
        self.assertTrue(absent.chain_count.eq(0).all())
        self.assertTrue(absent.dataset_counts.eq("None").all())
        self.assertTrue(absent.baseline_mean.isna().all())
        self.assertTrue(absent.standardized_change.isna().all())
        alpha = self.compare(population, selected, dataset="alpha")
        # alpha-chatgpt exists in the catalog but was never selected.
        self.assertTrue(self.cells(alpha).chain_count.eq(0).all())
        self.assertTrue(self.cells(alpha, "OpenAI").chain_count.eq(1).all())
        self.assertTrue(self.cells(alpha, paraphraser="palm").chain_count.eq(1).all())

    def test_single_chain_is_supported_and_never_refits_reference_scale(self):
        population = self.load()
        one = self.compare(population, ["alpha-chatgpt", "alpha-chatgpt"])
        self.assertEqual(one.selected_chain_count, 1)
        self.assertEqual(one.authors, ("Human",))
        self.assertEqual(len(one.cells), 27 * 4)
        self.assertEqual(one.reference_text_count, 2)
        cells = self.cells(one)
        self.assertTrue(cells.reference_scale.eq(2).all())
        np.testing.assert_allclose(cells.standardized_change, [0, 1, 2, 3])
        self.assertEqual(cells.loc[0, "unchanged_fraction"], 1)
        zero_scale = self.cells(one, feature=1)
        self.assertTrue(zero_scale.standardized_change.isna().all())
        self.assertTrue(zero_scale.mean_absolute_change.isna().all())
        np.testing.assert_allclose(zero_scale.raw_change, [0, 2, 4, 6])

    def test_missing_feature_uses_same_eligible_chains_and_dataset_counts_at_all_stages(self):
        self.add_alpha_original(change=4.)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                frame = self.styles.copy()
                frame.loc[frame.text_id.eq("extra-2"), self.features[0]] = value
                self.write("style_features", frame)
                result = self.compare()
                human = self.cells(result)
                self.assertTrue(human.chain_count.eq(3).all())
                self.assertTrue(human.eligible_chains.eq(2).all())
                self.assertTrue(human.dataset_counts.eq("alpha: 2 · beta: 1").all())
                self.assertTrue(human.eligible_dataset_counts.eq("alpha: 1 · beta: 1").all())
                np.testing.assert_allclose(human.raw_change, [0, 7, 14, 21])
                self.assertTrue(self.cells(result, feature=2).eligible_chains.eq(3).all())
                self.assertTrue(self.cells(result, paraphraser="palm").eligible_chains.eq(1).all())

    def test_empty_invalid_scope_and_invalid_selection_fail_without_expanding_selection(self):
        population = self.load()
        empty = self.compare(population, [])
        self.assertEqual(empty.selected_chain_count, 0)
        self.assertEqual(empty.datasets, ())
        self.assertEqual(empty.authors, ())
        self.assertEqual(empty.paraphrasers, ())
        self.assertEqual(tuple(empty.cells.columns), style_cohorts.AUTHOR_COMPARISON_COLUMNS)
        for ids, dataset in (([], "alpha"), (["alpha-chatgpt"], "beta"), (None, "unknown")):
            with self.subTest(ids=ids, dataset=dataset):
                with self.assertRaisesRegex(DataReadError, "outside the applied"):
                    self.compare(population, ids, dataset=dataset)
        with self.assertRaisesRegex(DataReadError, "outside the accepted"):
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
