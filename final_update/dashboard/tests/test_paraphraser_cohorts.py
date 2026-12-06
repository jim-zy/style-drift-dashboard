"""Matched-original comparisons retain direction within each paraphraser."""

import unittest

import numpy as np
import pandas as pd

from final_update.dashboard import cohorts, style_cohorts
from final_update.dashboard.data import DataReadError, PARAPHRASERS
from final_update.dashboard.tests import test_style_cohorts as style_fixture


class ParaphraserCohortTests(unittest.TestCase):
    # Reuse the small on-disk fixture, without inheriting its separate tests.
    setUp = style_fixture.StyleCohortTests.setUp
    json = style_fixture.StyleCohortTests.json
    write = style_fixture.StyleCohortTests.write
    load = style_fixture.StyleCohortTests.load

    def compare(self, population=None, ids=None, catalog=None):
        return style_cohorts.aggregate_style_comparison(
            population or self.load(), self.catalog if catalog is None else catalog,
            self.catalog.chain_id if ids is None else ids,
        )

    def cells(self, result, paraphraser="chatgpt", feature=0):
        return result.cells.loc[
            result.cells.paraphraser.eq(paraphraser) & result.cells.feature.eq(self.features[feature])
        ].set_index("depth")

    def add_beta_palm(self):
        """Add a second selected branch for beta, sharing exactly its own T0."""
        chains = pd.read_parquet(self.directory / "chains.parquet")
        texts = pd.read_parquet(self.directory / "texts.parquet")
        chain = chains.loc[chains.chain_id.eq("beta-chatgpt")].copy()
        chain["condition"] = "palm"
        chain["chain_id"] = "beta-palm"
        new_texts, new_styles = [], []
        for depth in range(1, 4):
            original_id, new_id = f"beta-chatgpt-{depth}", f"beta-palm-{depth}"
            chain[f"t{depth}_id"] = new_id
            for source, target in ((texts, new_texts), (self.styles, new_styles)):
                row = source.loc[source.text_id.eq(original_id)].copy()
                row["text_id"] = new_id
                row["condition"] = "palm"
                target.append(row)
        self.styles = pd.concat([self.styles, *new_styles], ignore_index=True)
        self.write("style_features", self.styles)
        self.write("chains", pd.concat([chains, chain], ignore_index=True))
        self.write("texts", pd.concat([texts, *new_texts], ignore_index=True))
        self.catalog = cohorts.load_chain_catalog(self.directory)

    def test_matches_selected_originals_and_never_adds_unselected_branches(self):
        population = self.load()
        result = self.compare(population)
        self.assertEqual(result.selected_chain_count, 4)
        self.assertEqual(result.matched_original_count, 1)
        self.assertEqual(result.excluded_chain_count, 1)
        self.assertEqual(result.paraphrasers, tuple(p for p in PARAPHRASERS if p in {"chatgpt", "palm", "dipper"}))
        self.assertEqual(len(result.cells), 3 * 108)
        self.assertTrue(result.cells.eligible_chains.eq(1).all())
        self.assertEqual(result.reference_text_count, 2)
        np.testing.assert_allclose(self.cells(result).standardized_change, [0, 1, 2, 3])
        np.testing.assert_allclose(self.cells(result, "palm").standardized_change, [0, -1, -2, -3])
        self.assertTrue(result.issues)

        # alpha-chatgpt exists in the catalog, but was not selected. Its presence
        # must not silently expand this disjoint selection into a comparison.
        unmatched = self.compare(population, ["alpha-palm", "beta-chatgpt"])
        self.assertEqual(unmatched.matched_original_count, 0)
        self.assertEqual(unmatched.excluded_chain_count, 2)
        self.assertEqual(len(unmatched.cells), 216)
        self.assertTrue(unmatched.cells.eligible_chains.eq(0).all())
        self.assertTrue(unmatched.cells.standardized_change.isna().all())

    def test_one_paraphraser_keeps_all_selected_originals_and_duplicate_requests_count_once(self):
        result = self.compare(ids=["alpha-chatgpt", "beta-chatgpt", "alpha-chatgpt"])
        self.assertEqual(result.selected_chain_count, 2)
        self.assertEqual(result.matched_original_count, 2)
        self.assertEqual(result.excluded_chain_count, 0)
        self.assertEqual(result.paraphrasers, ("chatgpt",))
        np.testing.assert_allclose(self.cells(result).standardized_change, [0, 3.5, 7, 10.5])

    def test_cancellation_within_one_paraphraser_is_preserved_but_exposed_in_hover_values(self):
        for depth in range(1, 4):
            self.styles.loc[self.styles.text_id.eq(f"beta-chatgpt-{depth}"), self.features[0]] = 6 - 2 * depth
        self.write("style_features", self.styles)
        result = self.compare(ids=["alpha-chatgpt", "beta-chatgpt"])
        cells = self.cells(result)
        np.testing.assert_allclose(cells.standardized_change, [0, 0, 0, 0])
        np.testing.assert_allclose(cells.mean_absolute_change, [0, 1, 2, 3])
        np.testing.assert_allclose(cells.increase_fraction, [0, .5, .5, .5])
        np.testing.assert_allclose(cells.decrease_fraction, [0, .5, .5, .5])
        np.testing.assert_allclose(cells.unchanged_fraction, [1, 0, 0, 0])
        np.testing.assert_allclose(cells.increase_fraction + cells.decrease_fraction + cells.unchanged_fraction, 1)

    def test_missing_values_remove_same_original_from_every_panel_and_stage_for_that_feature(self):
        self.add_beta_palm()
        self.styles.loc[self.styles.text_id.eq("alpha-palm-2"), self.features[0]] = np.nan
        self.write("style_features", self.styles)
        result = self.compare(ids=["alpha-chatgpt", "alpha-palm", "beta-chatgpt", "beta-palm"])
        self.assertEqual(result.matched_original_count, 2)
        self.assertEqual(result.excluded_chain_count, 0)
        for name in ("chatgpt", "palm"):
            missing = self.cells(result, name)
            self.assertEqual(missing.eligible_chains.tolist(), [1] * 4)
            np.testing.assert_allclose(missing.baseline_mean, [6] * 4)
            np.testing.assert_allclose(missing.standardized_change, [0, 6, 12, 18])
            self.assertEqual(self.cells(result, name, 2).eligible_chains.tolist(), [2] * 4)
        self.assertTrue(any("every compared paraphraser" in issue for issue in result.issues))

    def test_fixed_global_scale_and_zero_t0_are_preserved_across_panels_and_selections(self):
        population = self.load()
        for selected in (["alpha-chatgpt"], ["beta-chatgpt"], ["alpha-chatgpt", "alpha-palm"]):
            result = self.compare(population, selected)
            valid = result.cells.loc[result.cells.reference_scale.gt(0)]
            self.assertTrue(valid.reference_scale.eq(2).all())
            t0 = valid.loc[valid.depth.eq(0)]
            self.assertTrue(t0.standardized_change.eq(0).all())
            self.assertTrue(t0.mean_absolute_change.eq(0).all())
            self.assertTrue(t0.increase_fraction.eq(0).all())
            self.assertTrue(t0.decrease_fraction.eq(0).all())
            self.assertTrue(t0.unchanged_fraction.eq(1).all())

    def test_zero_scale_retains_raw_values_and_raw_direction_but_not_standardized_changes(self):
        result = self.compare(ids=["alpha-chatgpt", "alpha-palm"])
        cells = self.cells(result, feature=1)
        self.assertTrue(cells.reference_scale.eq(0).all())
        self.assertTrue(cells.standardized_change.isna().all())
        self.assertTrue(cells.mean_absolute_change.isna().all())
        np.testing.assert_allclose(cells.raw_change, [0, 2, 4, 6])
        np.testing.assert_allclose(cells.stage_mean, [9, 11, 13, 15])
        np.testing.assert_allclose(cells.increase_fraction, [0, 1, 1, 1])

    def test_conflicting_original_identity_and_duplicate_branch_fail_instead_of_mismatching(self):
        population = self.load()
        for field, value in (("t0_id", "beta-original-0"), ("t0_sha256", "wrong"),
                             ("source", "OpenAI"), ("dataset", "other"), ("key", "other")):
            with self.subTest(field=field):
                altered = self.catalog.copy()
                altered.loc[altered.chain_id.eq("alpha-palm"), field] = value
                with self.assertRaisesRegex(DataReadError, "conflicting identities"):
                    self.compare(population, catalog=altered)
        duplicate = self.catalog.loc[self.catalog.chain_id.eq("alpha-chatgpt")].copy()
        duplicate["chain_id"] = "duplicate-branch"
        altered = pd.concat([self.catalog, duplicate], ignore_index=True)
        altered.attrs = self.catalog.attrs.copy()
        with self.assertRaisesRegex(DataReadError, "duplicate paraphraser branches"):
            self.compare(population, list(altered.chain_id), catalog=altered)

    def test_empty_unknown_missing_lookup_and_stale_selections(self):
        population = self.load()
        empty = self.compare(population, [])
        self.assertEqual(empty.selected_chain_count, 0)
        self.assertEqual(empty.matched_original_count, 0)
        self.assertEqual(empty.excluded_chain_count, 0)
        self.assertEqual(empty.paraphrasers, ())
        self.assertTrue(empty.cells.empty)
        self.assertEqual(tuple(empty.cells.columns), style_cohorts.COMPARISON_COLUMNS)
        with self.assertRaisesRegex(DataReadError, "outside"):
            self.compare(population, ["unknown"])
        altered = self.catalog.copy()
        altered.loc[altered.chain_id.eq("alpha-chatgpt"), "t1_id"] = "missing-text"
        with self.assertRaisesRegex(DataReadError, "missing from the cached"):
            self.compare(population, ["alpha-chatgpt"], altered)
        summary = self.directory / "style_summary.json"
        summary.write_text(summary.read_text() + "\n")
        with self.assertRaisesRegex(DataReadError, "style data changed"):
            self.compare(population)
        altered = self.catalog.copy()
        altered.attrs["signature"] = ("changed",)
        with self.assertRaisesRegex(DataReadError, "catalog changed"):
            self.compare(population, catalog=altered)


if __name__ == "__main__":
    unittest.main()
