"""Selection behavior that must survive Streamlit reruns and browse changes."""

import unittest

import pandas as pd

from final_update.dashboard.selection import (
    add_records,
    choose_records,
    filter_records,
    remove_records,
)


def example_records():
    return pd.DataFrame(
        [
            ("a", "cmv", "KEY-1", "Human", "original", "  [A].*\r\nΩ  ", "T0", "Original"),
            ("b", "cmv", "KEY-1", "Human", "chatgpt", "A plain rewrite", "T1", "chatgpt"),
            ("c", "cmv", "KEY-1", "ChatGPT", "original", "", "T0", "Original"),
            ("d", "xsum", "KEY-2", "Human", "dipper(low)_dipper(low)", "NA", "T2", "dipper(low)"),
            ("e", "xsum", "KEY-3", "PaLM2", "pegasus(slight)", "Contains key-1 in text", "T1", "pegasus(slight)"),
        ],
        columns=[
            "record_id", "dataset", "key", "source", "version_name", "text", "stage", "paraphraser"
        ],
    )


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.frame = example_records()
        self.original = self.frame.copy(deep=True)

    def tearDown(self):
        pd.testing.assert_frame_equal(self.frame, self.original)

    def test_search_is_literal_case_insensitive_and_field_specific(self):
        self.assertEqual(filter_records(self.frame, query="[a].*", search_in="Text")["record_id"].tolist(), ["a"])
        self.assertEqual(filter_records(self.frame, query="key-1", search_in="Key")["record_id"].tolist(), ["a", "b", "c"])
        self.assertEqual(filter_records(self.frame, query="key-1", search_in="Text")["record_id"].tolist(), ["e"])
        self.assertEqual(filter_records(self.frame, query="key-1")["record_id"].tolist(), ["a", "b", "c", "e"])
        self.assertEqual(filter_records(self.frame, query="  ")["record_id"].tolist(), ["a"])

    def test_metadata_filters_intersect_without_dropping_other_records(self):
        filtered = filter_records(
            self.frame, sources=["Human"], stages=["T0", "T2"],
            paraphrasers=["Original", "dipper(low)"],
        )
        self.assertEqual(filtered["record_id"].tolist(), ["a", "d"])
        self.assertEqual(len(filter_records(self.frame)), len(self.frame))
        for keyword in ("sources", "stages", "paraphrasers"):
            with self.subTest(keyword=keyword):
                self.assertTrue(filter_records(self.frame, **{keyword: []}).empty)

    def test_unknown_search_field_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Unknown search field"):
            filter_records(self.frame, search_in="Unrecognized")

    def test_first_n_respects_order_and_available_count(self):
        self.assertEqual(choose_records(self.frame, 2)["record_id"].tolist(), ["a", "b"])
        pd.testing.assert_frame_equal(choose_records(self.frame, 100), self.frame)
        self.assertTrue(choose_records(self.frame, 0).empty)
        self.assertTrue(choose_records(self.frame, -3).empty)

    def test_random_sampling_is_repeatable_without_replacement(self):
        first = choose_records(self.frame, 3, random_sample=True, seed=123)
        second = choose_records(self.frame, 3, random_sample=True, seed=123)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["record_id"].nunique(), 3)
        self.assertTrue(set(first["record_id"]).issubset(self.frame["record_id"]))
        self.assertEqual(len(choose_records(self.frame, 100, random_sample=True)), len(self.frame))
        self.assertTrue(choose_records(self.frame.iloc[:0], 10, random_sample=True).empty)

    def test_add_preserves_text_order_and_avoids_duplicate_selections(self):
        selection = {}
        self.assertEqual(add_records(selection, self.frame.iloc[:3]), 3)
        self.assertEqual(add_records(selection, self.frame.iloc[1:]), 2)
        self.assertEqual(list(selection), ["a", "b", "c", "d", "e"])
        self.assertEqual(selection["a"]["text"], "  [A].*\r\nΩ  ")
        self.assertEqual(selection["c"]["text"], "")
        self.assertEqual(selection["d"]["text"], "NA")
        self.assertEqual(add_records(selection, self.frame), 0)

    def test_selection_survives_dataset_and_filter_changes(self):
        selection = {}
        add_records(selection, filter_records(self.frame[self.frame["dataset"] == "cmv"], stages=["T0"]))
        add_records(selection, filter_records(self.frame[self.frame["dataset"] == "xsum"], sources=["Human"]))
        self.assertEqual(list(selection), ["a", "c", "d"])
        self.assertTrue(filter_records(self.frame, query="no matching record").empty)
        self.assertEqual(list(selection), ["a", "c", "d"])
        changed_view = self.frame.copy()
        changed_view.loc[0, "text"] = "Different display data"
        add_records(selection, changed_view.iloc[:1])
        self.assertEqual(selection["a"]["text"], self.frame.loc[0, "text"])

    def test_removing_records_is_explicit_and_idempotent(self):
        selection = {}
        add_records(selection, self.frame)
        self.assertEqual(remove_records(selection, ["a", "a", "missing", "d"]), 2)
        self.assertEqual(list(selection), ["b", "c", "e"])
        self.assertEqual(remove_records(selection, ["a"]), 0)
        selection.clear()
        self.assertEqual(selection, {})


if __name__ == "__main__":
    unittest.main()
