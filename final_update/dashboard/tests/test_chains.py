"""Validated catalog selection and defensive full-text lookup checks."""

import unittest

import pandas as pd

from final_update.dashboard.chains import (
    ChainIdentity,
    available_keys,
    available_paraphrasers,
    available_sources,
    read_chain,
)
from final_update.dashboard.data import PARAPHRASERS


def make_frame(rows):
    return pd.DataFrame(rows, columns=(
        "dataset", "key", "source", "stage", "paraphraser", "text",
    ))


class ChainReaderTests(unittest.TestCase):
    def test_identity_isolates_dataset_source_key_and_setting(self):
        frame = make_frame([
            ("cmv", "001", "Human", "T0", "Original", "human original"),
            ("cmv", "001", "Human", "T1", "chatgpt", "first"),
            ("cmv", "001", "Human", "T2", "chatgpt", "second"),
            ("cmv", "001", "Human", "T3", "chatgpt", "third"),
            ("cmv", "001", "Human", "T3", "palm", "other setting"),
            ("cmv", "001", "ChatGPT", "T0", "Original", "machine original"),
            ("cmv", "001", "ChatGPT", "T3", "chatgpt", "other source"),
            ("eli5", "001", "Human", "T3", "chatgpt", "other dataset"),
            ("cmv", "002", "Human", "T3", "chatgpt", "other key"),
        ])
        chain = read_chain(frame, ChainIdentity("cmv", "001", "Human", "chatgpt"))
        self.assertEqual(list(chain), ["T0", "T1", "T2", "T3"])
        self.assertEqual([stage.text for stage in chain.values()], [
            "human original", "first", "second", "third",
        ])
        palm = read_chain(frame, ChainIdentity("cmv", "001", "Human", "palm"))
        self.assertEqual(palm["T0"].text, "human original")
        self.assertEqual(palm["T3"].text, "other setting")
        self.assertIsNone(palm["T1"].text)

    def test_empty_text_is_distinct_from_missing_and_full_text_is_unchanged(self):
        passage = "\n  café 漢字\r\n<script>literal</script>\n\t" + "long text " * 10000 + "  "
        frame = make_frame([
            ("cmv", "001", "Human", "T0", "Original", passage),
            ("cmv", "001", "Human", "T1", "chatgpt", ""),
            ("cmv", "001", "Human", "T3", "chatgpt", "NA"),
        ])
        before = frame.copy(deep=True)
        chain = read_chain(frame, ChainIdentity("cmv", "001", "Human", "chatgpt"))
        self.assertEqual(chain["T0"].text, passage)
        self.assertEqual(chain["T1"].text, "")
        self.assertEqual(chain["T1"].record_count, 1)
        self.assertIsNone(chain["T2"].text)
        self.assertEqual(chain["T2"].record_count, 0)
        self.assertEqual(chain["T3"].text, "NA")
        pd.testing.assert_frame_equal(frame, before)

    def test_duplicate_stage_is_explicitly_ambiguous(self):
        frame = make_frame([
            ("cmv", "k", "Human", "T0", "Original", "first original"),
            ("cmv", "k", "Human", "T0", "Original", "second original"),
            ("cmv", "k", "Human", "T1", "chatgpt", "same"),
            ("cmv", "k", "Human", "T1", "chatgpt", "same"),
        ])
        chain = read_chain(frame, ChainIdentity("cmv", "k", "Human", "chatgpt"))
        for stage in ("T0", "T1"):
            self.assertEqual(chain[stage].record_count, 2)
            self.assertIsNone(chain[stage].text)

    def test_keys_are_scoped_to_accepted_source_and_setting_branches(self):
        catalog = pd.DataFrame([
            ("001", "Human", "chatgpt"),
            ("002", "Human", "palm"),
            ("003", "OpenAI", "chatgpt"),
        ], columns=["key", "source", "paraphraser"])
        self.assertEqual(available_keys(catalog, "Human", "chatgpt"), ["001"])
        self.assertEqual(available_keys(catalog, "Human", "palm"), ["002"])
        self.assertEqual(available_keys(catalog, "OpenAI", "chatgpt"), ["003"])
        self.assertEqual(available_keys(catalog, "OpenAI", "palm"), [])

    def test_sources_and_settings_keep_all_recognized_choices_in_order(self):
        catalog = pd.DataFrame([
            ("Human", setting)
            for setting in reversed(PARAPHRASERS)
        ] + [
            ("PaLM2", "palm"),
            ("ChatGPT", "chatgpt"),
        ], columns=["source", "paraphraser"])
        self.assertEqual(available_sources(catalog), ["Human", "ChatGPT", "PaLM2"])
        self.assertEqual(available_paraphrasers(catalog, "Human"), list(PARAPHRASERS))
        self.assertEqual(available_paraphrasers(catalog, "PaLM2"), ["palm"])
        self.assertEqual(available_paraphrasers(catalog, "missing"), [])

    def test_empty_frame_and_missing_identity_return_empty_results(self):
        frame = make_frame([])
        self.assertEqual(available_sources(frame), [])
        self.assertEqual(available_paraphrasers(frame, "Human"), [])
        self.assertEqual(available_keys(frame, "Human", "chatgpt"), [])
        chain = read_chain(frame, ChainIdentity("cmv", "k", "Human", "chatgpt"))
        self.assertTrue(all(stage.text is None and stage.record_count == 0
                            for stage in chain.values()))


if __name__ == "__main__":
    unittest.main()
