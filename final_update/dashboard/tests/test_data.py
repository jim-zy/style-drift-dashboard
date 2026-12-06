"""Regression checks for corpus fidelity and record identity."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from final_update.dashboard import data


class DatasetReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()

    def write_csv(self, name, rows, columns=data.REQUIRED_COLUMNS):
        path = self.directory / name
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(columns)
            writer.writerows(rows)
        return path

    def test_preserves_text_and_metadata_without_research_filters(self):
        original = "  café 漢字\r\n<em>literal</em>\n\n\tend  "
        path = self.write_csv("sample_paraphrased.csv", [
            [" Human ", "0001", original, " original "],
            ["ChatGPT", "NA", "NA", "pegasus(slight)"],
            ["PaLM2", "", "", "dipper(low)_dipper(low)"],
            ["Human", "3", "x", "unfamiliar_version"],
        ])
        frame = data.load_dataset(path, "sample")
        self.assertEqual(len(frame), 4)
        self.assertEqual(frame.text.tolist(), [original, "NA", "", "x"])
        self.assertEqual(frame.key.tolist(), ["0001", "NA", "", "3"])
        self.assertEqual(frame.source.iloc[0], " Human ")
        self.assertEqual(frame.version_name.iloc[0], " original ")
        self.assertEqual(frame.stage.tolist(), ["T0", "T1", "T2", "Unknown"])
        self.assertEqual(frame.paraphraser.tolist(), [
            "Original", "pegasus(slight)", "dipper(low)", "Unknown"
        ])

    def test_all_settings_and_stages_are_available(self):
        rows = [["Human", "k", "text", "original"]]
        for setting in data.PARAPHRASERS:
            rows.extend([["Human", "k", "text", "_".join([setting] * stage)]
                         for stage in (1, 2, 3)])
        frame = data.load_dataset(self.write_csv("all_paraphrased.csv", rows), "all")
        self.assertEqual(len(frame), 22)
        self.assertEqual(set(frame.paraphraser), {"Original", *data.PARAPHRASERS})
        self.assertEqual(set(frame.stage), {"T0", "T1", "T2", "T3"})

    def test_ids_keep_duplicates_sources_datasets_and_files_distinct(self):
        rows = [
            ["Human", "k", "first", "original"],
            ["Human", "k", "duplicate", "original"],
            ["ChatGPT", "k", "machine", "original"],
        ]
        path = self.write_csv("one_paraphrased.csv", rows)
        frame = data.load_dataset(path, "one")
        self.assertTrue(frame.record_id.is_unique)
        self.assertEqual(frame.record_id.tolist(), data.load_dataset(path, "one").record_id.tolist())
        self.assertTrue(set(frame.record_id).isdisjoint(data.load_dataset(path, "two").record_id))
        other = self.write_csv("copy_paraphrased.csv", rows)
        self.assertTrue(set(frame.record_id).isdisjoint(data.load_dataset(other, "one").record_id))

    def test_read_does_not_modify_the_file(self):
        path = self.write_csv("sample_paraphrased.csv", [["Human", "k", "text", "original"]])
        before = path.read_bytes()
        data.load_dataset(path, "sample")
        self.assertEqual(path.read_bytes(), before)

    def test_missing_columns_and_invalid_files_have_useful_errors(self):
        path = self.write_csv("bad_paraphrased.csv", [["k"]], columns=["key"])
        with self.assertRaisesRegex(data.DataReadError, "missing columns.*source.*text.*version_name"):
            data.load_dataset(path, "bad")
        with self.assertRaisesRegex(data.DataReadError, "Cannot read missing.csv"):
            data.load_dataset(self.directory / "missing.csv", "missing")
        empty = self.directory / "empty.csv"
        empty.write_text("")
        with self.assertRaises(data.DataReadError):
            data.load_dataset(empty, "empty")

    def test_header_only_file_and_discovery(self):
        path = self.write_csv("z_paraphrased.csv", [])
        self.write_csv("a_paraphrased.csv", [])
        self.write_csv("unrelated.csv", [])
        frame = data.load_dataset(path, "z")
        self.assertTrue(frame.empty)
        self.assertEqual(frame.columns.tolist(), list(data.RECORD_COLUMNS))
        self.assertEqual(list(data.discover_datasets(self.directory)), ["a", "z"])
        with self.assertRaisesRegex(data.DataReadError, "does not exist"):
            data.discover_datasets(self.directory / "missing")

    def test_data_directory_precedence_and_relative_paths(self):
        with patch.object(data, "PROJECT_ROOT", self.directory):
            (self.directory / ".env").write_text('SHIP_DATA_DIR="from-file"\n')
            with patch.dict(os.environ, {"SHIP_DATA_DIR": "from-env"}):
                self.assertEqual(data.resolve_data_dir(), self.directory / "from-env")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(data.resolve_data_dir(), self.directory / "from-file")
                (self.directory / ".env").unlink()
                self.assertEqual(data.resolve_data_dir(), self.directory / "data/raw/ship_of_theseus_corpus/paraphrased_datasets")


if __name__ == "__main__":
    unittest.main()
