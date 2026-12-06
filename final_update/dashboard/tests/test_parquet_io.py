"""Bounded parquet scanning keeps unwanted rows and payloads out of app memory."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from final_update.dashboard import parquet_io


class ParquetReadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "texts.parquet"
        self.literal = "\n  café 漢字\r\n<script>literal</script>\n\tend  "
        self.rows = pd.DataFrame({
            "dataset": ["alpha", "beta", "alpha", "beta", "alpha", "beta"],
            "depth": [0, 1, 2, 0, 1, 2],
            "text_id": [f"text-{index}" for index in range(6)],
            "text": ["T0", "beta T1", "alpha T2", "beta T0", self.literal, "beta T2"],
            "unused_payload": ["large column " * 1000] * 6,
        })
        self.rows.to_parquet(self.path, index=False)

    def test_small_batches_project_columns_and_apply_filters_before_retaining(self):
        original = pq.ParquetFile.iter_batches
        with patch.object(parquet_io, "READ_BATCH_SIZE", 2), patch.object(
            pq.ParquetFile, "iter_batches", autospec=True, side_effect=original
        ) as batches:
            result = parquet_io.read_parquet(
                self.path, columns=["text_id", "text"],
                filters=[("dataset", "=", "alpha"), ("depth", "=", 1)],
            )
        self.assertEqual(result.columns.tolist(), ["text_id", "text"])
        self.assertEqual(result.text_id.tolist(), ["text-4"])
        self.assertEqual(result.text.tolist(), [self.literal])
        self.assertEqual(batches.call_count, 1)
        request = batches.call_args.kwargs
        self.assertEqual(request["batch_size"], 2)
        self.assertFalse(request["use_threads"])
        self.assertEqual(set(request["columns"]), {"dataset", "depth", "text_id", "text"})
        self.assertNotIn("unused_payload", request["columns"])

    def test_no_matches_return_explicit_empty_result_with_requested_schema(self):
        result = parquet_io.read_parquet(
            self.path, columns=["text_id", "depth"],
            filters=[("dataset", "=", "missing")], arrow_backed=True,
        )
        self.assertTrue(result.empty)
        self.assertEqual(result.columns.tolist(), ["text_id", "depth"])
        self.assertTrue(all(isinstance(dtype, pd.ArrowDtype) for dtype in result.dtypes))

    def test_missing_selected_or_filter_column_fails_clearly(self):
        for columns, filters in ((["absent"], [("dataset", "=", "alpha")]),
                                 (["text"], [("absent", "=", "alpha")])):
            with self.subTest(columns=columns, filters=filters):
                with self.assertRaisesRegex(ValueError, "absent"):
                    parquet_io.read_parquet(self.path, columns=columns, filters=filters)

    def test_order_and_literal_text_match_for_both_pandas_backends(self):
        for arrow_backed in (False, True):
            with self.subTest(arrow_backed=arrow_backed), patch.object(parquet_io, "READ_BATCH_SIZE", 2):
                result = parquet_io.read_parquet(
                    self.path, columns=["text", "text_id"],
                    filters=[("dataset", "=", "alpha")], arrow_backed=arrow_backed,
                )
                self.assertEqual(result.columns.tolist(), ["text", "text_id"])
                self.assertEqual(result.text_id.tolist(), ["text-0", "text-2", "text-4"])
                self.assertEqual(result.text.tolist(), ["T0", "alpha T2", self.literal])

    def split(self):
        self.path.unlink()
        self.path.mkdir()
        # Write out of order to ensure reads follow names, not creation order.
        self.rows.iloc[3:].to_parquet(self.path / "part-00001.parquet", index=False)
        self.rows.iloc[:3].to_parquet(self.path / "part-00000.parquet", index=False)

    def test_split_table_matches_single_file_including_order_and_literal_text(self):
        expected = parquet_io.read_parquet(
            self.path, columns=["text_id", "text"], filters=[("dataset", "=", "alpha")],
            arrow_backed=True,
        )
        self.split()
        actual = parquet_io.read_parquet(
            self.path, columns=["text_id", "text"], filters=[("dataset", "=", "alpha")],
            arrow_backed=True,
        )
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(actual.text.iloc[-1], self.literal)

    def test_split_table_rejects_conflicting_schemas_and_empty_directories(self):
        self.split()
        self.rows.iloc[3:].assign(depth="wrong type").to_parquet(
            self.path / "part-00001.parquet", index=False,
        )
        with self.assertRaisesRegex(ValueError, "different schemas"):
            parquet_io.read_parquet(self.path, columns=["text"], filters=[])
        for part in self.path.iterdir():
            part.unlink()
        with self.assertRaisesRegex(ValueError, "No Parquet parts"):
            parquet_io.read_parquet(self.path, columns=["text"], filters=[])

    def test_split_signature_tracks_part_changes_additions_and_removals(self):
        self.split()
        before = parquet_io.file_signature(self.path)
        changed = self.rows.iloc[3:].copy()
        changed.loc[changed.index[0], "text"] = "updated passage"
        changed.to_parquet(self.path / "part-00001.parquet", index=False)
        after_change = parquet_io.file_signature(self.path)
        self.assertNotEqual(before, after_change)
        added = self.path / "part-00002.parquet"
        self.rows.iloc[:0].to_parquet(added, index=False)
        after_add = parquet_io.file_signature(self.path)
        self.assertNotEqual(after_change, after_add)
        added.unlink()
        self.assertEqual(parquet_io.file_signature(self.path), after_change)


if __name__ == "__main__":
    unittest.main()
