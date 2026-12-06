"""Prepared catalog validation and text identity regression checks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from final_update.dashboard import prepared
from final_update.dashboard.data import DataReadError


class PreparedReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.literal = "\n  café 漢字\r\n<script>literal</script>\n\tend  "

    def fixture(self, datasets=("alpha",), settings=("chatgpt", "palm")):
        chains, texts = [], []
        for dataset in datasets:
            original_id = f"{dataset}-original"
            texts.append(self.text_row(dataset, original_id, "original", 0, self.literal))
            for setting in settings:
                row = dict(dataset=dataset, key="0001", source="Human", condition=setting,
                           chain_id=f"{dataset}-{setting}", t0_id=original_id)
                for depth in (1, 2, 3):
                    text_id = f"{dataset}-{setting}-{depth}"
                    row[f"t{depth}_id"] = text_id
                    texts.append(self.text_row(dataset, text_id, setting, depth, "NA" if depth == 1 else f"text {depth}"))
                chains.append(row)
        return pd.DataFrame(chains), pd.DataFrame(texts)

    def text_row(self, dataset, text_id, condition, depth, text):
        return dict(dataset=dataset, key="0001", source="Human", condition=condition,
                    depth=depth, text_id=text_id, text=text,
                    version_name="original" if depth == 0 else "_".join([condition] * depth),
                    text_sha256=sha256(text.encode()).hexdigest())

    def write(self, chains, texts, datasets=("alpha",)):
        chains.to_parquet(self.directory / "chains.parquet", index=False)
        texts.to_parquet(self.directory / "texts.parquet", index=False)
        manifest = self.directory / "manifest"
        manifest.mkdir(exist_ok=True)
        (manifest / "preparation.json").write_text(json.dumps({"schema_version": 1, "datasets": list(datasets)}))

    def test_shared_t0_and_literal_text_preserved_without_inventing_branches(self):
        chains, texts = self.fixture(settings=("palm",))
        self.write(chains, texts)
        result = prepared.load_prepared_dataset(self.directory, "alpha")
        self.assertEqual(result.chains.paraphraser.tolist(), ["palm"])
        self.assertEqual(result.chains.chain_id.tolist(), ["alpha-palm"])
        self.assertEqual(result.texts.loc[result.texts.stage.eq("T0"), "text"].item(), self.literal)
        self.assertEqual(result.texts.loc[result.texts.stage.eq("T1"), "text"].item(), "NA")
        self.assertEqual(result.texts.record_id.tolist(), result.texts.text_id.tolist())
        self.assertEqual(result.texts.paraphraser.tolist(), ["Original", "palm", "palm", "palm"])

        chains, texts = self.fixture()
        self.write(chains, texts)
        result = prepared.load_prepared_dataset(self.directory, "alpha")
        self.assertEqual(len(result.chains), 2)
        self.assertEqual(len(result.texts), 7)
        self.assertEqual(result.chains.t0_id.nunique(), 1)

    def test_every_missing_or_blank_stage_rejects_the_entire_dataset(self):
        for depth in range(4):
            for invalid in ("missing", "empty", "whitespace", "null"):
                with self.subTest(depth=depth, invalid=invalid):
                    chains, texts = self.fixture(settings=("chatgpt",))
                    stage = texts.depth.eq(depth)
                    if invalid == "missing":
                        texts = texts.loc[~stage]
                    else:
                        texts.loc[stage, "text"] = {"empty": "", "whitespace": " \t\r\n ", "null": None}[invalid]
                    self.write(chains, texts)
                    with self.assertRaises(DataReadError):
                        prepared.load_prepared_dataset(self.directory, "alpha")

    def test_wrong_source_key_setting_or_depth_cannot_be_paired(self):
        for column, value in (("source", "OpenAI"), ("key", "other"),
                              ("condition", "palm"), ("depth", 3)):
            with self.subTest(column=column):
                chains, texts = self.fixture(settings=("chatgpt",))
                texts.loc[texts.depth.eq(2), column] = value
                self.write(chains, texts)
                with self.assertRaises(DataReadError):
                    prepared.load_prepared_dataset(self.directory, "alpha")

    def test_duplicate_catalog_or_text_identities_fail_instead_of_picking_one(self):
        for table in ("chain_id", "chain_identity", "text_id", "text_identity"):
            with self.subTest(table=table):
                chains, texts = self.fixture(settings=("chatgpt",))
                if table.startswith("chain"):
                    duplicate = chains.iloc[[0]].copy()
                    if table == "chain_identity":
                        duplicate["chain_id"] = "different-id"
                    chains = pd.concat([chains, duplicate], ignore_index=True)
                else:
                    duplicate = texts.iloc[[0]].copy()
                    if table == "text_identity":
                        duplicate["text_id"] = "different-id"
                    texts = pd.concat([texts, duplicate], ignore_index=True)
                self.write(chains, texts)
                with self.assertRaisesRegex(DataReadError, "duplicate"):
                    prepared.load_prepared_dataset(self.directory, "alpha")

    def test_parquet_reads_filter_to_one_dataset_and_empty_catalog_is_safe(self):
        chains, texts = self.fixture(datasets=("alpha", "beta"))
        self.write(chains, texts, datasets=("alpha", "beta", "empty"))
        with patch.object(prepared, "read_parquet", wraps=prepared.read_parquet) as reader:
            result = prepared.load_prepared_dataset(self.directory, "beta")
            self.assertEqual(set(result.chains.dataset), {"beta"})
            self.assertEqual(set(result.texts.dataset), {"beta"})
            for call in reader.call_args_list:
                self.assertEqual(call.kwargs["filters"], [("dataset", "=", "beta")])
        empty = prepared.load_prepared_dataset(self.directory, "empty")
        self.assertTrue(empty.chains.empty)
        self.assertTrue(empty.texts.empty)
        with self.assertRaisesRegex(DataReadError, "not in"):
            prepared.load_prepared_dataset(self.directory, "unknown")

    def test_invalid_manifest_or_missing_files_never_fall_back_to_raw_data(self):
        (self.directory / "alpha_paraphrased.csv").write_text("source,key,text,version_name\n")
        with self.assertRaisesRegex(DataReadError, "missing"):
            prepared.discover_prepared_datasets(self.directory)
        chains, texts = self.fixture()
        self.write(chains, texts)
        manifest = self.directory / "manifest/preparation.json"
        for content in ("{", "[]", '{"schema_version": 2, "datasets": ["alpha"]}',
                        '{"schema_version": 1, "datasets": ["alpha", "alpha"]}'):
            with self.subTest(content=content):
                manifest.write_text(content)
                with self.assertRaises(DataReadError):
                    prepared.discover_prepared_datasets(self.directory)

    def test_cache_signature_tracks_tables_and_manifest(self):
        chains, texts = self.fixture()
        self.write(chains, texts)
        before = prepared.prepared_signature(self.directory, "alpha")
        manifest = self.directory / "manifest/preparation.json"
        manifest.write_text(manifest.read_text() + "\n")
        self.assertNotEqual(prepared.prepared_signature(self.directory, "alpha"), before)
        before = prepared.prepared_signature(self.directory, "alpha")
        texts.loc[0, "text"] = "changed original"
        texts.to_parquet(self.directory / "texts.parquet", index=False)
        self.assertNotEqual(prepared.prepared_signature(self.directory, "alpha"), before)

    def test_split_text_table_preserves_full_passages_and_shared_original(self):
        chains, texts = self.fixture()
        self.write(chains, texts)
        expected = prepared.load_prepared_dataset(self.directory, "alpha")
        path = self.directory / "texts.parquet"
        path.unlink()
        path.mkdir()
        for index, frame in enumerate((texts.iloc[:3], texts.iloc[3:])):
            frame.to_parquet(path / f"part-{index:05}.parquet", index=False)
        actual = prepared.load_prepared_dataset(self.directory, "alpha")
        pd.testing.assert_frame_equal(actual.chains, expected.chains)
        pd.testing.assert_frame_equal(actual.texts, expected.texts)
        self.assertNotEqual(actual.signature, expected.signature)

    def test_app_data_directory_uses_environment_then_repo_config(self):
        with patch.object(prepared, "PROJECT_ROOT", self.directory):
            (self.directory / ".env").write_text('APP_DATA_DIR="configured"\n')
            with patch.dict(os.environ, {"APP_DATA_DIR": "override"}):
                self.assertEqual(prepared.resolve_app_data_dir(), self.directory / "override")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(prepared.resolve_app_data_dir(), self.directory / "configured")
                (self.directory / ".env").unlink()
                self.assertEqual(prepared.resolve_app_data_dir(), self.directory / "final_update/outputs/app_data/complete_chains_2026-11-07")

    def test_committed_bundle_is_the_default_and_explicit_location_wins(self):
        bundle = self.directory / "final_update/dashboard_data"
        (bundle / "manifest").mkdir(parents=True)
        (bundle / "manifest/preparation.json").write_text('{"schema_version": 1}')
        with patch.object(prepared, "PROJECT_ROOT", self.directory), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(prepared.resolve_app_data_dir(), bundle)
            with patch.dict(os.environ, {"APP_DATA_DIR": "another-export"}):
                self.assertEqual(prepared.resolve_app_data_dir(), self.directory / "another-export")


if __name__ == "__main__":
    unittest.main()
