"""Copy the dashboard's saved inputs; split only files above Git's size limit.

Run from the repository root with the dashboard dependencies installed:
    python final_update/dashboard/package_data.py SOURCE_EXPORT OUTPUT_DIRECTORY
No text, features or model scores are recomputed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq


MAX_FILE_BYTES = 100_000_000
TABLES = (
    "chains.parquet", "texts.parquet", "pair_scores.parquet",
    "semantic_coverage.parquet", "style_features.parquet",
)
METADATA = (
    "manifest/preparation.json", "metrics_config.json", "metrics_summary.json",
    "style_feature_definitions.json", "style_summary.json",
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_batches(paths):
    for path in paths:
        with pq.ParquetFile(path) as source:
            yield from source.iter_batches(batch_size=8192, use_threads=False)


def content_hash(paths) -> str:
    """Hash the same logical Arrow rows regardless of file/batch boundaries."""
    digest = hashlib.sha256()
    pending = []
    count = 0
    for batch in ordered_batches(paths):
        offset = 0
        while offset < batch.num_rows:
            take = min(8192 - count, batch.num_rows - offset)
            pending.append(batch.slice(offset, take))
            count += take
            offset += take
            if count == 8192:
                canonical = pa.Table.from_batches(pending).combine_chunks()
                digest.update(canonical.to_batches()[0].serialize().to_pybytes())
                pending, count = [], 0
    if pending:
        canonical = pa.Table.from_batches(pending).combine_chunks()
        digest.update(canonical.to_batches()[0].serialize().to_pybytes())
    return digest.hexdigest()


def split_table(source: Path, target: Path, part_count: int) -> list[Path]:
    target.mkdir()
    with pq.ParquetFile(source) as original:
        rows_per_part = math.ceil(original.metadata.num_rows / part_count)
        writer = None
        rows_written = 0
        paths = []
        try:
            for batch in original.iter_batches(batch_size=32768, use_threads=False):
                offset = 0
                while offset < batch.num_rows:
                    if writer is None:
                        part = target / f"part-{len(paths):05d}.parquet"
                        paths.append(part)
                        writer = pq.ParquetWriter(part, original.schema_arrow, compression="zstd")
                        rows_written = 0
                    take = min(rows_per_part - rows_written, batch.num_rows - offset)
                    writer.write_batch(batch.slice(offset, take))
                    offset += take
                    rows_written += take
                    if rows_written == rows_per_part:
                        writer.close()
                        writer = None
        finally:
            if writer is not None:
                writer.close()
    return paths


def portable_metadata(value, export: Path):
    if isinstance(value, dict):
        return {key: portable_metadata(item, export) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_metadata(item, export) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        path = Path(value)
        try:
            return path.relative_to(export).as_posix()
        except ValueError:
            return path.name
    return value


def package(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    for name in (*TABLES, *METADATA):
        if not (source / name).is_file():
            raise ValueError(f"Missing source input: {name}")
    if destination.exists():
        raise ValueError("Choose a new output directory; existing data is never overwritten.")
    destination.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "max_file_bytes_exclusive": MAX_FILE_BYTES,
        "content_policy": "All saved rows, columns, text and scores preserved; no extraction or scoring rerun.",
        "metadata_policy": "Machine-specific absolute paths replaced with portable relative paths or source basenames.",
        "tables": {}, "files": [],
    }
    for name in TABLES:
        original, target = source / name, destination / name
        if original.stat().st_size < MAX_FILE_BYTES:
            shutil.copy2(original, target)
            parts = [target]
            assert file_hash(original) == file_hash(target)
        else:
            number = max(2, math.ceil(original.stat().st_size / 90_000_000))
            parts = split_table(original, target, number)
            while any(part.stat().st_size >= MAX_FILE_BYTES for part in parts):
                shutil.rmtree(target)
                number += 1
                parts = split_table(original, target, number)
        original_hash = content_hash([original])
        if original_hash != content_hash(parts):
            raise ValueError(f"Logical content changed while packaging {name}")
        row_count = pq.read_metadata(original).num_rows
        assert sum(pq.read_metadata(part).num_rows for part in parts) == row_count
        manifest["tables"][name] = {
            "rows": row_count, "parts": len(parts),
            "source_sha256": file_hash(original), "logical_content_sha256": original_hash,
        }
        print(f"{name}: {row_count:,} unchanged rows, {len(parts)} file(s)", flush=True)
    for name in METADATA:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = portable_metadata(json.loads((source / name).read_text()), source)
        if name == "manifest/preparation.json":
            data["paths"] = {name.removesuffix(".parquet"): name for name in TABLES}
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            if size >= MAX_FILE_BYTES:
                raise ValueError(f"Upload file exceeds limit: {path.name}")
            manifest["files"].append({
                "path": path.relative_to(destination).as_posix(),
                "size_bytes": size, "sha256": file_hash(path),
            })
    manifest["total_data_bytes"] = sum(item["size_bytes"] for item in manifest["files"])
    (destination / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = package(args.source, args.destination)
    print(json.dumps({
        "total_data_bytes": result["total_data_bytes"],
        "largest_file_bytes": max(item["size_bytes"] for item in result["files"]),
        "data_files": len(result["files"]),
    }, indent=2))
