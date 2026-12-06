"""Bounded reads even when a prepared Parquet file has one large row group."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


READ_BATCH_SIZE = 4096


def parquet_parts(path: Path) -> tuple[Path, ...]:
    """A logical table is one file or a directory of ordered Parquet parts."""
    path = Path(path)
    if path.is_file():
        return (path,)
    if path.is_dir():
        parts = tuple(sorted(part for part in path.glob("*.parquet") if part.is_file()))
        if not parts:
            raise ValueError(f"No Parquet parts found in {path.name}.")
        return parts
    raise FileNotFoundError(f"Parquet table does not exist: {path}")


def file_signature(path: Path) -> tuple:
    """Split tables include every part's name, modification time and size."""
    path = Path(path)
    parts = parquet_parts(path) if path.suffix == ".parquet" else (path,)
    versions = []
    for part in parts:
        info = part.stat()
        versions.append((part.name, info.st_mtime_ns, info.st_size))
    return tuple(versions)


def parquet_schema(path: Path) -> pa.Schema:
    """Require consistent fields and types across every part of a table."""
    schema = None
    for part in parquet_parts(path):
        current = pq.read_schema(part)
        if schema is None:
            schema = current
        elif not schema.equals(current, check_metadata=False):
            raise ValueError(f"Parquet parts have different schemas: {part.name}.")
    return schema


def iter_parquet_batches(path: Path, *, columns, batch_size=None):
    """Scan all parts in filename order without loading the whole table."""
    schema = parquet_schema(path)
    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError(f"Missing Parquet columns: {', '.join(sorted(missing))}")
    for part in parquet_parts(path):
        with pq.ParquetFile(part) as source:
            yield from source.iter_batches(
                batch_size=READ_BATCH_SIZE if batch_size is None else batch_size,
                columns=list(columns), use_threads=False,
            )


def read_parquet(
    path: Path, *, columns, filters, arrow_backed: bool = False,
) -> pd.DataFrame:
    """Project columns, filter batches, and retain only matching rows.

    Dashboard queries use conjunctions of equality filters. Unlike an eager
    table read, iter_batches does not expand a whole row group into a table.
    The Parquet decoder still has working buffers, so batch_size is not a hard
    process-memory cap. Nothing is written or repartitioned here.
    """
    if any(operator != "=" for _, operator, _ in filters):
        raise ValueError("Dashboard Parquet reads support equality filters only.")
    read_columns = list(dict.fromkeys([*columns, *(name for name, _, _ in filters)]))
    batches = []
    schema = parquet_schema(path)
    missing = set(read_columns) - set(schema.names)
    if missing:
        raise ValueError(f"Missing Parquet columns: {', '.join(sorted(missing))}")
    projected_schema = pa.schema([schema.field(name) for name in columns])
    for batch in iter_parquet_batches(path, columns=read_columns):
        mask = None
        for name, _, value in filters:
            # A null-typed empty export can still have its expected schema.
            matched = pc.equal(batch.column(name), value)
            mask = matched if mask is None else pc.and_kleene(mask, matched)
        retained = batch.filter(mask) if mask is not None else batch
        if retained.num_rows:
            batches.append(retained.select(columns))
    table = pa.Table.from_batches(batches, schema=projected_schema)
    return table.to_pandas(types_mapper=pd.ArrowDtype if arrow_backed else None)
