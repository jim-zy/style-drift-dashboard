"""Read the prepared, complete-chain catalog without changing corpus files."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values

if __package__:
    from .data import DataReadError, PARAPHRASERS, PROJECT_ROOT, RECORD_COLUMNS
    from .parquet_io import file_signature, parquet_parts, read_parquet
else:
    from data import DataReadError, PARAPHRASERS, PROJECT_ROOT, RECORD_COLUMNS
    from parquet_io import file_signature, parquet_parts, read_parquet


PREPARED_FILES = ("manifest/preparation.json", "chains.parquet", "texts.parquet")
CHAIN_COLUMNS = (
    "dataset", "key", "source", "condition", "chain_id",
    "t0_id", "t1_id", "t2_id", "t3_id",
)
TEXT_COLUMNS = (
    "dataset", "key", "source", "condition", "depth", "text_id",
    "text", "version_name", "text_sha256",
)


@dataclass(frozen=True)
class PreparedDataset:
    """The accepted chain identities and the texts referenced by those chains."""

    chains: pd.DataFrame
    texts: pd.DataFrame
    signature: tuple | None = None


def resolve_app_data_dir() -> Path:
    """Use APP_DATA_DIR, the repo .env, the bundled data, then a local export."""
    location = os.environ.get("APP_DATA_DIR")
    if not location:
        location = dotenv_values(PROJECT_ROOT / ".env").get("APP_DATA_DIR")
    if not location:
        bundled = PROJECT_ROOT / "final_update/dashboard_data"
        if (bundled / "manifest/preparation.json").is_file():
            return bundled
        return PROJECT_ROOT / "final_update/outputs/app_data/complete_chains_2026-11-07"
    directory = Path(location).expanduser()
    return (directory if directory.is_absolute() else PROJECT_ROOT / directory).resolve()


def discover_prepared_datasets(directory: Path) -> dict[str, Path]:
    """Discover only explicitly prepared datasets; never fall back to raw CSVs."""
    directory = Path(directory).expanduser().resolve()
    try:
        for name in PREPARED_FILES:
            path = directory / name
            if not path.exists():
                raise DataReadError(
                    f"Prepared app data is missing {name} in {directory}. "
                    "Set APP_DATA_DIR to a complete prepared app-data folder."
                )
            if path.suffix == ".parquet":
                parquet_parts(path)
            elif not path.is_file():
                raise DataReadError(f"Prepared app data requires a file at {name}.")
        manifest = json.loads((directory / PREPARED_FILES[0]).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise DataReadError(f"Cannot read prepared app-data manifest: {exc}") from exc
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise DataReadError("Unsupported prepared app-data schema; expected schema_version 1.")
    datasets = manifest.get("datasets")
    if (
        not isinstance(datasets, list)
        or not all(isinstance(name, str) and name.strip() for name in datasets)
        or len(set(datasets)) != len(datasets)
    ):
        raise DataReadError("Prepared app-data manifest must list unique, nonblank dataset names.")
    return {name: directory for name in datasets}


def prepared_signature(directory: Path, dataset: str) -> tuple:
    """Invalidate the session cache when any input table or manifest changes."""
    directory = Path(directory).expanduser().resolve()
    try:
        versions = []
        for name in PREPARED_FILES:
            versions.append((name, file_signature(directory / name)))
    except (OSError, ValueError) as exc:
        raise DataReadError(f"Cannot access prepared app data: {exc}") from exc
    return ("prepared-v1", str(directory), dataset, *versions)


def _require_strings(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    for column in columns:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise DataReadError(f"Prepared {label} contains a blank or invalid {column}.")


def load_prepared_dataset(directory: Path, dataset: str) -> PreparedDataset:
    """Load and verify one dataset's accepted catalog and its complete passages.

    The catalog is authoritative: retained T0 texts do not create extra setting
    branches. A malformed export fails as a whole before any passage is shown.
    Raw text is validated using strip(), but is never stripped or rewritten.
    """
    directory = Path(directory).expanduser().resolve()
    if dataset not in discover_prepared_datasets(directory):
        raise DataReadError(f"Dataset {dataset!r} is not in the prepared app-data manifest.")
    signature = prepared_signature(directory, dataset)
    try:
        chains = read_parquet(
            directory / "chains.parquet",
            columns=list(CHAIN_COLUMNS), filters=[("dataset", "=", dataset)],
        )
        texts = read_parquet(
            directory / "texts.parquet",
            columns=list(TEXT_COLUMNS), filters=[("dataset", "=", dataset)],
        )
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise DataReadError(f"Cannot read prepared data for {dataset}: {exc}") from exc
    if signature != prepared_signature(directory, dataset):
        raise DataReadError("Prepared app data changed while loading. Please try again.")

    _require_strings(chains, CHAIN_COLUMNS, "chains")
    _require_strings(texts, tuple(column for column in TEXT_COLUMNS if column != "depth"), "texts")
    if chains.duplicated(["dataset", "key", "source", "condition"]).any() or chains["chain_id"].duplicated().any():
        raise DataReadError("Prepared data contains duplicate chain identities.")
    if texts["text_id"].duplicated().any() or texts.duplicated(["dataset", "key", "source", "condition", "depth"]).any():
        raise DataReadError("Prepared data contains duplicate text identities.")
    if not chains["condition"].isin(PARAPHRASERS).all():
        raise DataReadError("Prepared data contains an unsupported paraphraser setting.")
    if not texts["depth"].isin((0, 1, 2, 3)).all():
        raise DataReadError("Prepared data contains an invalid text stage.")

    lookup = texts.set_index("text_id")
    for depth in range(4):
        ids = chains[f"t{depth}_id"]
        if not ids.isin(lookup.index).all():
            raise DataReadError(f"Prepared chains contain a missing T{depth} text.")
        matched = lookup.reindex(ids).reset_index(drop=True)
        for column in ("dataset", "key", "source"):
            if not matched[column].eq(chains[column].reset_index(drop=True)).all():
                raise DataReadError(f"Prepared T{depth} text has the wrong {column} for its chain.")
        expected_condition = "original" if depth == 0 else chains["condition"].reset_index(drop=True)
        if not matched["depth"].eq(depth).all() or not matched["condition"].eq(expected_condition).all():
            raise DataReadError(f"Prepared T{depth} text has the wrong stage or paraphraser setting.")

    referenced_ids = set(chains[[f"t{depth}_id" for depth in range(4)]].to_numpy().ravel())
    texts = texts.loc[texts["text_id"].isin(referenced_ids)].copy()
    texts["record_id"] = texts["text_id"]
    texts["stage"] = texts["depth"].map(lambda depth: f"T{int(depth)}")
    texts["paraphraser"] = texts["condition"].where(texts["depth"].ne(0), "Original")
    chains = chains.rename(columns={"condition": "paraphraser"}).reset_index(drop=True)
    texts = texts.loc[:, [*RECORD_COLUMNS, "text_id", "text_sha256"]].reset_index(drop=True)
    return PreparedDataset(chains=chains, texts=texts, signature=signature)
