"""Read the local corpus without applying research filters or changing text."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = ("source", "key", "text", "version_name")
RECORD_COLUMNS = (
    "record_id", "dataset", "key", "source", "version_name", "text", "stage", "paraphraser"
)
PARAPHRASERS = (
    "chatgpt", "palm", "pegasus(full)", "pegasus(slight)",
    "dipper", "dipper(low)", "dipper(high)",
)
VERSION_METADATA = {
    "_".join([setting] * stage): (f"T{stage}", setting)
    for setting in PARAPHRASERS
    for stage in (1, 2, 3)
}
VERSION_METADATA["original"] = ("T0", "Original")


class DataReadError(ValueError):
    """A corpus location or CSV cannot be read as dashboard records."""


def resolve_data_dir() -> Path:
    """Resolve SHIP_DATA_DIR from the environment, then the repo's .env file."""
    location = os.environ.get("SHIP_DATA_DIR")
    if not location:
        location = dotenv_values(PROJECT_ROOT / ".env").get("SHIP_DATA_DIR")
    if not location:
        return PROJECT_ROOT / "data/raw/ship_of_theseus_corpus/paraphrased_datasets"
    directory = Path(location).expanduser()
    return (directory if directory.is_absolute() else PROJECT_ROOT / directory).resolve()


def discover_datasets(directory: Path) -> dict[str, Path]:
    """Find available dataset CSVs in a single configured directory."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise DataReadError(
            f"Corpus directory does not exist: {directory}. Set SHIP_DATA_DIR to "
            "the local paraphrased_datasets directory."
        )
    try:
        return {
            path.name.removesuffix("_paraphrased.csv"): path
            for path in sorted(directory.glob("*_paraphrased.csv"))
            if path.is_file()
        }
    except OSError as exc:
        raise DataReadError(f"Cannot list corpus directory {directory}: {exc}") from exc


def load_dataset(path: Path, dataset: str) -> pd.DataFrame:
    """Return every CSV record, with derived metadata and stable record IDs.

    Only metadata used for browsing is derived. Source values and text retain
    their exact strings. Duplicate records receive occurrence numbers instead
    of being dropped, and unfamiliar versions remain visible as Unknown.
    """
    path = Path(path).expanduser().resolve()
    try:
        # newline="" preserves embedded CRLF; disabling NA inference preserves
        # empty strings, literal "NA" values, and numeric-looking document keys.
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            frame = pd.read_csv(
                source, dtype=str, keep_default_na=False, na_filter=False,
                skip_blank_lines=False, on_bad_lines="error",
            )
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataReadError(f"Cannot read {path.name}: {exc}") from exc

    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise DataReadError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")

    frame = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    metadata = [VERSION_METADATA.get(value.strip(), ("Unknown", "Unknown"))
                for value in frame["version_name"]]
    frame["dataset"] = dataset
    frame["stage"] = [stage for stage, _ in metadata]
    frame["paraphraser"] = [setting for _, setting in metadata]
    occurrences = frame.groupby(
        ["key", "source", "version_name"], sort=False, dropna=False
    ).cumcount()
    frame["record_id"] = [
        hashlib.sha256(json.dumps(
            [str(path), dataset, key, source, version, int(occurrence)],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        for key, source, version, occurrence in zip(
            frame["key"], frame["source"], frame["version_name"], occurrences
        )
    ]
    return frame.loc[:, list(RECORD_COLUMNS)]
