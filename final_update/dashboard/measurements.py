"""Read saved measurements for one dataset; never run models or modify exports.

Large tables are projected and filtered before conversion to pandas. A dataset
is loaded once by the session cache, then small chain views use indexed lookups.
Parquet filters reduce returned rows, not necessarily physical disk reads: an
export with one row group still needs to scan the requested columns.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .data import DataReadError
    from .parquet_io import file_signature, read_parquet
    from .prepared import PreparedDataset, prepared_signature
else:
    from data import DataReadError
    from parquet_io import file_signature, read_parquet
    from prepared import PreparedDataset, prepared_signature


METRICS = ("bleu", "rougeL_f1", "bertscore_f1", "sbert_cosine")
SEMANTIC_METRICS = ("bertscore", "sbert")
METADATA_FILES = (
    "metrics_config.json", "metrics_summary.json", "style_summary.json",
)
MEASUREMENT_FILES = (
    "pair_scores.parquet", "style_features.parquet", "semantic_coverage.parquet",
    "style_feature_definitions.json", "coverage.parquet", "rejected_chains.parquet",
    *METADATA_FILES,
)
SCORE_COLUMNS = (
    "dataset", "chain_id", "depth", "reference_mode", "reference_depth",
    "reference_id", "candidate_id", "reference_sha256", "candidate_sha256",
    "available", *METRICS,
)
SEMANTIC_COLUMNS = (
    "dataset", "text_id", "text_sha256", "metric", "blank", "truncated",
    "content_fraction_retained", "content_tokens", "input_limit",
    "retained_content_tokens", "token_count",
)
COVERAGE_COLUMNS = (
    "dataset", "source", "condition", "observed_chains", "retained_chains",
    "excluded_chains", "chains_with_empty_text", "chains_missing_stages",
)
REJECTION_COLUMNS = ("dataset", "source", "condition", "key", "chain_id", "exclusion_reason")


@dataclass(frozen=True)
class DatasetMeasurements:
    dataset: str
    signature: tuple
    scores: pd.DataFrame
    style: pd.DataFrame
    semantic_coverage: pd.DataFrame
    definitions: tuple[dict, ...]
    coverage: pd.DataFrame
    rejected_chains: pd.DataFrame
    metadata: dict
    issues: tuple[str, ...]


@dataclass(frozen=True)
class ChainMeasurements:
    dataset: str
    chain_id: str
    scores: pd.DataFrame
    style: pd.DataFrame
    semantic_coverage: pd.DataFrame
    issues: tuple[str, ...]


def measurement_signature(directory: Path, dataset: str) -> tuple:
    """Missing inputs are also versioned, so later additions invalidate caches."""
    directory = Path(directory).expanduser().resolve()
    versions = []
    try:
        for name in MEASUREMENT_FILES:
            path = directory / name
            if path.exists():
                versions.append((name, file_signature(path)))
            else:
                versions.append((name, None, None))
    except (OSError, ValueError) as exc:
        raise DataReadError(f"Cannot access saved measurements: {exc}") from exc
    return ("measurements-v1", prepared_signature(directory, dataset), *versions)


def _json(directory: Path, name: str, issues: list[str], *, kind=dict):
    path = directory / name
    if not path.exists():
        issues.append(f"Missing {name}.")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataReadError(f"Cannot read {name}: {exc}") from exc
    if not isinstance(value, kind):
        raise DataReadError(f"Invalid structure in {name}.")
    return value


def _read(directory: Path, name: str, dataset: str, columns, issues, extra_filters=()):
    if not (directory / name).exists():
        issues.append(f"Missing {name}.")
        return pd.DataFrame(columns=columns)
    try:
        # Arrow-backed strings avoid expanding every ID into a Python object.
        return read_parquet(
            directory / name, columns=list(columns),
            filters=[("dataset", "=", dataset), *extra_filters],
            arrow_backed=True,
        )
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise DataReadError(f"Cannot read {name} for {dataset}: {exc}") from exc


def _unique(frame, columns, label):
    if frame[list(columns)].isna().any().any() or frame.duplicated(list(columns)).any():
        raise DataReadError(f"Saved {label} contains missing or duplicate identities.")


def _numeric(frame, columns, label):
    """A missing/nonfinite value remains unavailable, never becomes zero."""
    for column in columns:
        try:
            values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        except (ValueError, TypeError) as exc:
            raise DataReadError(f"Saved {label} has a nonnumeric {column}.") from exc
        frame[column] = np.where(np.isfinite(values), values, np.nan)


def _text_matches(frame, lookup, label):
    _unique(frame, ("text_id",), label)
    if len(frame) and not frame.text_id.isin(lookup.index).all():
        raise DataReadError(f"Saved {label} refers to a text outside the accepted dataset.")
    expected = lookup.reindex(frame.text_id)["text_sha256"].reset_index(drop=True)
    if not frame.text_sha256.eq(expected).fillna(False).all():
        raise DataReadError(f"Saved {label} has a mismatched text hash.")


def _load_scores(directory, dataset, prepared, lookup, issues):
    frame = _read(directory, "pair_scores.parquet", dataset, SCORE_COLUMNS, issues,
                  extra_filters=(("reference_mode", "=", "baseline"),))
    _unique(frame, ("chain_id", "depth"), "scores")
    if len(frame) and (not frame.depth.isin(range(4)).all() or not frame.reference_depth.eq(0).all()):
        raise DataReadError("Saved baseline scores have an invalid stage or reference depth.")
    chains = prepared.chains.set_index("chain_id")
    if len(frame) and not frame.chain_id.isin(chains.index).all():
        raise DataReadError("Saved scores refer to a chain outside the accepted dataset.")
    expected = chains.reindex(frame.chain_id)
    if len(frame):
        candidate_ids = expected[[f"t{d}_id" for d in range(4)]].to_numpy()[
            np.arange(len(frame)), frame.depth.to_numpy(dtype=int)
        ]
        for column, ids in (("reference_id", expected.t0_id.to_numpy()),
                            ("candidate_id", candidate_ids)):
            if not frame[column].eq(ids).fillna(False).all():
                raise DataReadError(f"Saved scores have a mismatched {column}.")
            hashes = lookup.reindex(ids).text_sha256.to_numpy()
            hash_column = column.replace("_id", "_sha256")
            if not frame[hash_column].eq(hashes).fillna(False).all():
                raise DataReadError(f"Saved scores have a mismatched {hash_column}.")
    if not frame.available.dropna().isin([True, False]).all():
        raise DataReadError("Saved score availability must be boolean.")
    _numeric(frame, METRICS, "scores")
    frame.loc[~frame.available.fillna(False).astype(bool), list(METRICS)] = np.nan
    if len(frame) != 4 * len(chains) or frame[list(METRICS)].isna().any().any():
        issues.append("Some baseline scores are unavailable; missing values are not zero.")
    # Validation-only IDs/hashes are discarded; cache the small numeric view.
    return frame.set_index(["chain_id", "depth"])[list(METRICS)].sort_index()


def _load_style(directory, dataset, lookup, definitions, issues):
    features = [item["feature"] for item in definitions]
    columns = ["text_id", "text_sha256", "style_status", *features]
    if not features:
        return pd.DataFrame(columns=features, index=pd.Index([], name="text_id"))
    frame = _read(directory, "style_features.parquet", dataset, columns, issues)
    _text_matches(frame, lookup, "style features")
    _numeric(frame, features, "style features")
    frame.loc[~frame.style_status.eq("ok").fillna(False), features] = np.nan
    if len(frame) != len(lookup) or frame[features].isna().any().any():
        issues.append("Some style features are unavailable; missing values are not zero.")
    return frame.set_index("text_id")[features]


def _load_semantic(directory, dataset, lookup, config, issues):
    frame = _read(directory, "semantic_coverage.parquet", dataset, SEMANTIC_COLUMNS, issues)
    _unique(frame, ("text_id", "metric"), "semantic coverage")
    if len(frame) and not frame.metric.isin(SEMANTIC_METRICS).all():
        raise DataReadError("Saved semantic coverage has an unsupported metric.")
    for metric in SEMANTIC_METRICS:
        part = frame.loc[frame.metric.eq(metric)].reset_index(drop=True)
        _text_matches(part, lookup, "semantic coverage")
        limit = (config or {}).get("settings", {}).get(metric, {}).get("input_limit")
        if limit is not None and not part.input_limit.dropna().eq(limit).all():
            raise DataReadError(f"Saved {metric} coverage disagrees with the configured input limit.")
    numbers = ["content_fraction_retained", "content_tokens", "input_limit",
               "retained_content_tokens", "token_count"]
    _numeric(frame, numbers, "semantic coverage")
    if not frame.content_fraction_retained.dropna().between(0, 1).all():
        raise DataReadError("Saved semantic coverage has an invalid retained fraction.")
    for column in ("blank", "truncated"):
        if not frame[column].dropna().isin([True, False]).all():
            raise DataReadError(f"Saved semantic coverage has a nonboolean {column}.")
        frame[column] = frame[column].astype("boolean")
    if len(frame) != 2 * len(lookup) or frame.isna().any().any():
        issues.append("Some semantic coverage is unavailable; truncation status may be unknown.")
    return frame.set_index(["text_id", "metric"])[["blank", "truncated", *numbers]].sort_index()


def load_dataset_measurements(
    directory: Path, dataset: str, prepared: PreparedDataset,
) -> DatasetMeasurements:
    """Validate identities once before exposing any saved measurements.

    Missing files/rows produce unavailable values. Broken identities or schemas
    raise DataReadError, which the UI handles independently of the text reader.
    No saved score is clipped, normalized, rounded or replaced with a self-score.
    """
    directory = Path(directory).expanduser().resolve()
    signature = measurement_signature(directory, dataset)
    if prepared.signature is not None and prepared.signature != signature[1]:
        raise DataReadError("Prepared passages changed. Reload the dataset before its measurements.")
    if not prepared.chains.dataset.eq(dataset).all() or not prepared.texts.dataset.eq(dataset).all():
        raise DataReadError("Prepared passages belong to a different dataset.")
    issues = []
    metadata = {name: _json(directory, name, issues) for name in METADATA_FILES}
    metadata["manifest/preparation.json"] = _json(directory, "manifest/preparation.json", issues)
    for name, nested in (("metrics_config.json", "settings"), ("style_summary.json", "configuration")):
        obj = metadata[name] or {}
        if nested in obj and not isinstance(obj[nested], dict):
            raise DataReadError(f"Invalid {nested} in {name}.")
    settings = (metadata["metrics_config.json"] or {}).get("settings", {})
    for metric in SEMANTIC_METRICS:
        if metric in settings and not isinstance(settings[metric], dict):
            raise DataReadError(f"Invalid {metric} settings in metrics_config.json.")
    definitions = _json(directory, "style_feature_definitions.json", issues, kind=list)
    if definitions is not None and (
        len(definitions) != 27
        or any(not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("feature", "label", "family", "unit", "definition")
        ) for item in definitions)
        or len({item["feature"] for item in definitions}) != 27
    ):
        raise DataReadError("Saved style definitions must describe 27 unique features.")
    definitions = definitions or []
    style_summary = metadata["style_summary.json"] or {}
    declared = style_summary.get("configuration", {}).get("feature_names")
    if declared is not None and declared != [item["feature"] for item in definitions]:
        if definitions:
            raise DataReadError("Saved style definitions disagree with the extraction configuration.")
    lookup = prepared.texts[["text_id", "text_sha256"]].set_index("text_id")
    scores = _load_scores(directory, dataset, prepared, lookup, issues)
    style = _load_style(directory, dataset, lookup, definitions, issues)
    semantic = _load_semantic(directory, dataset, lookup, metadata["metrics_config.json"], issues)
    for name in ("metrics_summary.json", "style_summary.json"):
        if (metadata[name] or {}).get("status") != "complete":
            issues.append(f"{name} does not confirm completion; its measurements are unavailable.")
            if name == "metrics_summary.json":
                scores, semantic = scores.iloc[:0], semantic.iloc[:0]
            else:
                style = style.iloc[:0]
    if metadata["metrics_config.json"] is None:
        scores = scores.iloc[:0]
        semantic = semantic.iloc[:0]
        issues.append("Metric settings are unavailable; scores and semantic coverage are withheld.")
    coverage = _read(directory, "coverage.parquet", dataset, COVERAGE_COLUMNS, issues)
    rejected = _read(directory, "rejected_chains.parquet", dataset, REJECTION_COLUMNS, issues)
    _unique(coverage, ("dataset", "source", "condition"), "chain coverage")
    _unique(rejected, ("chain_id",), "rejected chains")
    _numeric(coverage, COVERAGE_COLUMNS[3:], "chain coverage")
    if len(rejected) and rejected.chain_id.isin(prepared.chains.chain_id).any():
        raise DataReadError("A chain is listed as both accepted and rejected.")
    if (directory / "coverage.parquet").exists():
        if coverage.retained_chains.sum() != len(prepared.chains):
            raise DataReadError("Saved coverage disagrees with the accepted chain count.")
        if (directory / "rejected_chains.parquet").exists() and coverage.excluded_chains.sum() != len(rejected):
            raise DataReadError("Saved coverage disagrees with the rejected chain count.")
    if signature != measurement_signature(directory, dataset):
        raise DataReadError("Saved measurements changed while loading. Please try again.")
    return DatasetMeasurements(dataset, signature, scores, style, semantic,
                               tuple(definitions), coverage, rejected, metadata, tuple(issues))


def select_chain_measurements(
    measurements: DatasetMeasurements, prepared: PreparedDataset, chain_id: str,
) -> ChainMeasurements:
    """Resolve four fixed stages from cached tables, with no file reads.

    Reindexing makes missing rows explicit. Shared originals retain their exact
    text_id and are not multiplied in the dataset-level style table.
    """
    if prepared.signature is not None and prepared.signature != measurements.signature[1]:
        raise DataReadError("Measurements and passages come from different export versions.")
    rows = prepared.chains.loc[prepared.chains.chain_id.eq(chain_id)]
    if len(rows) != 1 or rows.iloc[0].dataset != measurements.dataset:
        raise DataReadError("The selected chain is not in this measurement dataset.")
    row = rows.iloc[0]
    stages = pd.Index(range(4), name="depth")
    score_index = pd.MultiIndex.from_product([[chain_id], stages], names=["chain_id", "depth"])
    scores = measurements.scores.reindex(score_index).copy()
    scores.index = stages
    ids = [row[f"t{depth}_id"] for depth in stages]
    style = measurements.style.reindex(ids).copy()
    style.index = stages
    semantic = measurements.semantic_coverage.reindex(pd.MultiIndex.from_product(
        [ids, SEMANTIC_METRICS], names=["text_id", "metric"]
    )).copy()
    semantic.index = pd.MultiIndex.from_product([stages, SEMANTIC_METRICS], names=["depth", "metric"])
    issues = list(measurements.issues)
    if scores.isna().any().any():
        issues.append("This chain has unavailable similarity scores.")
    if style.shape[1] != 27 or style.isna().any().any():
        issues.append("This chain has unavailable style features.")
    if semantic.isna().any().any():
        issues.append("This chain has unavailable semantic coverage.")
    return ChainMeasurements(measurements.dataset, chain_id, scores, style, semantic, tuple(issues))
