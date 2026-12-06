"""Metadata selection and bounded aggregation of saved chain measurements.

Similarity aggregation never loads passages, style features or embedding arrays.
Each chosen chain has equal weight. A metric uses the same eligible chains at
all four stages; a missing value excludes that chain only from that metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

if __package__:
    from .data import DataReadError, PARAPHRASERS
    from .measurements import METRICS, SEMANTIC_METRICS, SCORE_COLUMNS, _json, _numeric
    from .parquet_io import file_signature, iter_parquet_batches, parquet_schema, read_parquet
    from .prepared import CHAIN_COLUMNS, PREPARED_FILES, _require_strings, discover_prepared_datasets
else:
    from data import DataReadError, PARAPHRASERS
    from measurements import METRICS, SEMANTIC_METRICS, SCORE_COLUMNS, _json, _numeric
    from parquet_io import file_signature, iter_parquet_batches, parquet_schema, read_parquet
    from prepared import CHAIN_COLUMNS, PREPARED_FILES, _require_strings, discover_prepared_datasets


AGGREGATE_FILES = (
    "pair_scores.parquet", "semantic_coverage.parquet", "metrics_config.json", "metrics_summary.json",
)
TEXT_METADATA = ("dataset", "key", "source", "condition", "depth", "text_id", "text_sha256")
COVERAGE_METADATA = ("text_id", "text_sha256", "metric", "truncated", "input_limit")


@dataclass(frozen=True)
class SelectionMeasurements:
    signature: tuple
    chain_count: int
    datasets: tuple[str, ...]
    sources: tuple[str, ...]
    conditions: tuple[str, ...]
    scores: pd.DataFrame
    metric_counts: dict[str, int]
    coverage: pd.DataFrame
    issues: tuple[str, ...]


def _file_versions(directory: Path, names, *, optional=False):
    versions = []
    try:
        for name in names:
            path = directory / name
            if optional and not path.exists():
                versions.append((name, None, None))
            else:
                versions.append((name, file_signature(path)))
    except (OSError, ValueError) as exc:
        raise DataReadError(f"Cannot access prepared measurements: {exc}") from exc
    return tuple(versions)


def catalog_signature(directory: Path) -> tuple:
    directory = Path(directory).expanduser().resolve()
    return ("chain-catalog-v1", str(directory), *_file_versions(directory, PREPARED_FILES))


def aggregate_signature(directory: Path) -> tuple:
    directory = Path(directory).expanduser().resolve()
    return ("chain-aggregate-v1", catalog_signature(directory),
            *_file_versions(directory, AGGREGATE_FILES, optional=True))


def load_chain_catalog(directory: Path) -> pd.DataFrame:
    """Validate the accepted catalog with text metadata, without reading text.

    Four stage hashes are retained alongside stage IDs for later score checks.
    Shared originals are not used to invent additional rewriting branches.
    """
    directory = Path(directory).expanduser().resolve()
    datasets = discover_prepared_datasets(directory)
    signature = catalog_signature(directory)
    try:
        chain_schema = parquet_schema(directory / "chains.parquet").names
        text_schema = parquet_schema(directory / "texts.parquet").names
        chain_columns = [*CHAIN_COLUMNS, *(name for name in ("complete_chain",) if name in chain_schema)]
        text_columns = [*TEXT_METADATA, *(name for name in ("blank", "character_count") if name in text_schema)]
        chains = read_parquet(directory / "chains.parquet", columns=chain_columns, filters=[], arrow_backed=True)
        texts = read_parquet(directory / "texts.parquet", columns=text_columns, filters=[], arrow_backed=True)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        raise DataReadError(f"Cannot read the prepared chain catalog: {exc}") from exc
    _require_strings(chains, CHAIN_COLUMNS, "chain catalog")
    _require_strings(texts, tuple(name for name in TEXT_METADATA if name != "depth"), "text metadata")
    if chains.chain_id.duplicated().any() or chains.duplicated(["dataset", "key", "source", "condition"]).any():
        raise DataReadError("The prepared catalog contains duplicate chain identities.")
    if texts.text_id.duplicated().any() or texts.duplicated(["dataset", "key", "source", "condition", "depth"]).any():
        raise DataReadError("Prepared metadata contains duplicate text identities.")
    if len(chains) and (not chains.dataset.isin(datasets).all() or not chains.condition.isin(PARAPHRASERS).all()):
        raise DataReadError("The prepared catalog has an unknown dataset or rewriting condition.")
    if "complete_chain" in chains and not chains.complete_chain.eq(True).fillna(False).all():
        raise DataReadError("The accepted catalog contains an incomplete chain.")
    if len(texts) and (not texts.dataset.isin(datasets).all() or not texts.depth.isin(range(4)).all()):
        raise DataReadError("Prepared text metadata has an unknown dataset or stage.")
    lookup = texts.set_index("text_id")
    for depth in range(4):
        ids = chains[f"t{depth}_id"]
        if len(ids) and not ids.isin(lookup.index).all():
            raise DataReadError(f"The prepared catalog references a missing T{depth} text.")
        matched = lookup.reindex(ids).reset_index(drop=True)
        for name in ("dataset", "key", "source"):
            if not matched[name].eq(chains[name]).fillna(False).all():
                raise DataReadError(f"Prepared T{depth} metadata has a mismatched {name}.")
        condition = "original" if depth == 0 else chains.condition
        if not matched.depth.eq(depth).fillna(False).all() or not matched.condition.eq(condition).fillna(False).all():
            raise DataReadError(f"Prepared T{depth} metadata has the wrong stage or rewriting condition.")
        if "blank" in matched and not matched.blank.eq(False).fillna(False).all():
            raise DataReadError(f"Prepared T{depth} metadata marks an accepted text as blank.")
        if "character_count" in matched and not matched.character_count.gt(0).fillna(False).all():
            raise DataReadError(f"Prepared T{depth} metadata marks an accepted text as empty.")
        chains[f"t{depth}_sha256"] = matched.text_sha256.array
    chains = chains.drop(columns=["complete_chain"], errors="ignore").rename(columns={"condition": "paraphraser"})
    chains = chains.sort_values(["dataset", "source", "paraphraser", "key"], kind="stable").reset_index(drop=True)
    if signature != catalog_signature(directory):
        raise DataReadError("The prepared catalog changed while loading. Please try again.")
    chains.attrs["signature"] = signature
    return chains


def _selected_batches(path: Path, columns, id_column, selected_ids, *, baseline=False):
    """Scan projected columns once, retaining only a bounded selected batch."""
    # Reuse one lookup index. Arrow is_in rebuilds its value-set hash table on
    # every batch, which becomes expensive when selecting the entire corpus.
    id_index = pd.Index(np.asarray(selected_ids, dtype=object), dtype=object)
    try:
        for batch in iter_parquet_batches(path, columns=columns):
            positions = id_index.get_indexer(batch.column(id_column).to_numpy(zero_copy_only=False))
            mask = pa.array(positions >= 0)
            if baseline:
                mask = pc.and_kleene(mask, pc.equal(batch.column("reference_mode"), "baseline"))
            matched = batch.filter(mask)
            if matched.num_rows:
                yield matched.to_pandas(types_mapper=pd.ArrowDtype)
    except (OSError, ValueError, TypeError, ImportError, NotImplementedError) as exc:
        raise DataReadError(f"Cannot read {path.name}: {exc}") from exc


def _score_values(directory, chosen, issues):
    values = np.full((len(chosen), 4, len(METRICS)), np.nan)
    path = directory / "pair_scores.parquet"
    if not path.exists():
        issues.append("Saved similarity scores are missing.")
        return values
    seen = np.zeros(len(chosen) * 4, dtype=bool)
    for frame in _selected_batches(path, SCORE_COLUMNS, "chain_id", chosen.index, baseline=True):
        if not frame.depth.isin(range(4)).all() or not frame.reference_depth.eq(0).fillna(False).all():
            raise DataReadError("Saved baseline scores have an invalid stage or reference.")
        positions = chosen.index.get_indexer(frame.chain_id)
        depths = frame.depth.to_numpy(dtype=int)
        flat = positions * 4 + depths
        if len(np.unique(flat)) != len(flat) or seen[flat].any():
            raise DataReadError("Saved baseline scores contain duplicate chain/stage identities.")
        seen[flat] = True
        expected = chosen.iloc[positions]
        if not frame.dataset.eq(expected.dataset.to_numpy()).fillna(False).all():
            raise DataReadError("Saved scores have a mismatched dataset.")
        for name, suffix in (("id", "id"), ("sha256", "sha256")):
            reference = expected[f"t0_{suffix}"].to_numpy()
            candidates = expected[[f"t{depth}_{suffix}" for depth in range(4)]].to_numpy()[np.arange(len(frame)), depths]
            for field, target in ((f"reference_{name}", reference), (f"candidate_{name}", candidates)):
                if not frame[field].eq(target).fillna(False).all():
                    raise DataReadError(f"Saved scores have a mismatched {field}.")
        if not frame.available.dropna().isin([True, False]).all():
            raise DataReadError("Saved score availability must be boolean.")
        _numeric(frame, METRICS, "scores")
        frame.loc[~frame.available.fillna(False).astype(bool), list(METRICS)] = np.nan
        values[positions, depths, :] = frame[list(METRICS)].to_numpy(dtype=float)
    return values


def _semantic_arrays(directory, chosen, config, issues):
    # One text identity may be shared by several accepted chains at T0.
    texts = pd.concat([
        chosen[[f"t{depth}_id", f"t{depth}_sha256"]].rename(
            columns={f"t{depth}_id": "text_id", f"t{depth}_sha256": "text_sha256"}
        ) for depth in range(4)
    ], ignore_index=True).drop_duplicates("text_id").set_index("text_id")
    stage_positions = np.column_stack([texts.index.get_indexer(chosen[f"t{d}_id"]) for d in range(4)])
    truncated = np.full((len(texts), 2), -1, dtype=np.int8)
    limits = np.full((len(texts), 2), np.nan)
    seen = np.zeros((len(texts), 2), dtype=bool)
    path = directory / "semantic_coverage.parquet"
    if not path.exists():
        issues.append("Saved semantic token coverage is missing.")
        return stage_positions, truncated, limits
    for frame in _selected_batches(path, COVERAGE_METADATA, "text_id", texts.index):
        if not frame.metric.isin(SEMANTIC_METRICS).all():
            raise DataReadError("Saved semantic coverage has an unknown metric.")
        positions = texts.index.get_indexer(frame.text_id)
        metric_positions = frame.metric.map({name: i for i, name in enumerate(SEMANTIC_METRICS)}).to_numpy(dtype=int)
        flat = positions * 2 + metric_positions
        if len(np.unique(flat)) != len(flat) or seen[positions, metric_positions].any():
            raise DataReadError("Saved semantic coverage contains duplicate text/metric identities.")
        seen[positions, metric_positions] = True
        if not frame.text_sha256.eq(texts.iloc[positions].text_sha256.to_numpy()).fillna(False).all():
            raise DataReadError("Saved semantic coverage has a mismatched text hash.")
        if not frame.truncated.dropna().isin([True, False]).all():
            raise DataReadError("Saved semantic truncation flags must be boolean.")
        _numeric(frame, ("input_limit",), "semantic coverage")
        finite_limits = frame.input_limit.dropna()
        if (finite_limits.le(0) | finite_limits.mod(1).ne(0)).any():
            raise DataReadError("Saved semantic coverage has an invalid token limit.")
        for metric in SEMANTIC_METRICS:
            configured = config.get("settings", {}).get(metric, {}).get("input_limit")
            if configured is not None and not frame.loc[frame.metric.eq(metric), "input_limit"].dropna().eq(configured).all():
                raise DataReadError(f"Saved {metric} coverage disagrees with its configured input limit.")
        truncated[positions, metric_positions] = frame.truncated.map({True: 1, False: 0}).fillna(-1).to_numpy(dtype=np.int8)
        limits[positions, metric_positions] = frame.input_limit.to_numpy(dtype=float)
    return stage_positions, truncated, limits


def aggregate_selection(directory: Path, catalog: pd.DataFrame, chain_ids) -> SelectionMeasurements:
    """Pool chosen chains, never dataset means, with a fixed cohort per metric.

    coverage.truncated_chains counts eligible comparisons where T0 OR Tt was
    truncated. unknown_chains counts remaining comparisons lacking coverage.
    A known truncation takes precedence over an unknown partner's coverage.
    """
    directory = Path(directory).expanduser().resolve()
    signature = aggregate_signature(directory)
    if catalog.attrs.get("signature") != signature[1]:
        raise DataReadError("The chain catalog changed. Reload the selection before updating its plot.")
    requested = set(chain_ids)
    if not requested.issubset(set(catalog.chain_id)):
        raise DataReadError("The selection contains a chain outside the accepted catalog.")
    chosen = catalog.loc[catalog.chain_id.isin(requested)].set_index("chain_id")
    issues = []
    scores = pd.DataFrame(np.nan, index=pd.Index(range(4), name="depth"), columns=METRICS)
    counts = {metric: 0 for metric in METRICS}
    coverage_rows = []
    if len(chosen):
        config = _json(directory, "metrics_config.json", issues)
        summary = _json(directory, "metrics_summary.json", issues)
        if config is not None and not isinstance(config.get("settings", {}), dict):
            raise DataReadError("Invalid settings in metrics_config.json.")
        for name in SEMANTIC_METRICS:
            settings = (config or {}).get("settings", {})
            if name in settings and not isinstance(settings[name], dict):
                raise DataReadError(f"Invalid {name} settings in metrics_config.json.")
            limit = settings.get(name, {}).get("input_limit")
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise DataReadError(f"Invalid {name} input limit in metrics_config.json.")
        if config is None or (summary or {}).get("status") != "complete":
            issues.append("Saved metric settings or completion confirmation are unavailable.")
            values = np.full((len(chosen), 4, len(METRICS)), np.nan)
        else:
            values = _score_values(directory, chosen, issues)
        eligible = np.isfinite(values).all(axis=1)
        for i, metric in enumerate(METRICS):
            counts[metric] = int(eligible[:, i].sum())
            if counts[metric]:
                scores[metric] = values[eligible[:, i], :, i].mean(axis=0)
            if counts[metric] != len(chosen):
                issues.append(f"{metric}: {counts[metric]:,} of {len(chosen):,} chains have all four saved scores.")
        if eligible[:, 2:].any():
            positions, truncated, limits = _semantic_arrays(directory, chosen, config or {}, issues)
            for m, metric in enumerate(SEMANTIC_METRICS):
                use = eligible[:, METRICS.index(metric + ("_f1" if metric == "bertscore" else "_cosine"))]
                flags, bounds = truncated[positions[use], m], limits[positions[use], m]
                for depth in range(4):
                    affected = (flags[:, 0] == 1) | (flags[:, depth] == 1)
                    known = (flags[:, 0] >= 0) & (flags[:, depth] >= 0) & np.isfinite(bounds[:, 0]) & np.isfinite(bounds[:, depth])
                    valid_bounds = np.concatenate([bounds[:, 0], bounds[:, depth]])
                    unique_bounds = np.unique(valid_bounds[np.isfinite(valid_bounds)])
                    limit = float(unique_bounds[0]) if len(unique_bounds) == 1 else np.nan
                    coverage_rows.append(dict(depth=depth, metric=metric, truncated_chains=int(affected.sum()),
                        unknown_chains=int((~known & ~affected).sum()), eligible_chains=int(use.sum()), input_limit=limit))
    if not coverage_rows:
        coverage_rows = [dict(depth=depth, metric=metric, truncated_chains=0, unknown_chains=0,
                             eligible_chains=0, input_limit=np.nan)
                         for depth in range(4) for metric in SEMANTIC_METRICS]
    coverage = pd.DataFrame(coverage_rows).set_index(["depth", "metric"]).sort_index()
    if signature != aggregate_signature(directory):
        raise DataReadError("Saved measurements changed while updating the plot. Please try again.")
    return SelectionMeasurements(
        signature, len(chosen), tuple(sorted(chosen.dataset.unique())), tuple(sorted(chosen.source.unique())),
        tuple(sorted(chosen.paraphraser.unique())), scores, counts, coverage, tuple(issues),
    )
