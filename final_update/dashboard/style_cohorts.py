"""Saved 27-feature populations and signed change from each chain's own T0.

Reference scales are fitted once per export to unique original text identities,
across every accepted dataset. Selection changes never refit those scales.
Only projected metadata and numeric features are read; no text or models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .cohorts import _file_versions, catalog_signature
    from .data import DataReadError, PARAPHRASERS
    from .measurements import _json, _numeric
    from .parquet_io import iter_parquet_batches
else:
    from cohorts import _file_versions, catalog_signature
    from data import DataReadError, PARAPHRASERS
    from measurements import _json, _numeric
    from parquet_io import iter_parquet_batches


STYLE_FILES = ("style_features.parquet", "style_feature_definitions.json", "style_summary.json")
TEXT_FIELDS = ("text_id", "dataset", "key", "source", "condition", "depth", "text_sha256")
CELL_COLUMNS = (
    "feature", "label", "family", "unit", "definition", "depth", "baseline_mean",
    "stage_mean", "raw_change", "standardized_change", "eligible_chains",
    "reference_scale", "reference_count",
)
COMPARISON_COLUMNS = (
    "paraphraser", *CELL_COLUMNS, "mean_absolute_change", "increase_fraction",
    "decrease_fraction", "unchanged_fraction",
)
DATASET_COMPARISON_COLUMNS = ("dataset", "chain_count", *COMPARISON_COLUMNS)
AUTHOR_COMPARISON_COLUMNS = (
    "source", "chain_count", "dataset_counts", "eligible_dataset_counts", *COMPARISON_COLUMNS,
)
ORIGINAL_FIELDS = ("dataset", "source", "key", "t0_id")


@dataclass(frozen=True)
class StylePopulation:
    signature: tuple
    definitions: tuple[dict, ...]
    values: pd.DataFrame
    scales: pd.Series
    reference_counts: pd.Series
    reference_text_count: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class StyleSelection:
    chain_count: int
    cells: pd.DataFrame
    reference_text_count: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class StyleComparison:
    selected_chain_count: int
    matched_original_count: int
    excluded_chain_count: int
    paraphrasers: tuple[str, ...]
    cells: pd.DataFrame
    reference_text_count: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class DatasetStyleComparison:
    selected_chain_count: int
    datasets: tuple[str, ...]
    paraphrasers: tuple[str, ...]
    cells: pd.DataFrame
    reference_text_count: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class AuthorStyleComparison:
    selected_chain_count: int
    datasets: tuple[str, ...]
    authors: tuple[str, ...]
    paraphrasers: tuple[str, ...]
    cells: pd.DataFrame
    reference_text_count: int
    issues: tuple[str, ...]


def style_signature(directory: Path) -> tuple:
    directory = Path(directory).expanduser().resolve()
    return ("style-population-v1", catalog_signature(directory),
            *_file_versions(directory, STYLE_FILES, optional=True))


def _definitions(directory: Path) -> tuple[dict, ...]:
    issues = []
    definitions = _json(directory, "style_feature_definitions.json", issues, kind=list)
    summary = _json(directory, "style_summary.json", issues)
    if definitions is None or summary is None:
        raise DataReadError("Saved style definitions or completion information are missing.")
    if (len(definitions) != 27 or any(
        not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("feature", "label", "family", "unit", "definition")
        ) for item in definitions
    ) or len({item["feature"] for item in definitions}) != 27):
        raise DataReadError("Saved style definitions must describe 27 unique features.")
    if summary.get("status") != "complete":
        raise DataReadError("Saved style extraction is not marked complete; the heatmap is unavailable.")
    config = summary.get("configuration")
    if not isinstance(config, dict) or config.get("feature_names") != [item["feature"] for item in definitions]:
        raise DataReadError("Saved style definitions disagree with the extraction configuration.")
    if config.get("full_passage") is not True:
        raise DataReadError("Saved style settings do not confirm full-passage feature extraction.")
    return tuple(definitions)


def _catalog_texts(catalog: pd.DataFrame) -> pd.DataFrame:
    """Build expected identities from accepted branches, counting shared T0 once."""
    required = ["chain_id", "dataset", "key", "source", "paraphraser",
                *[f"t{depth}_{part}" for depth in range(4) for part in ("id", "sha256")]]
    if not set(required).issubset(catalog.columns):
        raise DataReadError("The chain catalog is missing style lookup identities.")
    if catalog[required].isna().any().any() or catalog.chain_id.duplicated().any():
        raise DataReadError("The chain catalog has missing or duplicate identities.")
    pieces = []
    for depth in range(4):
        frame = catalog[["dataset", "key", "source", "paraphraser",
                         f"t{depth}_id", f"t{depth}_sha256"]].rename(columns={
            "paraphraser": "condition", f"t{depth}_id": "text_id",
            f"t{depth}_sha256": "text_sha256",
        }).copy()
        if depth == 0:
            frame["condition"] = "original"
        frame["depth"] = depth
        pieces.append(frame[list(TEXT_FIELDS)])
    texts = pd.concat(pieces, ignore_index=True).drop_duplicates()
    if texts.text_id.duplicated().any():
        raise DataReadError("The chain catalog assigns conflicting metadata to a text identity.")
    return texts.set_index("text_id")


def load_style_population(directory: Path, catalog: pd.DataFrame) -> StylePopulation:
    """Validate saved features and cache fixed scales for the full app catalog."""
    directory = Path(directory).expanduser().resolve()
    signature = style_signature(directory)
    if catalog.attrs.get("signature") != signature[1]:
        raise DataReadError("The chain catalog changed. Reload selection before loading style features.")
    definitions = _definitions(directory)
    names = [item["feature"] for item in definitions]
    expected = _catalog_texts(catalog)
    # One allocation for retained numeric values; Parquet is scanned in bounded
    # batches even if the export contains a single enormous row group.
    values = np.full((len(expected), len(names)), np.nan, dtype=np.float64)
    seen = np.zeros(len(expected), dtype=bool)
    columns = [*TEXT_FIELDS, "style_status", *names]
    path = directory / "style_features.parquet"
    try:
        for batch in iter_parquet_batches(path, columns=columns):
            frame = batch.to_pandas(types_mapper=pd.ArrowDtype)
            positions = expected.index.get_indexer(frame.text_id)
            if (positions < 0).any():
                raise DataReadError("Saved style features refer to a text outside the accepted catalog.")
            if len(np.unique(positions)) != len(positions) or seen[positions].any():
                raise DataReadError("Saved style features contain duplicate text identities.")
            seen[positions] = True
            metadata = expected.iloc[positions]
            for field in TEXT_FIELDS[1:]:
                if not frame[field].eq(metadata[field].to_numpy()).fillna(False).all():
                    raise DataReadError(f"Saved style features have a mismatched {field}.")
            if frame.style_status.isna().any() or not frame.style_status.astype(str).str.strip().ne("").all():
                raise DataReadError("Saved style features contain an invalid extraction status.")
            _numeric(frame, names, "style features")
            frame.loc[~frame.style_status.eq("ok").fillna(False), names] = np.nan
            values[positions] = frame[names].to_numpy(dtype=float)
    except (OSError, ValueError, TypeError, ImportError, NotImplementedError) as exc:
        raise DataReadError(f"Cannot read saved style features: {exc}") from exc

    indexed = pd.DataFrame(values, index=expected.index, columns=names)
    reference_ids = pd.Index(catalog.t0_id.drop_duplicates(), name="text_id")
    originals = indexed.reindex(reference_ids)
    counts = originals.notna().sum().astype(int)
    scales = originals.std(axis=0, ddof=0)
    # Keep a measured zero for raw hover details; division by zero remains
    # unavailable. With no finite originals, the reference scale is NaN.
    scales = scales.where(np.isfinite(scales))
    issues = []
    if not seen.all() or not np.isfinite(values).all():
        issues.append("Some saved style features are unavailable; each feature uses only chains with all four finite values.")
    if (scales.isna() | scales.le(0)).any():
        issues.append("Features without a positive T0 reference standard deviation have unavailable standardized changes.")
    if signature != style_signature(directory):
        raise DataReadError("Saved style data changed while loading. Please try again.")
    return StylePopulation(signature, definitions, indexed, scales, counts, len(reference_ids), tuple(issues))


def aggregate_style_selection(population: StylePopulation, catalog: pd.DataFrame, chain_ids) -> StyleSelection:
    """Mean signed per-chain changes, using the same cohort at all four stages."""
    if catalog.attrs.get("signature") != population.signature[1]:
        raise DataReadError("The chain catalog changed. Reload the saved style population.")
    if population.signature != style_signature(Path(population.signature[1][1])):
        raise DataReadError("Saved style data changed. Reload the saved style population.")
    requested = set(chain_ids)
    if not requested.issubset(set(catalog.chain_id)):
        raise DataReadError("The selection contains a chain outside the accepted catalog.")
    chosen = catalog.loc[catalog.chain_id.isin(requested)]
    if chosen.chain_id.duplicated().any():
        raise DataReadError("The chain selection contains duplicate catalog identities.")
    positions = np.column_stack([
        population.values.index.get_indexer(chosen[f"t{depth}_id"]) for depth in range(4)
    ])
    if (positions < 0).any():
        raise DataReadError("The selection refers to a text missing from the cached style population.")
    rows = []
    issues = list(population.issues)
    # Process a feature at a time rather than allocating chains × stages × 27.
    for item in population.definitions:
        feature = item["feature"]
        matrix = population.values[feature].to_numpy()[positions]
        eligible = np.isfinite(matrix).all(axis=1)
        count = int(eligible.sum())
        scale = float(population.scales[feature])
        reference_count = int(population.reference_counts[feature])
        means = np.full(4, np.nan)
        changes = np.full(4, np.nan)
        if count:
            complete = matrix[eligible]
            means = complete.mean(axis=0)
            changes = (complete - complete[:, [0]]).mean(axis=0)
        if count < len(chosen):
            issues.append(f"{feature}: {count:,} of {len(chosen):,} chains have all four saved values.")
        for depth in range(4):
            rows.append({
                **{field: item[field] for field in ("feature", "label", "family", "unit", "definition")},
                "depth": depth, "baseline_mean": means[0], "stage_mean": means[depth],
                "raw_change": changes[depth],
                "standardized_change": changes[depth] / scale if np.isfinite(scale) and scale > 0 else np.nan,
                "eligible_chains": count, "reference_scale": scale, "reference_count": reference_count,
            })
    return StyleSelection(len(chosen), pd.DataFrame(rows, columns=CELL_COLUMNS),
                          population.reference_text_count, tuple(issues))


def _comparison_selection(population: StylePopulation, catalog: pd.DataFrame,
                          chain_ids) -> pd.DataFrame:
    """Validate selected identities before a comparison groups them."""
    if catalog.attrs.get("signature") != population.signature[1]:
        raise DataReadError("The chain catalog changed. Reload the saved style population.")
    if population.signature != style_signature(Path(population.signature[1][1])):
        raise DataReadError("Saved style data changed. Reload the saved style population.")
    required = ["chain_id", *ORIGINAL_FIELDS, "t0_sha256", "paraphraser",
                "t1_id", "t2_id", "t3_id"]
    if not set(required).issubset(catalog.columns):
        raise DataReadError("The chain catalog is missing comparison identities.")
    requested = set(chain_ids)
    if not requested.issubset(set(catalog.chain_id)):
        raise DataReadError("The selection contains a chain outside the accepted catalog.")
    chosen = catalog.loc[catalog.chain_id.isin(requested)]
    if chosen[required].isna().any().any() or chosen.chain_id.duplicated().any():
        raise DataReadError("The chain selection contains missing or duplicate catalog identities.")
    # The logical original and the saved text identity must agree in both
    # directions. A disagreement must not merely look like an unmatched branch.
    identities = chosen[[*ORIGINAL_FIELDS, "t0_sha256"]].drop_duplicates()
    if (identities.duplicated(["dataset", "source", "key"]).any()
            or identities.duplicated("t0_id").any()):
        raise DataReadError("Selected branches assign conflicting identities to an original text.")
    if chosen.duplicated(["dataset", "source", "key", "paraphraser"]).any():
        raise DataReadError("The selection contains duplicate paraphraser branches for an original text.")
    return chosen


def aggregate_style_comparison(population: StylePopulation, catalog: pd.DataFrame,
                               chain_ids) -> StyleComparison:
    """Compare paraphrasers on exactly the same selected original texts.

    Matching is an intersection of selected branches, never an expansion of the
    selection. Each feature additionally requires finite values at every stage
    for every compared paraphraser, so differences between panels cannot arise
    from different originals being available. Reference scales remain global.
    """
    chosen = _comparison_selection(population, catalog, chain_ids)

    present = set(chosen.paraphraser)
    paraphrasers = tuple([name for name in PARAPHRASERS if name in present]
                         + sorted(present - set(PARAPHRASERS)))
    if not paraphrasers:
        return StyleComparison(0, 0, 0, (), pd.DataFrame(columns=COMPARISON_COLUMNS),
                               population.reference_text_count, population.issues)
    coverage = chosen.groupby(list(ORIGINAL_FIELDS), sort=True).paraphraser.nunique()
    common = coverage.index[coverage.eq(len(paraphrasers))]
    matched_count = len(common)
    excluded_count = len(chosen) - matched_count * len(paraphrasers)
    positions = []
    for paraphraser in paraphrasers:
        branches = chosen.loc[chosen.paraphraser.eq(paraphraser)].set_index(list(ORIGINAL_FIELDS))
        # Retain t0_id as a column after indexing so the same code aligns all
        # four stages. The common index already guarantees its identity.
        branches["t0_id"] = branches.index.get_level_values("t0_id")
        matched = branches.reindex(common)
        positions.append(np.column_stack([
            population.values.index.get_indexer(matched[f"t{depth}_id"])
            for depth in range(4)
        ]))
    positions = np.stack(positions)
    if (positions < 0).any():
        raise DataReadError("The selection refers to a text missing from the cached style population.")

    panels = {name: [] for name in paraphrasers}
    issues = list(population.issues)
    if excluded_count:
        issues.append(
            f"{excluded_count:,} selected chains are outside the shared-original comparison; "
            "each compared paraphraser must have a selected chain for the same original."
        )
    # Retain only paraphrasers × matched originals × four values for one
    # feature at a time, rather than a full copy of the 27-feature population.
    for item in population.definitions:
        feature = item["feature"]
        matrix = population.values[feature].to_numpy()[positions]
        eligible = np.isfinite(matrix).all(axis=(0, 2))
        count = int(eligible.sum())
        scale = float(population.scales[feature])
        reference_count = int(population.reference_counts[feature])
        shape = (len(paraphrasers), 4)
        means = np.full(shape, np.nan)
        changes = np.full(shape, np.nan)
        absolute = np.full(shape, np.nan)
        increases = np.full(shape, np.nan)
        decreases = np.full(shape, np.nan)
        unchanged = np.full(shape, np.nan)
        if count:
            complete = matrix[:, eligible, :]
            deltas = complete - complete[:, :, [0]]
            means = complete.mean(axis=1)
            changes = deltas.mean(axis=1)
            absolute = np.abs(deltas).mean(axis=1)
            increases = (deltas > 0).mean(axis=1)
            decreases = (deltas < 0).mean(axis=1)
            unchanged = (deltas == 0).mean(axis=1)
        valid_scale = np.isfinite(scale) and scale > 0
        if count < matched_count:
            issues.append(
                f"{feature}: {count:,} of {matched_count:,} shared originals have all four "
                "saved values for every compared paraphraser."
            )
        for panel, paraphraser in enumerate(paraphrasers):
            for depth in range(4):
                panels[paraphraser].append({
                    "paraphraser": paraphraser,
                    **{field: item[field] for field in ("feature", "label", "family", "unit", "definition")},
                    "depth": depth, "baseline_mean": means[panel, 0],
                    "stage_mean": means[panel, depth], "raw_change": changes[panel, depth],
                    "standardized_change": changes[panel, depth] / scale if valid_scale else np.nan,
                    "mean_absolute_change": absolute[panel, depth] / scale if valid_scale else np.nan,
                    "increase_fraction": increases[panel, depth],
                    "decrease_fraction": decreases[panel, depth],
                    "unchanged_fraction": unchanged[panel, depth],
                    "eligible_chains": count, "reference_scale": scale,
                    "reference_count": reference_count,
                })
    if population.signature != style_signature(Path(population.signature[1][1])):
        raise DataReadError("Saved style data changed while preparing the comparison. Please try again.")
    cells = pd.DataFrame([row for panel in panels.values() for row in panel], columns=COMPARISON_COLUMNS)
    return StyleComparison(len(chosen), matched_count, excluded_count, paraphrasers,
                           cells, population.reference_text_count, tuple(issues))


def aggregate_dataset_style_comparison(population: StylePopulation, catalog: pd.DataFrame,
                                       chain_ids) -> DatasetStyleComparison:
    """Summarize each dataset and paraphraser without matching unrelated texts.

    Every group uses its own selected originals. No original is removed because
    another dataset or paraphraser lacks it. Within a group and feature, the
    eligible chains remain fixed across T0–T3. All groups retain the same global
    reference scales, including groups with no selected chains.
    """
    chosen = _comparison_selection(population, catalog, chain_ids)
    datasets = tuple(sorted(chosen.dataset.unique()))
    present = set(chosen.paraphraser)
    paraphrasers = tuple([name for name in PARAPHRASERS if name in present]
                         + sorted(present - set(PARAPHRASERS)))
    if chosen.empty:
        return DatasetStyleComparison(0, (), (), pd.DataFrame(columns=DATASET_COMPARISON_COLUMNS),
                                      population.reference_text_count, population.issues)
    positions = np.column_stack([
        population.values.index.get_indexer(chosen[f"t{depth}_id"]) for depth in range(4)
    ])
    if (positions < 0).any():
        raise DataReadError("The selection refers to a text missing from the cached style population.")
    rows = []
    issues = list(population.issues)
    for dataset in datasets:
        for paraphraser in paraphrasers:
            group_positions = positions[(chosen.dataset.eq(dataset)
                                         & chosen.paraphraser.eq(paraphraser)).to_numpy()]
            chain_count = len(group_positions)
            for item in population.definitions:
                feature = item["feature"]
                matrix = population.values[feature].to_numpy()[group_positions]
                eligible = np.isfinite(matrix).all(axis=1)
                count = int(eligible.sum())
                scale = float(population.scales[feature])
                means = np.full(4, np.nan)
                changes = np.full(4, np.nan)
                absolute = np.full(4, np.nan)
                increases = np.full(4, np.nan)
                decreases = np.full(4, np.nan)
                unchanged = np.full(4, np.nan)
                if count:
                    complete = matrix[eligible]
                    deltas = complete - complete[:, [0]]
                    means = complete.mean(axis=0)
                    changes = deltas.mean(axis=0)
                    absolute = np.abs(deltas).mean(axis=0)
                    increases = (deltas > 0).mean(axis=0)
                    decreases = (deltas < 0).mean(axis=0)
                    unchanged = (deltas == 0).mean(axis=0)
                valid_scale = np.isfinite(scale) and scale > 0
                if count < chain_count:
                    issues.append(
                        f"{dataset} / {paraphraser} / {feature}: {count:,} of "
                        f"{chain_count:,} selected chains have all four saved values."
                    )
                for depth in range(4):
                    rows.append({
                        "dataset": dataset, "chain_count": chain_count, "paraphraser": paraphraser,
                        **{field: item[field] for field in ("feature", "label", "family", "unit", "definition")},
                        "depth": depth, "baseline_mean": means[0], "stage_mean": means[depth],
                        "raw_change": changes[depth],
                        "standardized_change": changes[depth] / scale if valid_scale else np.nan,
                        "mean_absolute_change": absolute[depth] / scale if valid_scale else np.nan,
                        "increase_fraction": increases[depth], "decrease_fraction": decreases[depth],
                        "unchanged_fraction": unchanged[depth], "eligible_chains": count,
                        "reference_scale": scale, "reference_count": int(population.reference_counts[feature]),
                    })
    if population.signature != style_signature(Path(population.signature[1][1])):
        raise DataReadError("Saved style data changed while preparing the comparison. Please try again.")
    return DatasetStyleComparison(len(chosen), datasets, paraphrasers,
                                  pd.DataFrame(rows, columns=DATASET_COMPARISON_COLUMNS),
                                  population.reference_text_count, tuple(issues))


def aggregate_author_style_comparison(population: StylePopulation, catalog: pd.DataFrame,
                                      chain_ids, dataset: str | None = None) -> AuthorStyleComparison:
    """Summarize selected chains by original author for one or all datasets.

    Authors retain their own selected originals; matching across author IDs or
    document keys would silently narrow arbitrary selections. Pooling gives each
    eligible chain equal weight, even when dataset sizes differ. Columns and
    paraphraser choices come from the full applied selection, so a group absent
    from the requested dataset scope remains explicitly unavailable.
    """
    chosen = _comparison_selection(population, catalog, chain_ids)
    datasets = tuple(sorted(chosen.dataset.unique()))
    authors = tuple(sorted(chosen.source.unique(), key=lambda value: (value != "Human", value)))
    present = set(chosen.paraphraser)
    paraphrasers = tuple([name for name in PARAPHRASERS if name in present]
                         + sorted(present - set(PARAPHRASERS)))
    if dataset is not None:
        if dataset not in datasets:
            raise DataReadError("The dataset scope is outside the applied chain selection.")
        chosen = chosen.loc[chosen.dataset.eq(dataset)]
        datasets = (dataset,)
    if chosen.empty:
        return AuthorStyleComparison(0, datasets, authors, paraphrasers,
                                     pd.DataFrame(columns=AUTHOR_COMPARISON_COLUMNS),
                                     population.reference_text_count, population.issues)
    positions = np.column_stack([
        population.values.index.get_indexer(chosen[f"t{depth}_id"]) for depth in range(4)
    ])
    if (positions < 0).any():
        raise DataReadError("The selection refers to a text missing from the cached style population.")

    def describe_counts(values) -> str:
        counts = pd.Series(values, dtype="object").value_counts().sort_index()
        return " · ".join(f"{name}: {count:,}" for name, count in counts.items()) or "None"

    rows = []
    issues = list(population.issues)
    for author in authors:
        for paraphraser in paraphrasers:
            mask = chosen.source.eq(author) & chosen.paraphraser.eq(paraphraser)
            group_positions = positions[mask.to_numpy()]
            group_datasets = chosen.loc[mask, "dataset"].to_numpy()
            chain_count = len(group_positions)
            dataset_counts = describe_counts(group_datasets)
            for item in population.definitions:
                feature = item["feature"]
                matrix = population.values[feature].to_numpy()[group_positions]
                eligible = np.isfinite(matrix).all(axis=1)
                count = int(eligible.sum())
                scale = float(population.scales[feature])
                means = np.full(4, np.nan)
                changes = np.full(4, np.nan)
                absolute = np.full(4, np.nan)
                increases = np.full(4, np.nan)
                decreases = np.full(4, np.nan)
                unchanged = np.full(4, np.nan)
                if count:
                    complete = matrix[eligible]
                    deltas = complete - complete[:, [0]]
                    means = complete.mean(axis=0)
                    changes = deltas.mean(axis=0)
                    absolute = np.abs(deltas).mean(axis=0)
                    increases = (deltas > 0).mean(axis=0)
                    decreases = (deltas < 0).mean(axis=0)
                    unchanged = (deltas == 0).mean(axis=0)
                valid_scale = np.isfinite(scale) and scale > 0
                eligible_counts = describe_counts(group_datasets[eligible])
                if count < chain_count:
                    issues.append(
                        f"{author} / {paraphraser} / {feature}: {count:,} of "
                        f"{chain_count:,} selected chains have all four saved values."
                    )
                for depth in range(4):
                    rows.append({
                        "source": author, "chain_count": chain_count,
                        "dataset_counts": dataset_counts, "eligible_dataset_counts": eligible_counts,
                        "paraphraser": paraphraser,
                        **{field: item[field] for field in ("feature", "label", "family", "unit", "definition")},
                        "depth": depth, "baseline_mean": means[0], "stage_mean": means[depth],
                        "raw_change": changes[depth],
                        "standardized_change": changes[depth] / scale if valid_scale else np.nan,
                        "mean_absolute_change": absolute[depth] / scale if valid_scale else np.nan,
                        "increase_fraction": increases[depth], "decrease_fraction": decreases[depth],
                        "unchanged_fraction": unchanged[depth], "eligible_chains": count,
                        "reference_scale": scale, "reference_count": int(population.reference_counts[feature]),
                    })
    if population.signature != style_signature(Path(population.signature[1][1])):
        raise DataReadError("Saved style data changed while preparing the comparison. Please try again.")
    return AuthorStyleComparison(len(chosen), datasets, authors, paraphrasers,
                                 pd.DataFrame(rows, columns=AUTHOR_COMPARISON_COLUMNS),
                                 population.reference_text_count, tuple(issues))
