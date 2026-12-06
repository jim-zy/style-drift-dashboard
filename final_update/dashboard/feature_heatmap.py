"""Render saved feature changes with shared scales and explicit comparisons."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from feature_help import FEATURE_HELP


STAGES = ["T0", "T1", "T2", "T3"]
FAMILY_PREFIXES = {
    "POS frequencies": "POS",
    "Dependency structure": "Dependency",
    "Sentence length": "Sentence length",
    "Lexical style": "Lexical style",
}
COLOR_LIMIT = 3
COMPARISON_COLOR_LIMIT = 2
PARAPHRASER_LABELS = {
    "chatgpt": "ChatGPT", "palm": "PaLM", "dipper": "Dipper",
    "dipper(high)": "Dipper (high)", "dipper(low)": "Dipper (low)",
    "pegasus(full)": "Pegasus (full)", "pegasus(slight)": "Pegasus (slight)",
}
DATASET_LABELS = {
    "cmv": "CMV", "eli5": "ELI5", "sci_gen": "SciGen", "tldr": "TLDR",
    "wp": "WP", "xsum": "XSum", "yelp": "Yelp",
}


def _chart_data(cells: pd.DataFrame) -> pd.DataFrame:
    """Add presentation labels without replacing or clipping saved values."""
    frame = cells.copy()
    frame["Stage"] = frame.depth.map(dict(enumerate(STAGES)))
    if "dataset" in frame:
        frame["Dataset"] = frame.dataset.map(lambda value: DATASET_LABELS.get(value, value))
    frame["Feature"] = [
        f"{FAMILY_PREFIXES.get(family, family)} · {label}"
        for family, label in zip(frame.family, frame.label)
    ]
    frame["available"] = frame.standardized_change.map(
        lambda value: pd.notna(value) and math.isfinite(value)
    )
    frame["status"] = "Available"
    frame.loc[~frame.available, "status"] = "Unavailable"
    frame.loc[~frame.available & frame.reference_scale.eq(0), "status"] = (
        "Unavailable: no variation in the reference originals"
    )
    frame.loc[~frame.available & frame.eligible_chains.eq(0), "status"] = (
        "Unavailable: no chains with all four feature values"
    )
    if "chain_count" in frame:
        frame.loc[frame.chain_count.eq(0), "status"] = (
            "Unavailable: no selected chains for this paraphraser"
        )
    return frame


def _chart_spec(frame: pd.DataFrame, *, color_limit: float = COLOR_LIMIT,
                comparison: bool = False, compact: bool = False,
                dataset_order: list[str] | None = None,
                author_order: list[str] | None = None) -> dict:
    if dataset_order is not None and author_order is not None:
        raise ValueError("Choose either dataset or author columns, not both.")
    rows = frame.drop_duplicates("feature", keep="first")
    label_rows = [
        {
            "Feature": row.Feature,
            "label": row.label,
            **FEATURE_HELP.get(row.feature, {
                "meaning": "No description available.", "example": "",
            }),
        }
        for row in rows.itertuples()
    ]
    row_order = rows.Feature.tolist()
    separators = rows.loc[rows.family.ne(rows.family.shift())].iloc[1:]
    tooltip = [
        {"field": "label", "type": "nominal", "title": "Feature"},
        {"field": "status", "type": "nominal", "title": "Status"},
        {"field": "standardized_change", "type": "quantitative", "title": "Signed change (SD)", "format": ".4f"},
    ]
    if comparison:
        tooltip.extend([
            {"field": "increase_fraction", "type": "quantitative",
             "title": "Increasing", "format": ".1%"},
            {"field": "decrease_fraction", "type": "quantitative",
             "title": "Decreasing", "format": ".1%"},
            {"field": "unchanged_fraction", "type": "quantitative",
             "title": "Unchanged", "format": ".1%"},
        ])
    tooltip.append({"field": "eligible_chains", "type": "quantitative",
                    "title": "Chains measured", "format": ",d"})
    if dataset_order is not None:
        tooltip.insert(1, {"field": "Dataset", "type": "nominal", "title": "Dataset"})
    elif author_order is not None:
        tooltip.insert(1, {"field": "source", "type": "nominal", "title": "T0 author"})
    else:
        tooltip.insert(1, {"field": "Stage", "type": "ordinal", "title": "Stage"})
    column_field, column_order = "Stage", STAGES
    if dataset_order is not None:
        column_field, column_order = "Dataset", dataset_order
    elif author_order is not None:
        column_field, column_order = "source", author_order
    return {
        "encoding": {
            "x": {
                "field": column_field, "type": "ordinal", "sort": column_order,
                "scale": {"domain": column_order, "paddingInner": 0.02},
                "axis": {"title": None, "orient": "top", "labelAngle": 0,
                         "labelFontSize": 13, "labelPadding": 8, "ticks": False},
            },
            "y": {
                "field": "Feature", "type": "ordinal", "sort": row_order,
                "scale": {"domain": row_order, "paddingInner": 0.04},
                "axis": {"title": None, "labelLimit": 260 if compact else 420, "labelFontSize": 11,
                         "labelPadding": 8, "ticks": False, "labelOpacity": 0, "aria": False},
            },
            "tooltip": tooltip,
        },
        "layer": [
            {"mark": {"type": "rect", "color": "#e0e3e8"}},
            {
                "transform": [{"filter": {"field": "available", "equal": True}}],
                "mark": {"type": "rect"},
                "encoding": {
                    "color": {
                        "field": "standardized_change", "type": "quantitative",
                        "scale": {
                            "domain": [-color_limit, color_limit], "domainMid": 0,
                            "range": ["#2166ac", "#f7f7f5", "#b2182b"], "clamp": True,
                        },
                        "legend": {
                            "title": "Change (reference SD)",
                            "orient": "top", "direction": "horizontal",
                            "gradientLength": 180 if compact else 260,
                            "format": ".1f" if color_limit == 1 else ".0f",
                            "values": ([-1, -0.5, 0, 0.5, 1] if color_limit == 1
                                       else list(range(-int(color_limit), int(color_limit) + 1))),
                        },
                    },
                },
            },
            {
                "data": {"values": [{"Feature": value} for value in separators.Feature]},
                "mark": {"type": "rule", "color": "#8a9099", "strokeWidth": 1.5},
                "encoding": {
                    "x": {"value": 0}, "x2": {"value": "width"},
                    "y": {"field": "Feature", "type": "ordinal", "bandPosition": 0},
                    "tooltip": None,
                },
            },
            {
                # Invisible native labels preserve the axis's automatic spacing.
                # Text marks at those positions make the labels hoverable, even
                # when every measurement in a row is unavailable.
                "data": {"values": label_rows},
                "mark": {
                    "type": "text", "align": "right", "baseline": "middle", "fontSize": 11,
                    "limit": 260 if compact else 420, "clip": False, "cursor": "help",
                    "color": "#737680",
                },
                "encoding": {
                    "x": {"value": -8},
                    "text": {"field": "Feature", "type": "nominal"},
                    "tooltip": [
                        {"field": "label", "type": "nominal", "title": "Feature"},
                        {"field": "meaning", "type": "nominal", "title": "Meaning"},
                        {"field": "example", "type": "nominal", "title": "Example"},
                    ],
                },
            },
        ],
        "config": {"view": {"stroke": None}, "axis": {"grid": False, "domain": False}},
    }


def render_feature_heatmap(result) -> None:
    """Display all features together; the caller supplies cached measurements."""
    st.subheader("Average feature change from T0")
    if result is None or not result.chain_count or result.cells.empty:
        st.info("Select chains and choose Update plot to display their feature changes.")
        return
    st.caption(
        "Each feature uses a fixed scale from the unique T0 texts across all datasets. "
        "Blue means a decrease; red means an increase. Near zero can mean little change "
        "or increases and decreases that balance out. Hover a row label for its feature definition."
    )
    frame = _chart_data(result.cells)
    st.vega_lite_chart(
        frame, _chart_spec(frame), width="stretch", height=27 * 26,
        key="feature_change_heatmap",
        alt="Heatmap of signed standardized changes from each chain's T0 across all 27 features and stages T0, T1, T2 and T3.",
    )
    st.caption(
        f"Fixed reference: {result.reference_text_count:,} unique T0 texts. "
        "Colors saturate beyond ±3 reference standard deviations; hover for exact values. "
        "Gray means unavailable, including features with zero reference variation."
    )
    st.caption(
        "Rows: POS frequencies (17), dependency structure (4), sentence length (1), "
        "and lexical style (5). The complete profile includes vocabulary-related features, "
        "so it is not purely grammar. Each feature uses the same eligible chains at all four stages."
    )
    counts = frame.drop_duplicates("feature").eligible_chains
    if counts.lt(result.chain_count).any():
        st.info(
            "Some features have fewer eligible chains because a saved value is missing. "
            "Hover over a cell to see its count; missing values are never treated as zero."
        )


def render_feature_comparison(result) -> None:
    """Compare each paraphraser on the same originals, using signed changes."""
    st.subheader("Paraphraser feature patterns")
    if result is None or not result.selected_chain_count:
        st.info("Select chains and choose Update plot to compare paraphraser patterns.")
        return
    if not result.matched_original_count or result.cells.empty:
        st.info(
            "No shared originals in this selection. Select the same dataset, T0 author "
            "and document keys for every paraphraser you want to compare, then Update plot. "
            "You can also select just one paraphraser."
        )
        return

    conditions = result.paraphrasers
    st.caption(
        f"{result.matched_original_count:,} shared originals per paraphraser · "
        f"{len(conditions)} paraphraser settings. Every panel uses the same original texts."
    )
    if result.excluded_chain_count:
        st.caption(
            f"{result.excluded_chain_count:,} selected chains are omitted from this comparison "
            "because their original is not selected for every compared paraphraser. "
            "Your selection is unchanged."
        )
    st.caption(
        "Colors show the average signed change from each chain's T0. Blue means a decrease; "
        "red means an increase. Within one paraphraser, increases and decreases can balance out. "
        "Hover cells for changes and direction percentages; hover row labels for feature definitions."
    )

    compact = len(conditions) > 1
    panel_count = 2 if compact else 1
    for start in range(0, len(conditions), panel_count):
        columns = st.columns(panel_count, gap="large")
        for target, paraphraser in zip(columns, conditions[start:start + panel_count]):
            with target:
                st.markdown(f"#### {PARAPHRASER_LABELS.get(paraphraser, paraphraser)}")
                frame = _chart_data(result.cells.loc[result.cells.paraphraser.eq(paraphraser)])
                st.vega_lite_chart(
                    frame,
                    _chart_spec(frame, color_limit=COMPARISON_COLOR_LIMIT,
                                comparison=True, compact=compact),
                    width="stretch", height=27 * 26,
                    key=f"feature_change_heatmap_{paraphraser}",
                    alt=(f"{paraphraser}: signed changes from each original T0 across all 27 "
                         "features at T0, T1, T2 and T3, using the same originals and scale as the other panels."),
                )

    st.caption(
        f"Fixed reference: {result.reference_text_count:,} unique T0 texts across all datasets. "
        "Every panel uses the same −2 to +2 reference SD color range. Colors saturate beyond "
        "±2 SD; hover for exact values. Gray means unavailable, including zero reference variation."
    )
    st.caption(
        "Rows: POS frequencies (17), dependency structure (4), sentence length (1), "
        "and lexical style (5). For each feature, all panels and stages use the same eligible originals."
    )
    if result.cells.eligible_chains.lt(result.matched_original_count).any():
        st.info(
            "Some features use fewer shared originals because a saved value is missing. "
            "The same originals are excluded from every panel for that feature; hover to see the count."
        )


def render_dataset_feature_comparison(result, paraphraser: str, depth: int) -> None:
    """Show one paraphraser's feature changes across datasets at a chosen depth."""
    label = PARAPHRASER_LABELS.get(paraphraser, paraphraser)
    st.subheader(f"{label} across datasets")
    if result is None or not result.selected_chain_count or result.cells.empty:
        st.info("Select chains and choose Update plot to compare datasets.")
        return
    if paraphraser not in result.paraphrasers or depth not in (1, 2, 3):
        st.info("Choose an available paraphraser and stage T1, T2 or T3.")
        return
    selected = result.cells.loc[
        result.cells.paraphraser.eq(paraphraser) & result.cells.depth.eq(depth)
    ]
    if selected.empty:
        st.info("No saved feature changes are available for this paraphraser and stage.")
        return
    frame = _chart_data(selected)
    order = [DATASET_LABELS.get(dataset, dataset) for dataset in result.datasets]
    counts = (frame.drop_duplicates("dataset").set_index("dataset").chain_count
              .reindex(result.datasets).fillna(0).astype(int))
    st.caption(f"T{depth} compared with each chain’s own T0 · average signed change.")
    st.caption(
        "Selected chains: " + " · ".join(
            f"{DATASET_LABELS.get(dataset, dataset)} {count:,}" for dataset, count in counts.items()
        )
    )
    st.caption(
        "Each column uses this paraphraser’s selected chains in that dataset. "
        "Datasets contain different original texts. Blue means a decrease; red means an increase. "
        "Increases and decreases can balance out within a dataset. Hover cells for changes and "
        "direction percentages; hover row labels for feature definitions."
    )
    st.vega_lite_chart(
        frame,
        _chart_spec(frame, color_limit=COMPARISON_COLOR_LIMIT, comparison=True,
                    dataset_order=order),
        width="stretch", height=27 * 26,
        key="dataset_feature_change_heatmap",
        alt=(f"{label}: average signed changes from each original T0 at T{depth}, "
             "with 27 feature rows and one column per selected dataset."),
    )
    st.caption(
        f"Fixed reference: {result.reference_text_count:,} unique T0 texts across all datasets. "
        "All three comparison modes use the same −2 to +2 reference SD color range. "
        "Colors saturate beyond ±2 SD; hover for exact values. Gray means unavailable, "
        "including zero reference variation."
    )
    st.caption(
        "Rows: POS frequencies (17), dependency structure (4), sentence length (1), "
        "and lexical style (5). For each feature within a dataset, the same eligible chains contribute at T0–T3."
    )
    empty = [DATASET_LABELS.get(dataset, dataset) for dataset, count in counts.items() if not count]
    if empty:
        st.info(
            f"No selected {label} chains in {', '.join(empty)}. These columns are gray. "
            "Use Edit selection to add chains for those datasets."
        )
    if frame.loc[frame.chain_count.gt(0)].eligible_chains.lt(
        frame.loc[frame.chain_count.gt(0)].chain_count
    ).any():
        st.info(
            "Some features use fewer chains because a saved value is missing. "
            "Each feature keeps the same eligible chains at all four stages within its dataset; hover to see the count."
        )
    if len(result.datasets) == 1:
        st.info("One dataset is selected. Use Edit selection to add datasets for comparison.")


def render_author_feature_comparison(result, paraphraser: str, depth: int) -> None:
    """Show one paraphraser's own-T0 changes by author within a dataset scope."""
    label = PARAPHRASER_LABELS.get(paraphraser, paraphraser)
    st.subheader(f"{label} across T0 authors")
    if result is None or not result.selected_chain_count or result.cells.empty:
        st.info("Select chains and choose Update plot to compare T0 authors.")
        return
    if paraphraser not in result.paraphrasers or depth not in (1, 2, 3):
        st.info("Choose an available paraphraser and stage T1, T2 or T3.")
        return
    selected = result.cells.loc[
        result.cells.paraphraser.eq(paraphraser) & result.cells.depth.eq(depth)
    ]
    if selected.empty:
        st.info("No saved feature changes are available for this paraphraser and stage.")
        return
    frame = _chart_data(selected)
    counts = (frame.drop_duplicates("source").set_index("source").chain_count
              .reindex(result.authors).fillna(0).astype(int))
    datasets = ", ".join(DATASET_LABELS.get(dataset, dataset) for dataset in result.datasets)
    st.caption(f"T{depth} compared with each chain’s own T0 · average signed change.")
    st.caption(
        "Selected chains: " + " · ".join(f"{author} {count:,}" for author, count in counts.items())
    )
    if len(result.datasets) > 1:
        st.caption(
            f"Datasets pooled: {datasets}. Each eligible chain has equal weight. "
            "Authors can have different dataset proportions; choose one dataset above to inspect that domain."
        )
    else:
        st.caption(f"Dataset: {datasets}. Each eligible chain has equal weight.")
    st.caption(
        "Each column uses this paraphraser’s selected chains for that T0 author. "
        "Every rewrite is compared with its own original; document keys are not matched across authors. "
        "Blue means a decrease; red means an increase. Increases and decreases can balance out "
        "within an author. Hover cells for changes and direction percentages; "
        "hover row labels for feature definitions."
    )
    st.vega_lite_chart(
        frame,
        _chart_spec(frame, color_limit=COMPARISON_COLOR_LIMIT, comparison=True,
                    author_order=list(result.authors)),
        width="stretch", height=27 * 26,
        key="author_feature_change_heatmap",
        alt=(f"{label}: average signed changes from each author's own T0 at T{depth}, "
             f"with 27 feature rows and one column per selected T0 author. Dataset scope: {datasets}."),
    )
    st.caption(
        f"Fixed reference: {result.reference_text_count:,} unique T0 texts across all datasets. "
        "All three comparison modes use the same −2 to +2 reference SD color range. "
        "Colors saturate beyond ±2 SD; hover for exact values. Gray means unavailable, "
        "including zero reference variation."
    )
    st.caption(
        "Rows: POS frequencies (17), dependency structure (4), sentence length (1), "
        "and lexical style (5). For each feature within an author and dataset scope, "
        "the same eligible chains contribute at T0–T3."
    )
    empty = [author for author, count in counts.items() if not count]
    if empty:
        st.info(
            f"No selected {label} chains for {', '.join(empty)} in this dataset scope. "
            "These columns are gray. Change dataset scope or use Edit selection to add chains."
        )
    present = frame.loc[frame.chain_count.gt(0)]
    if present.eligible_chains.lt(present.chain_count).any():
        st.info(
            "Some features use fewer chains because a saved value is missing. "
            "Each feature keeps the same eligible chains at all four stages within its author and dataset scope; "
            "hover to see the counts."
        )
    if len(result.authors) == 1:
        st.info("One T0 author is selected. Use Edit selection to add authors for comparison.")
