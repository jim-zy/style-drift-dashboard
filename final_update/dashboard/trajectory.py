"""Selectable T0–T3 metric panels for an applied selection."""

import math

import pandas as pd
import streamlit as st


METRIC_OPTIONS = {
    "BLEU": ("bleu", "BLEU (0–100)", "Word-sequence overlap with T0."),
    "ROUGE-L": ("rougeL_f1", "ROUGE-L F1", "Shared word order with T0, measured with ROUGE-L F1."),
    "BERTScore": ("bertscore_f1", "BERTScore F1", "Contextual token similarity to T0. Rescaled scores can be negative."),
    "SBERT": ("sbert_cosine", "SBERT cosine similarity", "Similarity between the text embedding and T0's embedding."),
}
STAGES = ["T0", "T1", "T2", "T3"]


def _draw_line(values, label, axis_title):
    frame = pd.DataFrame({"Stage": STAGES, "Score": values.to_numpy()})
    # Include every saved value without clipping or changing the self-score.
    lower = min(0.0, float(values.min()))
    upper = max(100.0 if label == "BLEU" else 1.0, float(values.max()))
    spec = {
        "mark": {"type": "line", "point": {"filled": True, "size": 75}},
        "encoding": {
            "x": {"field": "Stage", "type": "ordinal", "sort": STAGES,
                  "axis": {"title": "Stage", "labelAngle": 0}},
            "y": {"field": "Score", "type": "quantitative", "title": axis_title,
                  "scale": {"domain": [lower, upper]}},
            "tooltip": [
                {"field": "Stage", "type": "ordinal"},
                {"field": "Score", "type": "quantitative", "title": axis_title, "format": ".4f"},
            ],
        },
    }
    st.vega_lite_chart(frame, spec, width="stretch", height=300,
                      key=f"similarity_{METRIC_OPTIONS[label][0]}",
                      alt=f"{label} for the applied selection, comparing each chain's T0 with T0, T1, T2 and T3.")


def selection_coverage_note(result, label):
    """Coverage counts refer to the same eligible chains at every depth."""
    metric = {"BERTScore": "bertscore", "SBERT": "sbert"}.get(label)
    if metric is None:
        return None
    try:
        coverage = result.coverage.xs(metric, level="metric").reindex(range(4))
    except KeyError:
        return "Token coverage is unavailable for this metric. Full-text coverage cannot be confirmed."
    limits = coverage.input_limit.dropna().unique()
    notes = []
    if len(limits) == 1:
        notes.append(f"Saved {label} scores use a {int(limits[0])}-token input limit.")
    truncated = coverage.truncated_chains.fillna(0)
    unknown = coverage.unknown_chains
    if truncated.gt(0).any():
        counts = ", ".join(f"T0→{stage}: {int(truncated.loc[depth]):,}"
                           for depth, stage in enumerate(STAGES))
        notes.append(f"Comparisons involving truncated text — {counts}. Either text in a pair may be truncated.")
    if unknown.isna().any() or unknown.gt(0).any():
        notes.append("Some token coverage is unavailable; full-text coverage cannot be confirmed.")
    elif not truncated.gt(0).any():
        notes.append("All compared texts fit within the saved input limit.")
    return " ".join(notes)


def _render_metric_panel(result, label: str) -> None:
    with st.container(border=True):
        st.subheader(label)
        column, axis_title, explanation = METRIC_OPTIONS[label]
        count = result.metric_counts[column]
        if count == 0:
            st.info(f"No selected chains have all four saved {label} scores.")
            return
        values = result.scores[column].reindex(range(4))
        if values.isna().any() or not values.map(math.isfinite).all():
            st.info(f"The saved {label} trajectory is unavailable.")
            return
        _draw_line(values, label, axis_title)
        st.caption(explanation)
        if count < result.chain_count:
            st.caption(f"Using {count:,} of {result.chain_count:,} selected chains. Chains with a missing {label} score are excluded at all four stages.")
        if count == 1:
            st.caption("One chain. Each point compares its own T0 with the text at that stage.")
        else:
            st.caption(f"Mean across {count:,} chains, with equal weight per chain. The same chains contribute at T0–T3.")
        note = selection_coverage_note(result, label)
        if note:
            st.caption(note)


def render_selection_similarity(result) -> None:
    """Show any combination of saved metrics without rereading or aggregating."""
    st.subheader("Similarity to T0")
    st.session_state.setdefault("trajectory_metrics", list(METRIC_OPTIONS))
    selected = st.multiselect(
        "Similarity metrics", list(METRIC_OPTIONS),
        key="trajectory_metrics",
    )
    if result is None or not result.chain_count:
        st.info("Select chains and choose Update plot to display a trajectory.")
        return
    if not selected:
        st.info("Choose one or more metrics to display their plots.")
        return
    st.caption("Each metric keeps its own scale. All panels use the applied chain selection.")
    labels = [label for label in METRIC_OPTIONS if label in selected]
    if len(labels) == 1:
        _render_metric_panel(result, labels[0])
        return
    for start in range(0, len(labels), 2):
        columns = st.columns(2)
        for column, label in zip(columns, labels[start:start + 2]):
            with column:
                _render_metric_panel(result, label)
