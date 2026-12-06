"""Separate selection and results screens for measurements.

Only the ten visible metadata rows are sent to the browser. Draft selection is
kept by chain_id across filters/pages and committed on Update plot. Each style
comparison is prepared on first use for that applied selection, then cached.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

if __package__:
    from .cohorts import aggregate_selection, aggregate_signature, catalog_signature, load_chain_catalog
    from .data import DataReadError, PARAPHRASERS
    from .feature_heatmap import (
        DATASET_LABELS, PARAPHRASER_LABELS, render_author_feature_comparison,
        render_dataset_feature_comparison, render_feature_comparison,
    )
    from .style_cohorts import (
        aggregate_author_style_comparison, aggregate_dataset_style_comparison, aggregate_style_comparison,
        load_style_population, style_signature,
    )
    from .trajectory import render_selection_similarity
else:
    from cohorts import aggregate_selection, aggregate_signature, catalog_signature, load_chain_catalog
    from data import DataReadError, PARAPHRASERS
    from feature_heatmap import (
        DATASET_LABELS, PARAPHRASER_LABELS, render_author_feature_comparison,
        render_dataset_feature_comparison, render_feature_comparison,
    )
    from style_cohorts import (
        aggregate_author_style_comparison, aggregate_dataset_style_comparison, aggregate_style_comparison,
        load_style_population, style_signature,
    )
    from trajectory import render_selection_similarity


MEASUREMENT_WIDGET_KEYS = (
    "measurements_datasets", "measurements_sources", "measurements_conditions", "measurements_search",
)
RESULT_WIDGET_KEYS = (
    "measurement_plot_view", "trajectory_metrics", "feature_comparison_mode",
    "feature_dataset_paraphraser", "feature_dataset_stage",
    "feature_author_paraphraser", "feature_author_stage", "feature_author_dataset",
)
PLOT_VIEWS = ("Similarity metrics", "27-feature changes")
FEATURE_COMPARISON_MODES = ("Compare paraphrasers", "Compare datasets", "Compare T0 authors")
PAGE_SIZE = 10


def _show_screen(screen: str) -> None:
    if st.session_state.get("_measurements_screen") != screen:
        st.session_state["_measurements_scroll_top"] = True
    st.session_state["_measurements_screen"] = screen


def _restore_choices(keys: tuple[str, ...]) -> None:
    saved = st.session_state["_measurements_choices"]
    for key in keys:
        if key not in st.session_state and key in saved:
            st.session_state[key] = saved[key]


def _remember_choices(keys: tuple[str, ...]) -> None:
    # Streamlit discards widget state when its screen is absent. Preserve only
    # the active screen's values, keeping the other screen's snapshot intact.
    saved = dict(st.session_state["_measurements_choices"])
    saved.update({key: st.session_state[key] for key in keys if key in st.session_state})
    st.session_state["_measurements_choices"] = saved


def _filters_changed() -> None:
    st.session_state["_measurements_page"] = 0
    st.session_state["_measurements_review"] = False


def _select_all(key: str, options: list[str]) -> None:
    st.session_state[key] = list(options)
    _filters_changed()


def _toggle_chain(chain_id: str, widget_key: str) -> None:
    chosen = set(st.session_state["_measurements_draft"])
    if st.session_state[widget_key]:
        chosen.add(chain_id)
    else:
        chosen.discard(chain_id)
    st.session_state["_measurements_draft"] = chosen


def _add_matching(chain_ids: tuple[str, ...]) -> None:
    st.session_state["_measurements_draft"] = set(st.session_state["_measurements_draft"]).union(chain_ids)


def _clear_selection() -> None:
    st.session_state["_measurements_draft"] = set()
    st.session_state["_measurements_page"] = 0


def _toggle_review() -> None:
    st.session_state["_measurements_review"] = not st.session_state["_measurements_review"]
    st.session_state["_measurements_page"] = 0


def _move_page(direction: int) -> None:
    st.session_state["_measurements_page"] += direction


def filter_catalog(catalog: pd.DataFrame, datasets, sources, conditions, query: str) -> pd.DataFrame:
    """Empty filters mean no matches; keys are searched literally."""
    mask = (catalog.dataset.isin(datasets) & catalog.source.isin(sources)
            & catalog.paraphraser.isin(conditions))
    if query.strip():
        mask &= catalog["key"].str.contains(query.strip(), case=False, regex=False)
    return catalog.loc[mask]


def _load_catalog(directory: Path) -> pd.DataFrame:
    signature = catalog_signature(directory)
    cached = st.session_state.get("_measurements_catalog")
    if cached is None or cached[0] != signature:
        with st.spinner("Loading chain choices…"):
            catalog = load_chain_catalog(directory)
        if catalog_signature(directory) != signature:
            raise DataReadError("Prepared chain choices changed while loading. Please try again.")
        valid = set(catalog.chain_id)
        previous = set(st.session_state["_measurements_draft"])
        st.session_state["_measurements_draft"] = previous.intersection(valid)
        st.session_state["_measurements_page"] = 0
        if cached is not None:
            removed = len(previous - valid)
            st.session_state["_measurements_notice"] = (
                f"Prepared data changed; {removed:,} unavailable chains were removed from the selection. Update plot to refresh."
                if removed else "Prepared data changed. Update plot to refresh your selection."
            )
            st.session_state["_measurements_result"] = None
            st.session_state["_measurements_needs_refresh"] = True
        st.session_state["_measurements_catalog"] = (signature, catalog)
        st.session_state.pop("_measurements_style_population", None)
        st.session_state.pop("_measurements_style_result", None)
        st.session_state.pop("_measurements_dataset_style_result", None)
        st.session_state.pop("_measurements_author_style_results", None)
    return st.session_state["_measurements_catalog"][1]


def _filter_control(label: str, key: str, options: list[str], all_label: str) -> list[str]:
    if key not in st.session_state:
        st.session_state[key] = list(options)
    else:
        st.session_state[key] = [value for value in st.session_state[key] if value in options]
    values = st.multiselect(label, options, key=key, on_change=_filters_changed)
    st.button(all_label, key=f"{key}_all", on_click=_select_all, args=(key, options),
              disabled=len(values) == len(options))
    return values


def _render_rows(frame: pd.DataFrame, selected: set[str]) -> None:
    columns = [0.35, 1, 1.3, 1.8, 2]
    header = st.columns(columns)
    for target, label in zip(header[1:], ("Dataset", "T0 author", "Paraphraser", "Document key")):
        target.markdown(f"**{label}**")
    for row in frame.itertuples(index=False):
        cells = st.columns(columns)
        widget_key = f"measurements_row_{row.chain_id}"
        st.session_state[widget_key] = row.chain_id in selected
        cells[0].checkbox(
            f"Select {row.dataset} / {row.source} / {row.paraphraser} / {row.key}",
            key=widget_key, label_visibility="collapsed", on_change=_toggle_chain,
            args=(row.chain_id, widget_key),
        )
        for target, value in zip(cells[1:], (row.dataset, row.source, row.paraphraser, row.key)):
            target.text(str(value))


def render_measurements_view(directory: Path) -> None:
    """Validate saved state, then render only selection controls or results."""
    defaults = {
        "_measurements_draft": set(), "_measurements_applied": frozenset(),
        "_measurements_result": None, "_measurements_result_signature": None,
        "_measurements_page": 0, "_measurements_review": False,
        "_measurements_needs_refresh": False, "_measurements_notice": None,
        "_measurements_screen": "selection",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if "_measurements_choices" not in st.session_state:
        # Preserve choices when an existing combined-page session reloads.
        st.session_state["_measurements_choices"] = dict(
            st.session_state.get("_page_choices_Measurements", {})
        )
        _remember_choices((*MEASUREMENT_WIDGET_KEYS, *RESULT_WIDGET_KEYS))
    try:
        catalog = _load_catalog(directory)
        signature = aggregate_signature(directory)
    except DataReadError as exc:
        st.error(str(exc))
        return
    previous_signature = st.session_state["_measurements_result_signature"]
    if previous_signature is not None and previous_signature != signature:
        st.session_state["_measurements_result"] = None
        st.session_state["_measurements_needs_refresh"] = True
        st.session_state["_measurements_notice"] = "Saved measurements changed. Update plot to refresh your selection."
    if st.session_state["_measurements_notice"]:
        st.info(st.session_state["_measurements_notice"])
    if st.session_state["_measurements_result"] is None:
        _show_screen("selection")

    screen = st.session_state["_measurements_screen"]
    keys = RESULT_WIDGET_KEYS if screen == "results" else MEASUREMENT_WIDGET_KEYS
    _restore_choices(keys)
    try:
        if screen == "results":
            _render_results(directory, catalog)
        else:
            _render_selection(directory, catalog, signature)
    finally:
        # Also capture controls before Update plot triggers a page rerun.
        _remember_choices(keys)
    if st.session_state.pop("_measurements_scroll_top", False):
        # A rerun retains the browser's old scroll offset. These are separate
        # screens, so start at the top after navigation, not after metric edits.
        # This script is constant and never includes dataset text or user input.
        st.html("""
            <script>
            requestAnimationFrame(() => {
                const main = document.querySelector('[data-testid="stMain"]');
                if (main) main.scrollTo({top: 0, behavior: 'instant'});
            });
            </script>
        """, unsafe_allow_javascript=True)


def _render_results(directory: Path, catalog: pd.DataFrame) -> None:
    result = st.session_state["_measurements_result"]
    heading, navigation = st.columns([4, 1])
    heading.caption("Step 2 of 2 · View plots")
    navigation.button("Edit selection", key="measurements_edit_selection",
                      on_click=_show_screen, args=("selection",), width="stretch")
    if set(st.session_state["_measurements_draft"]) != st.session_state["_measurements_applied"]:
        st.info("Showing the last applied selection. You have selection changes waiting; use Edit selection, then Update plot to apply them.")
    with st.container(border=True):
        st.markdown(f"**{result.chain_count:,} chains · {len(result.datasets)} datasets**")
        st.caption("Each rewrite is compared with its own T0.")
        with st.expander("Selection details"):
            st.write("Datasets: " + ", ".join(result.datasets))
            st.write("T0 authors: " + ", ".join(result.sources))
            st.write("Paraphrasers: " + ", ".join(result.conditions))
    st.session_state.setdefault("measurement_plot_view", PLOT_VIEWS[0])
    plot_view = st.radio("Plot view", PLOT_VIEWS, key="measurement_plot_view", horizontal=True)
    if plot_view == PLOT_VIEWS[0]:
        render_selection_similarity(result)
    else:
        _render_feature_results(directory, catalog)


def _render_feature_results(directory: Path, catalog: pd.DataFrame) -> None:
    """Compare paraphrasers, datasets or T0 authors using applied-chain features."""
    st.session_state.setdefault("feature_comparison_mode", FEATURE_COMPARISON_MODES[0])
    mode = st.radio("Compare across", FEATURE_COMPARISON_MODES,
                    key="feature_comparison_mode", horizontal=True)
    applied = st.session_state["_measurements_applied"]
    chosen = catalog.loc[catalog.chain_id.isin(applied)]
    dataset_scope = None
    if mode == FEATURE_COMPARISON_MODES[1]:
        present = set(chosen.paraphraser)
        conditions = ([value for value in PARAPHRASERS if value in present]
                      + sorted(present - set(PARAPHRASERS)))
        if not conditions:
            st.info("Select chains and choose Update plot to compare datasets.")
            return
        if st.session_state.get("feature_dataset_paraphraser") not in conditions:
            st.session_state["feature_dataset_paraphraser"] = conditions[0]
        if st.session_state.get("feature_dataset_stage") not in ("T1", "T2", "T3"):
            st.session_state["feature_dataset_stage"] = "T3"
        selector, stage_selector = st.columns([2, 1])
        paraphraser = selector.selectbox(
            "Paraphraser", conditions, key="feature_dataset_paraphraser",
            format_func=lambda value: PARAPHRASER_LABELS.get(value, value),
        )
        stage = stage_selector.radio("Rewrite stage", ("T1", "T2", "T3"),
                                     key="feature_dataset_stage", horizontal=True)
        author_scope = sorted(chosen.loc[chosen.paraphraser.eq(paraphraser), "source"].unique(),
                              key=lambda value: (value != "Human", value))
        if len(author_scope) > 1:
            st.caption(
                "T0 authors pooled: " + ", ".join(author_scope) + ". "
                "Use Edit selection to choose one author, such as Human, for a controlled comparison."
            )
        else:
            st.caption("T0 author: " + ", ".join(author_scope))
    elif mode == FEATURE_COMPARISON_MODES[2]:
        present = set(chosen.paraphraser)
        conditions = ([value for value in PARAPHRASERS if value in present]
                      + sorted(present - set(PARAPHRASERS)))
        if not conditions:
            st.info("Select chains and choose Update plot to compare T0 authors.")
            return
        if st.session_state.get("feature_author_paraphraser") not in conditions:
            st.session_state["feature_author_paraphraser"] = conditions[0]
        if st.session_state.get("feature_author_stage") not in ("T1", "T2", "T3"):
            st.session_state["feature_author_stage"] = "T3"
        selector, stage_selector = st.columns([2, 1])
        paraphraser = selector.selectbox(
            "Paraphraser", conditions, key="feature_author_paraphraser",
            format_func=lambda value: PARAPHRASER_LABELS.get(value, value),
        )
        stage = stage_selector.radio("Rewrite stage", ("T1", "T2", "T3"),
                                     key="feature_author_stage", horizontal=True)
        datasets = sorted(chosen.dataset.unique())
        scopes = [None, *datasets]
        if st.session_state.get("feature_author_dataset") not in scopes:
            st.session_state["feature_author_dataset"] = None
        dataset_scope = st.selectbox(
            "Dataset scope", scopes, key="feature_author_dataset",
            format_func=lambda value: ("All selected datasets" if value is None
                                       else DATASET_LABELS.get(value, value)),
        )
    elif chosen.dataset.nunique() > 1:
        st.caption(
            "Selected datasets are pooled within each paraphraser. "
            "Choose Compare datasets to inspect differences between datasets."
        )
    try:
        signature = style_signature(directory)
        cached = st.session_state.get("_measurements_style_population")
        if cached is None or cached[0] != signature:
            with st.spinner("Loading saved features and their reference scales…"):
                population = load_style_population(directory, catalog)
            if style_signature(directory) != signature:
                raise DataReadError("Saved features changed while loading. Please try again.")
            st.session_state["_measurements_style_population"] = (signature, population)
            st.session_state.pop("_measurements_style_result", None)
            st.session_state.pop("_measurements_dataset_style_result", None)
            st.session_state.pop("_measurements_author_style_results", None)
        else:
            population = cached[1]
        if mode == FEATURE_COMPARISON_MODES[2]:
            cache_key = ("author-comparison-v1", signature, applied, dataset_scope)
            author_cache = st.session_state.setdefault("_measurements_author_style_results", {})
            cached_result = author_cache.get(dataset_scope)
            if cached_result is None or cached_result[0] != cache_key:
                with st.spinner("Preparing feature changes for each T0 author…"):
                    result = aggregate_author_style_comparison(
                        population, catalog, applied, dataset=dataset_scope,
                    )
                if style_signature(directory) != signature:
                    raise DataReadError("Saved features changed while preparing the heatmap. Please try again.")
                st.session_state["_measurements_author_style_results"] = {
                    **author_cache, dataset_scope: (cache_key, result),
                }
            else:
                result = cached_result[1]
            render_author_feature_comparison(result, paraphraser, int(stage[1]))
            return
        dataset_mode = mode == FEATURE_COMPARISON_MODES[1]
        cache_name = "_measurements_dataset_style_result" if dataset_mode else "_measurements_style_result"
        version = "dataset-comparison-v1" if dataset_mode else "paraphraser-comparison-v1"
        cache_key = (version, signature, applied)
        cached_result = st.session_state.get(cache_name)
        if cached_result is None or cached_result[0] != cache_key:
            message = ("Preparing feature changes for each dataset…" if dataset_mode
                       else "Matching originals and preparing paraphraser patterns…")
            with st.spinner(message):
                aggregate = aggregate_dataset_style_comparison if dataset_mode else aggregate_style_comparison
                result = aggregate(population, catalog, applied)
            if style_signature(directory) != signature:
                raise DataReadError("Saved features changed while preparing the heatmap. Please try again.")
            st.session_state[cache_name] = (cache_key, result)
        else:
            result = cached_result[1]
        if dataset_mode:
            render_dataset_feature_comparison(result, paraphraser, int(stage[1]))
        else:
            render_feature_comparison(result)
    except DataReadError as exc:
        st.error(f"Feature changes are unavailable. {exc}")


def _render_selection(directory: Path, catalog: pd.DataFrame, signature: tuple) -> None:
    choices = catalog.loc[:, ["chain_id", "dataset", "source", "paraphraser", "key"]]
    heading, navigation = st.columns([4, 1])
    heading.caption("Step 1 of 2 · Select data")
    if st.session_state["_measurements_result"] is not None:
        navigation.button("View current plot", key="measurements_view_results",
                          on_click=_show_screen, args=("results",), width="stretch")

    with st.container(border=True):
        st.subheader("Select chains")
        st.caption("Choose individual chains, or add every chain matching your filters.")
        datasets = sorted(catalog.dataset.unique())
        sources = sorted(catalog.source.unique(), key=lambda value: (value != "Human", value))
        present_conditions = set(catalog.paraphraser)
        conditions = [value for value in PARAPHRASERS if value in present_conditions]
        selected_datasets = _filter_control("Datasets", "measurements_datasets", datasets, "All datasets")
        selected_sources = _filter_control("T0 authors", "measurements_sources", sources, "All authors")
        selected_conditions = _filter_control("Paraphraser", "measurements_conditions", conditions, "All paraphrasers")
        query = st.text_input("Find a document key", key="measurements_search", on_change=_filters_changed,
                              placeholder="Search document keys")
        matching = filter_catalog(choices, selected_datasets, selected_sources, selected_conditions, query)
        matching_ids = set(matching.chain_id)
        chosen = set(st.session_state["_measurements_draft"])
        review = st.session_state["_measurements_review"]
        action_columns = st.columns([1, 1, 2])
        action_columns[0].button(
            "Back to matches" if review else f"Review selected ({len(chosen):,})",
            key="measurements_review", on_click=_toggle_review, disabled=not review and not chosen,
        )
        if not review:
            action_columns[1].button(
                f"Add all matching ({len(matching):,})", key="measurements_add_all",
                on_click=_add_matching, args=(tuple(matching.chain_id),),
                disabled=not matching_ids or matching_ids.issubset(chosen),
            )
        displayed = choices.loc[choices.chain_id.isin(chosen)] if review else matching
        st.caption(f"{len(displayed):,} selected chains · across all filters" if review
                   else f"{len(matching):,} matching complete chains · Add all matching includes every page.")
        pages = max(1, (len(displayed) + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(max(st.session_state["_measurements_page"], 0), pages - 1)
        st.session_state["_measurements_page"] = page
        if displayed.empty:
            st.info("No chains selected." if review else "No chains match these filters.")
        else:
            _render_rows(displayed.iloc[page * PAGE_SIZE:(page + 1) * PAGE_SIZE], chosen)
        page_columns = st.columns([3, 1, 1])
        page_columns[0].caption(f"Page {page + 1:,} of {pages:,}")
        page_columns[1].button("Previous", key="measurements_prev", on_click=_move_page,
                               args=(-1,), disabled=page == 0)
        page_columns[2].button("Next", key="measurements_next", on_click=_move_page,
                               args=(1,), disabled=page == pages - 1)
        st.divider()
        selected_rows = choices.loc[choices.chain_id.isin(chosen)]
        scope_datasets = sorted(selected_rows.dataset.unique())
        scope_sources = sorted(selected_rows.source.unique())
        scope_conditions = sorted(selected_rows.paraphraser.unique())
        st.markdown(f"**{len(chosen):,} chains selected · {len(scope_datasets)} datasets**")
        if chosen:
            st.caption("Datasets: " + ", ".join(scope_datasets) + " · Authors: " + ", ".join(scope_sources)
                       + " · Paraphrasers: " + ", ".join(scope_conditions))
        outside = len(chosen - matching_ids)
        st.caption(f"{outside:,} selected chains are outside the current filters."
                   if outside else "Changing filters keeps your selection.")
        applied = st.session_state["_measurements_applied"]
        pending = chosen != applied or st.session_state["_measurements_needs_refresh"]
        controls = st.columns([1, 1, 3])
        controls[0].button("Clear selection", key="measurements_clear", on_click=_clear_selection,
                           disabled=not chosen)
        update = controls[1].button("Update plot", key="measurements_update", type="primary", disabled=not pending)
        if update:
            try:
                if chosen:
                    with st.spinner(f"Preparing scores for {len(chosen):,} chains…"):
                        result = aggregate_selection(directory, catalog, chosen)
                    if aggregate_signature(directory) != signature:
                        raise DataReadError("Saved measurements changed while preparing the plot. Please update again.")
                else:
                    result = None
                st.session_state["_measurements_result"] = result
                st.session_state["_measurements_result_signature"] = signature
                st.session_state["_measurements_applied"] = frozenset(chosen)
                st.session_state.pop("_measurements_style_result", None)
                st.session_state.pop("_measurements_dataset_style_result", None)
                st.session_state.pop("_measurements_author_style_results", None)
                st.session_state["_measurements_needs_refresh"] = False
                st.session_state["_measurements_notice"] = None
                _show_screen("results" if result is not None else "selection")
                # Open the results screen using the cached aggregate.
                st.rerun()
            except DataReadError as exc:
                st.error(f"Cannot update the plot. {exc}")
        if pending:
            st.caption("Selection changed. Update plot to apply it and open the plots page. The current plot keeps its previous selection."
                       if st.session_state["_measurements_result"] is not None
                       else "Update plot to apply the selected chains and open the plots page.")
        else:
            st.caption("Plot selection is up to date." if chosen else "Select chains to prepare a plot.")
