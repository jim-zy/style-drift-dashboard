"""Home, exact-text reading, and independent measurement selection."""

import streamlit as st

from components import render_chain_selector, render_text_comparison
from data import DataReadError
from measurement_view import render_measurements_view
from prepared import discover_prepared_datasets, resolve_app_data_dir


VIEWS = ("Home", "Read texts", "Measurements")
READER_WIDGET_KEYS = ("chain_dataset", "chain_source", "chain_paraphraser", "chain_key")
PAGE_WIDGET_KEYS = {
    "Home": (),
    "Read texts": READER_WIDGET_KEYS,
    # Measurements preserves choices across its own selection/results screens.
    "Measurements": (),
}


def _go_to(view: str) -> None:
    st.session_state["app_view"] = view


def _restore_page_choices(view: str) -> None:
    # Streamlit removes widget state for controls absent from the current page.
    # Keep a separate snapshot; only restore when entering a different page.
    if st.session_state.get("_last_view") != view:
        for key, value in st.session_state.get(f"_page_choices_{view}", {}).items():
            st.session_state[key] = value
    st.session_state["_last_view"] = view


def _remember_page_choices(view: str) -> None:
    st.session_state[f"_page_choices_{view}"] = {
        key: st.session_state[key] for key in PAGE_WIDGET_KEYS[view] if key in st.session_state
    }


def _home() -> None:
    st.header("Explore the dataset")
    st.caption("Choose a view to get started.")
    reader, measurements = st.columns(2)
    with reader, st.container(border=True):
        st.subheader("Read texts")
        st.write("Read one document chain. Keep T0 beside its T1, T2 or T3 rewrite.")
        st.button("Open text reader →", key="home_reader", on_click=_go_to, args=("Read texts",))
    with measurements, st.container(border=True):
        st.subheader("Compare measurements")
        st.write("Choose chains or datasets to explore similarity to T0 and each paraphraser’s feature changes.")
        st.button("Open measurements →", key="home_measurements", on_click=_go_to, args=("Measurements",))


def main() -> None:
    st.set_page_config(page_title="Style Drift", layout="wide")
    st.session_state.setdefault("selected_chain", None)
    st.session_state.setdefault("active_stage", "T1")
    st.session_state.setdefault("app_view", "Home")
    # Discard obsolete combined-view caches in an already open browser session.
    st.session_state.pop("_measurement_cache", None)
    st.session_state.pop("selected_chain_measurements", None)

    st.title("Style Drift")
    view = st.radio("View", VIEWS, key="app_view", horizontal=True, label_visibility="collapsed")
    _restore_page_choices(view)
    if view == "Home":
        _home()
        return
    directory = resolve_app_data_dir()
    try:
        datasets = discover_prepared_datasets(directory)
    except DataReadError as exc:
        st.error(str(exc))
        st.stop()
    if not datasets:
        st.info("No prepared datasets found. Set APP_DATA_DIR to your prepared app data folder.")
        st.stop()

    if view == "Read texts":
        st.header("Read texts")
        st.caption("Keep the original in view as you move through its paraphrases.")
        selected_chain, prepared = render_chain_selector(datasets)
        st.session_state["selected_chain"] = selected_chain
        render_text_comparison(selected_chain, prepared)
    else:
        st.header("Compare measurements")
        render_measurements_view(directory)
    _remember_page_choices(view)


if __name__ == "__main__":
    main()
