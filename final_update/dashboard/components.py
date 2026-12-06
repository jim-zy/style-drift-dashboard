"""Layout and component boundaries for the chain comparison reader."""

from html import escape
from pathlib import Path
from random import choice

import streamlit as st

from chains import (
    ChainIdentity, StageText, available_keys, available_paraphrasers,
    available_sources, read_chain,
)
from data import DataReadError
from prepared import PreparedDataset, load_prepared_dataset, prepared_signature

STAGES = ("T1", "T2", "T3")
STAGE_NAMES = {"T1": "First", "T2": "Second", "T3": "Third"}


def _reset_selection(*widget_keys: str) -> None:
    for key in widget_keys:
        st.session_state[key] = None
    st.session_state["selected_chain"] = None
    st.session_state["active_stage"] = "T1"


def _prepare_choice(key: str, options: list[str], *, default: bool = True) -> None:
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0] if default and options else None


def _choose_random(keys: list[str]) -> None:
    # Callbacks run before the key widget is rendered on the next run.
    candidates = [key for key in keys if key != st.session_state.get("chain_key")]
    st.session_state["chain_key"] = choice(candidates or keys)
    _reset_selection()


def _load_selected_dataset(path: Path, dataset: str) -> PreparedDataset:
    """Keep one validated dataset per session; invalidate on export changes."""
    signature = prepared_signature(path, dataset)
    cached = st.session_state.get("_dataset_cache")
    if cached is None or cached[0] != signature:
        _reset_selection("chain_source", "chain_paraphraser", "chain_key")
        # Release the previous dataset before reading the next one.
        st.session_state.pop("_dataset_cache", None)
        del cached
        with st.spinner(f"Loading {dataset}…"):
            prepared = load_prepared_dataset(path, dataset)
        st.session_state["_dataset_cache"] = (signature, prepared)
    return st.session_state["_dataset_cache"][1]


def render_chain_selector(
    datasets: dict[str, Path],
) -> tuple[ChainIdentity | None, PreparedDataset | None]:
    """Manual and random selection share the same validated chain catalog."""
    with st.container(border=True):
        st.subheader("Select a chain")
        dataset_column, source_column, setting_column, key_column = st.columns(4)
        with dataset_column:
            _prepare_choice("chain_dataset", list(datasets))
            dataset = st.selectbox(
                "Dataset", list(datasets), key="chain_dataset", index=None,
                on_change=_reset_selection,
                args=("chain_source", "chain_paraphraser", "chain_key"),
            )
        try:
            prepared = _load_selected_dataset(datasets[dataset], dataset)
        except DataReadError as exc:
            st.error(str(exc))
            return None, None
        catalog = prepared.chains
        with source_column:
            sources = available_sources(catalog)
            _prepare_choice("chain_source", sources)
            source = st.selectbox(
                "Original source", sources, key="chain_source", index=None,
                disabled=not sources, format_func=lambda value: value or "(empty source)",
                on_change=_reset_selection, args=("chain_paraphraser", "chain_key"),
            )
        with setting_column:
            settings = available_paraphrasers(catalog, source) if source is not None else []
            _prepare_choice("chain_paraphraser", settings)
            setting = st.selectbox(
                "Paraphraser setting", settings, key="chain_paraphraser", index=None,
                disabled=not settings, on_change=_reset_selection, args=("chain_key",),
            )
        with key_column:
            keys = available_keys(catalog, source, setting) if setting is not None else []
            _prepare_choice("chain_key", keys, default=False)
            document_key = st.selectbox(
                "Document key", keys, key="chain_key", index=None,
                placeholder="Search or select a key", disabled=not keys,
                format_func=lambda value: value or "(empty key)",
                on_change=_reset_selection,
            )
        st.button(
            "Random chain", key="chain_random", disabled=not keys,
            on_click=_choose_random, args=(keys,),
        )
        if keys:
            st.caption(f"{len(keys):,} complete chains · All four stages contain text. Random uses the current choices.")
        else:
            st.info("No complete chains are available for this selection.")

    identity = None
    if document_key is not None:
        match = catalog.loc[
            catalog["key"].eq(document_key) & catalog["source"].eq(source)
            & catalog["paraphraser"].eq(setting)
        ].iloc[0]
        identity = ChainIdentity(
            dataset=dataset, key=document_key, source=source, paraphraser=setting,
            chain_id=match["chain_id"],
        )
    return identity, prepared


def _move_stage(direction: int) -> None:
    """Move one comparison card, stopping at the first and last stages."""
    index = STAGES.index(st.session_state["active_stage"])
    st.session_state["active_stage"] = STAGES[
        max(0, min(index + direction, len(STAGES) - 1))
    ]


def _render_passage(record: StageText | None) -> None:
    if record is None:
        st.info("Select a document key or choose a random chain.")
    elif record.record_count == 0:
        st.info(f"{record.stage} is unavailable for this chain.")
    elif record.record_count > 1:
        st.warning(f"{record.stage} has {record.record_count} matching records; the passage is ambiguous.")
    elif record.text is None or not record.text.strip():
        st.caption("This record contains empty text.")
    else:
        # Treat corpus text literally, including HTML-like text and leading newlines.
        # The span prevents HTML's special removal of a newline just after <pre>.
        st.html(f'<pre class="passage-text"><span>{escape(record.text)}</span></pre>')


def render_text_comparison(
    selected_chain: ChainIdentity | None, prepared: PreparedDataset | None,
) -> None:
    """Keep T0 fixed while paging the right pane through the rewrite stages."""
    passages = {}
    if selected_chain is not None and prepared is not None:
        catalog = prepared.chains
        matching = catalog.loc[
            catalog["chain_id"].eq(selected_chain.chain_id)
            & catalog["dataset"].eq(selected_chain.dataset)
            & catalog["key"].eq(selected_chain.key)
            & catalog["source"].eq(selected_chain.source)
            & catalog["paraphraser"].eq(selected_chain.paraphraser)
        ]
        passages = read_chain(prepared.texts, selected_chain)
        if len(matching) != 1 or any(
            record.record_count != 1 or record.text is None or not record.text.strip()
            for record in passages.values()
        ):
            st.session_state["selected_chain"] = None
            st.error("This chain is no longer complete. Choose a chain from valid prepared data.")
            return
    st.html(Path(__file__).with_name("reader.css"))
    stage = st.session_state["active_stage"]
    index = STAGES.index(stage)
    original, rewrite = st.columns(2, gap="large")

    with original:
        st.subheader("T0 — Original")
        with st.container(height=400, border=True, key="original_reader"):
            _render_passage(passages.get("T0"))

    with rewrite:
        st.subheader(f"{stage} — {STAGE_NAMES[stage]} paraphrase")
        with st.container(height=400, border=True, key="rewrite_card"):
            # The text scrolls independently of the fixed hover controls.
            with st.container(height="stretch", border=False, key=f"rewrite_text_{stage}"):
                _render_passage(passages.get(stage))
            with st.container(key="stage_previous_zone"):
                st.button(
                    "Previous paraphrase", icon=":material/chevron_left:",
                    key="stage_previous", disabled=selected_chain is None or index == 0,
                    on_click=_move_stage, args=(-1,),
                )
            with st.container(key="stage_next_zone"):
                st.button(
                    "Next paraphrase", icon=":material/chevron_right:",
                    key="stage_next", disabled=selected_chain is None or index == len(STAGES) - 1,
                    on_click=_move_stage, args=(1,),
                )
