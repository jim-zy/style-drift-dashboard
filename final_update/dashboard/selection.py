"""In-memory browsing and selection helpers; no corpus files are changed."""

from collections.abc import Iterable, MutableMapping
from operator import index
from typing import Any

import pandas as pd


def filter_records(
    frame: pd.DataFrame,
    *,
    sources: Iterable[str] | None = None,
    stages: Iterable[str] | None = None,
    paraphrasers: Iterable[str] | None = None,
    query: str = "",
    search_in: str = "Key or text",
) -> pd.DataFrame:
    """Return matching records without changing their fields or input order.

    ``None`` leaves a metadata field unrestricted; an empty list matches none.
    Search is a literal, case-insensitive substring match. Whitespace in the
    query is meaningful, just as it is in the original text.
    """
    search_columns = {
        "Key": ("key",),
        "Text": ("text",),
        "Key or text": ("key", "text"),
    }
    if search_in not in search_columns:
        raise ValueError(f"Unknown search field: {search_in}")

    mask = pd.Series(True, index=frame.index)
    for column, values in (
        ("source", sources),
        ("stage", stages),
        ("paraphraser", paraphrasers),
    ):
        if values is not None:
            mask &= frame[column].isin(values)

    if query:
        matches = pd.Series(False, index=frame.index)
        for column in search_columns[search_in]:
            matches |= frame[column].str.contains(query, case=False, regex=False, na=False)
        mask &= matches

    return frame.loc[mask].copy()


def choose_records(
    frame: pd.DataFrame,
    count: int,
    *,
    random_sample: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Choose the first N records or a repeatable sample without replacement.

    Counts are bounded only by the available records. Nonpositive counts
    return an empty frame with the original columns.
    """
    count = max(0, min(index(count), len(frame)))
    if random_sample and count:
        return frame.sample(n=count, replace=False, random_state=seed)
    return frame.iloc[:count].copy()


def add_records(
    selection: MutableMapping[str, dict[str, Any]], records: pd.DataFrame
) -> int:
    """Add unseen record snapshots to a session's ordered selection.

    Existing entries keep their original order and content. Keeping snapshots
    allows reading a selected passage after its dataset leaves the browse view.
    """
    columns = list(records.columns)
    id_position = columns.index("record_id")
    added = 0
    for values in records.itertuples(index=False, name=None):
        record_id = values[id_position]
        if record_id not in selection:
            selection[record_id] = dict(zip(columns, values))
            added += 1
    return added


def remove_records(
    selection: MutableMapping[str, dict[str, Any]], record_ids: Iterable[str]
) -> int:
    """Remove only the requested IDs, returning the number actually removed."""
    removed = 0
    for record_id in record_ids:
        if record_id in selection:
            del selection[record_id]
            removed += 1
    return removed
