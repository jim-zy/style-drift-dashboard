"""Select validated chain identities and read their unchanged text."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

if __package__:
    from .data import PARAPHRASERS
else:
    from data import PARAPHRASERS


STAGES = ("T0", "T1", "T2", "T3")


@dataclass(frozen=True)
class ChainIdentity:
    """The shared identity for a selected chain and its future analysis results."""

    dataset: str
    key: str
    source: str
    paraphraser: str
    chain_id: str | None = None


@dataclass(frozen=True)
class StageText:
    """One stage, with an explicit missing or ambiguous result when necessary."""

    stage: str
    text: str | None
    record_count: int


def available_sources(catalog: pd.DataFrame) -> list[str]:
    """List sources in the validated chain catalog, placing Human first."""
    return sorted(catalog["source"].unique(), key=lambda source: (source != "Human", source))


def available_paraphrasers(catalog: pd.DataFrame, source: str) -> list[str]:
    """List only settings represented by accepted chains for this source."""
    settings = set(catalog.loc[catalog["source"].eq(source), "paraphraser"])
    return [setting for setting in PARAPHRASERS if setting in settings]


def available_keys(catalog: pd.DataFrame, source: str, paraphraser: str) -> list[str]:
    """Choose only accepted branches; shared originals never invent new ones."""
    matching = catalog["source"].eq(source) & catalog["paraphraser"].eq(paraphraser)
    return sorted(catalog.loc[matching, "key"].unique())


def read_chain(frame: pd.DataFrame, identity: ChainIdentity) -> dict[str, StageText]:
    """Resolve T0 independently of setting and rewrites within the exact chain.

    Empty strings are valid texts. Missing and duplicate stage records remain
    distinguishable, and duplicates are never silently resolved to one row.
    """
    document = frame.loc[
        frame["dataset"].eq(identity.dataset)
        & frame["key"].eq(identity.key)
        & frame["source"].eq(identity.source)
    ]
    result = {}
    for stage in STAGES:
        matching = document["stage"].eq(stage)
        if stage != "T0":
            matching &= document["paraphraser"].eq(identity.paraphraser)
        records = document.loc[matching, "text"]
        count = len(records)
        result[stage] = StageText(stage, records.iloc[0] if count == 1 else None, count)
    return result
