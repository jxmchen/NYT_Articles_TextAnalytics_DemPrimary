"""2020 Democratic primary polls from FiveThirtyEight (CC BY 4.0).

FiveThirtyEight closed in 2025 and its data URLs now redirect elsewhere, so
this uses the Internet Archive's copy of the file, pinned by checksum. Each
row is one candidate's share in one poll question.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from ..cache import fetch
from ..config import CANDIDATES, RAW_DIR

# Wayback Machine snapshot of FiveThirtyEight's file; "id_" serves the original bytes.
POLLS_URL = (
    "https://web.archive.org/web/20230427025755id_/"
    "https://projects.fivethirtyeight.com/polls-page/data/president_primary_polls_historical.csv"
)
POLLS_SHA256 = "e2626babeaf2db67f40211af3e4df72b5ee28fc70608255240d3ab04b056035d"

#: Polls that ended in this window (up to the day before Super Tuesday) are kept.
POLL_START = date(2020, 1, 1)
POLL_END = date(2020, 3, 2)

POLL_COLUMNS = [
    "poll_id",
    "question_id",
    "pollster",
    "grade",
    "state",
    "start_date",
    "end_date",
    "sample_size",
    "population",
    "candidate",
    "pct",
]


def fetch_polls(client: httpx.Client, *, refresh: bool = False) -> Path:
    return fetch(
        client,
        POLLS_URL,
        RAW_DIR / "polls" / "president_primary_polls_historical.csv",
        sha256=POLLS_SHA256,
        refresh=refresh,
    )


def build_polls(path: Path, start: date = POLL_START, end: date = POLL_END) -> pd.DataFrame:
    """Biden and Sanders shares in Democratic primary polls ending in [start, end]."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = {c.poll_name: c.key for c in CANDIDATES}
    df = raw[
        (raw["cycle"] == "2020")
        & (raw["party"] == "DEM")
        & raw["candidate_name"].isin(names.keys())
    ].copy()
    df["candidate"] = df["candidate_name"].map(names)
    df["start_date"] = pd.to_datetime(df["start_date"], format="%m/%d/%y").dt.date
    df["end_date"] = pd.to_datetime(df["end_date"], format="%m/%d/%y").dt.date
    df["pct"] = pd.to_numeric(df["pct"], errors="coerce")
    df["sample_size"] = pd.to_numeric(df["sample_size"], errors="coerce").astype("Int64")
    df["state"] = df["state"].replace("", "National")
    df = df.rename(columns={"fte_grade": "grade"})
    df = df[(df["end_date"] >= start) & (df["end_date"] <= end) & df["pct"].notna()]
    return df[POLL_COLUMNS].sort_values(["end_date", "poll_id", "candidate"]).reset_index(drop=True)
