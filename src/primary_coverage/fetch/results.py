"""Results of every 2020 Democratic contest, from Wikipedia's results table.

No single official dataset covers every state, so this uses the summary table
in "Results of the 2020 Democratic Party presidential primaries", pinned to one
page revision so the data can't change. Only facts are kept (votes,
delegates, dates); they were spot-checked against official state results.

"winner" is the candidate with the most votes. In Iowa that is Sanders, though
Buttigieg won one more state delegate equivalent.
"""

from __future__ import annotations

import io
import json
import re
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from ..cache import fetch
from ..config import CANDIDATES, RAW_DIR

WIKI_API = "https://en.wikipedia.org/w/api.php"
PAGE = "Results_of_the_2020_Democratic_Party_presidential_primaries"
REVISION = "1388566610"  # 2026-11-28

_DATE = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug)\s+(\d{1,2})")
_MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"], 1)}
_VOTES = re.compile(r"([\d,]+)\s+votes")
_DELEGATES = re.compile(r"(\d+)\s+delegates?\b")
_FOOTNOTE = re.compile(r"\[[^\]]*\]")

RESULT_COLUMNS = [
    "date",
    "contest",
    "kind",
    "total_votes",
    "total_delegates",
    *[f"{c.key}_{f}" for c in CANDIDATES for f in ("votes", "delegates", "share")],
    "winner",
]


def fetch_results_page(client: httpx.Client, *, refresh: bool = False) -> Path:
    return fetch(
        client,
        WIKI_API,
        RAW_DIR / "results" / f"wikipedia-{REVISION}.json",
        params={
            "action": "parse",
            "oldid": REVISION,
            "prop": "text",
            "format": "json",
            "formatversion": "2",
        },
        refresh=refresh,
    )


def _number(pattern: re.Pattern[str], cell: object) -> int | None:
    if not isinstance(cell, str):
        return None
    m = pattern.search(cell)
    return int(m.group(1).replace(",", "")) if m else None


def _summary_table(html: str) -> pd.DataFrame:
    for table in pd.read_html(io.StringIO(html)):
        columns = [str(c) for c in table.columns]
        if all(c.results_name in columns for c in CANDIDATES):
            return table
    raise ValueError("couldn't find the results summary table")


def parse_results(html: str) -> pd.DataFrame:
    """One row per contest: votes, delegates and vote share for each candidate, and the winner."""
    table = _summary_table(html)
    date_col, contest_col = table.columns[0], table.columns[1]
    total_col = table.columns[-1]
    candidate_cols = list(table.columns[2:-1])
    rows = []
    for _, row in table.iterrows():
        m = _DATE.match(str(row[date_col]))
        if not m:
            continue  # header, totals and section rows
        contest_raw = _FOOTNOTE.sub("", str(row[contest_col])).strip()
        kind = "caucus" if "caucus" in contest_raw.lower() else "primary"
        contest = re.sub(r"\s+caucus(es)?$", "", contest_raw, flags=re.IGNORECASE).strip()
        votes = {str(c): _number(_VOTES, row[c]) for c in candidate_cols}
        total_votes = _number(_VOTES, row[total_col])
        record: dict[str, object] = {
            "date": date(2020, _MONTHS[m.group(1)], int(m.group(2))),
            "contest": contest,
            "kind": kind,
            "total_votes": total_votes,
            "total_delegates": _number(re.compile(r"^(\d+)"), row[total_col]),
        }
        for cand in CANDIDATES:
            cell = row[cand.results_name]
            v = votes.get(cand.results_name)
            record[f"{cand.key}_votes"] = v
            record[f"{cand.key}_delegates"] = _number(_DELEGATES, cell)
            record[f"{cand.key}_share"] = v / total_votes if v is not None and total_votes else None
        counted = {k: v for k, v in votes.items() if v is not None and k != "Other"}
        record["winner"] = max(counted, key=lambda k: counted[k]) if counted else None
        rows.append(record)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def build_results(path: Path) -> pd.DataFrame:
    html = json.loads(path.read_text())["parse"]["text"]
    return parse_results(html)
