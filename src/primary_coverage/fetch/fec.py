"""Fundraising from the FEC's official API (OpenFEC), aggregates only.

Two kinds of data, neither containing any individual donor:
- **By state:** itemized individual contributions to each candidate, totaled
  per state for the 2020 cycle. Contributions of $200 or less are not
  itemized, so they have no state; this undercounts small-donor campaigns.
  The FEC offers these totals only for the whole 2017-2020 cycle, so Biden's
  include the general election: use them for geography, not for timing.
- **Monthly reports:** each campaign committee's filed totals per reporting
  period (for example, all of February 2020), itemized and unitemized.

An API key is optional: without FEC_API_KEY the public DEMO_KEY is used,
which is rate-limited but enough for these few calls.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ..cache import fetch
from ..config import RAW_DIR, Candidate

API = "https://api.open.fec.gov/v1"
CYCLE = 2020
PER_PAGE = 100
_SECRET = frozenset({"api_key"})


def _pages(
    client: httpx.Client,
    url: str,
    folder: Path,
    params: Mapping[str, str],
    api_key: str,
    *,
    refresh: bool,
    max_pages: int = 50,
) -> list[Path]:
    """Fetches every page of a paginated endpoint; one cached file per page."""
    paths: list[Path] = []
    page = 1
    while page <= max_pages:
        path = fetch(
            client,
            url,
            folder / f"page-{page:02d}.json",
            params={**params, "page": str(page), "per_page": str(PER_PAGE), "api_key": api_key},
            secret_params=_SECRET,
            refresh=refresh,
        )
        paths.append(path)
        pages = int(json.loads(path.read_text())["pagination"]["pages"])
        if page >= pages:
            break
        page += 1
    return paths


def fetch_by_state(
    client: httpx.Client, candidate: Candidate, api_key: str, *, refresh: bool = False
) -> list[Path]:
    return _pages(
        client,
        f"{API}/schedules/schedule_a/by_state/by_candidate/",
        RAW_DIR / "fec" / f"by-state-{candidate.key}",
        {"candidate_id": candidate.fec_candidate_id, "cycle": str(CYCLE), "election_full": "true"},
        api_key,
        refresh=refresh,
    )


def fetch_reports(
    client: httpx.Client, candidate: Candidate, api_key: str, *, refresh: bool = False
) -> list[Path]:
    return _pages(
        client,
        f"{API}/committee/{candidate.fec_committee_id}/reports/",
        RAW_DIR / "fec" / f"reports-{candidate.key}",
        {"cycle": str(CYCLE), "sort": "coverage_end_date"},
        api_key,
        refresh=refresh,
    )


def _results(paths: Iterable[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        out.extend(json.loads(p.read_text())["results"])
    return out


def build_by_state(pages_by_candidate: Mapping[str, Iterable[Path]]) -> pd.DataFrame:
    """One row per candidate and state: itemized total and number of contributions."""
    rows = [
        {
            "candidate": key,
            "state": r["state"],
            "state_name": r.get("state_full") or "",
            "itemized_total": float(r["total"]),
            "itemized_count": int(r["count"]),
        }
        for key, paths in pages_by_candidate.items()
        for r in _results(paths)
        if r.get("state")
    ]
    df = pd.DataFrame(
        rows, columns=["candidate", "state", "state_name", "itemized_total", "itemized_count"]
    )
    return df.sort_values(["candidate", "state"]).reset_index(drop=True)


def build_reports(pages_by_candidate: Mapping[str, Iterable[Path]]) -> pd.DataFrame:
    """One row per candidate and reporting period (latest amendment of each report only)."""
    rows = []
    for key, paths in pages_by_candidate.items():
        for r in _results(paths):
            if not r.get("most_recent", True):
                continue  # superseded by an amendment
            rows.append(
                {
                    "candidate": key,
                    "report_type": r["report_type"],
                    "period_start": pd.Timestamp(r["coverage_start_date"]).date(),
                    "period_end": pd.Timestamp(r["coverage_end_date"]).date(),
                    "individual_total": float(r.get("total_individual_contributions_period") or 0),
                    "individual_itemized": float(
                        r.get("individual_itemized_contributions_period") or 0
                    ),
                    "individual_unitemized": float(
                        r.get("individual_unitemized_contributions_period") or 0
                    ),
                    "receipts_total": float(r.get("total_receipts_period") or 0),
                }
            )
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(["candidate", "report_type", "period_start", "period_end"])
    return df.sort_values(["candidate", "period_end"]).reset_index(drop=True)
