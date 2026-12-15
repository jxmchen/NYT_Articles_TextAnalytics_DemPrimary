"""NYT Archive API: every article's metadata for a month, in one call per month.

Only the API's own fields are used (headline, abstract, lead paragraph, and the
NYT's subject and person tags). Article pages are never scraped. The NYT's
terms don't allow redistributing its content, so raw responses stay in
data/raw/ (git-ignored) and only aggregates are ever published.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from ..cache import fetch
from ..config import NEWSROOM_TZ, RAW_DIR, STUDY_END, STUDY_START

ARCHIVE_URL = "https://api.nytimes.com/svc/archive/v1/{year}/{month}.json"

#: NYT keyword types we keep, normalized (the API has used both "persons" and "Person").
_KEYWORD_TYPES = {
    "persons": "persons",
    "person": "persons",
    "subject": "subjects",
    "subjects": "subjects",
    "organizations": "organizations",
    "organization": "organizations",
    "glocations": "locations",
    "location": "locations",
}

ARTICLE_COLUMNS = [
    "article_id",
    "published_utc",
    "published_date",
    "headline",
    "abstract",
    "lead_paragraph",
    "section",
    "news_desk",
    "document_type",
    "material",
    "word_count",
    "url",
    "persons",
    "subjects",
    "organizations",
    "locations",
]


def months_in_period(start: date = STUDY_START, end: date = STUDY_END) -> list[tuple[int, int]]:
    months: list[tuple[int, int]] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def fetch_archive(
    client: httpx.Client, year: int, month: int, api_key: str, *, refresh: bool = False
) -> Path:
    return fetch(
        client,
        ARCHIVE_URL.format(year=year, month=month),
        RAW_DIR / "nyt" / f"archive-{year}-{month:02d}.json",
        params={"api-key": api_key},
        secret_params=frozenset({"api-key"}),
        refresh=refresh,
    )


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
    """One Archive API document -> one flat article record."""
    keywords: dict[str, list[str]] = {k: [] for k in set(_KEYWORD_TYPES.values())}
    for kw in doc.get("keywords") or []:
        kind = _KEYWORD_TYPES.get(str(kw.get("name", "")).lower())
        value = _text(kw.get("value"))
        if kind and value:
            keywords[kind].append(value)
    headline = doc.get("headline") or {}
    word_count = doc.get("word_count")
    return {
        "article_id": _text(doc.get("uri")) or _text(doc.get("_id")),
        "published_utc": _text(doc.get("pub_date")),
        "headline": _text(headline.get("main")),
        "abstract": _text(doc.get("abstract")),
        "lead_paragraph": _text(doc.get("lead_paragraph")),
        "section": _text(doc.get("section_name")),
        "news_desk": _text(doc.get("news_desk")),
        "document_type": _text(doc.get("document_type")),
        "material": _text(doc.get("type_of_material")),
        "word_count": int(word_count) if isinstance(word_count, int | float) else None,
        "url": _text(doc.get("web_url")),
        **keywords,
    }


def parse_archive(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    docs = (payload.get("response") or {}).get("docs") or []
    return [parse_doc(d) for d in docs]


def build_articles(
    payloads: Iterable[Mapping[str, Any]], start: date = STUDY_START, end: date = STUDY_END
) -> pd.DataFrame:
    """All articles published in [start, end] (newsroom time), one row per article."""
    records = [r for p in payloads for r in parse_archive(p)]
    df = pd.DataFrame.from_records(
        records, columns=[c for c in ARTICLE_COLUMNS if c != "published_date"]
    )
    published = pd.to_datetime(df["published_utc"], utc=True, errors="coerce")
    df["published_utc"] = published
    df["published_date"] = published.dt.tz_convert(NEWSROOM_TZ).dt.date
    in_period = (df["published_date"] >= start) & (df["published_date"] <= end)
    df = df[in_period & (df["article_id"] != "")]
    df = df.drop_duplicates("article_id").sort_values(["published_utc", "article_id"])
    return df[ARTICLE_COLUMNS].reset_index(drop=True)


def load_payloads(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in paths]
