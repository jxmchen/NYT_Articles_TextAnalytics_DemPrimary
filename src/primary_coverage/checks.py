"""Data checks: fail loudly if a table looks wrong, before any analysis uses it.

Each check returns a list of problems (empty means it passed). The expected
values are known facts about the 2020 race, so a parsing bug shows up here.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from .config import CANDIDATES, STUDY_END, STUDY_START

Check = Callable[[pd.DataFrame], list[str]]


def check_articles(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if len(df) < 3000:
        problems.append(f"only {len(df)} articles; a month of the NYT should have several thousand")
    if df["article_id"].duplicated().any():
        problems.append("duplicate article IDs")
    dates = pd.to_datetime(df["published_date"])
    if dates.min().date() < STUDY_START or dates.max().date() > STUDY_END:
        problems.append("articles outside the study period")
    missing_days = (STUDY_END - STUDY_START).days + 1 - dates.dt.date.nunique()
    if missing_days:
        problems.append(f"{missing_days} days of the study period have no articles")
    for c in CANDIDATES:
        tagged = df["persons"].map(lambda ps, name=c.nyt_person: name in list(ps)).sum()
        if tagged < 50:
            problems.append(f"only {tagged} articles tagged with {c.nyt_person!r}")
    return problems


def check_results(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if not 50 <= len(df) <= 60:
        problems.append(f"{len(df)} contests; expected 57 (50 states, DC, territories, abroad)")
    winners = dict(zip(df["contest"], df["winner"], strict=True))
    biden = dict(zip(df["contest"], df["biden_votes"], strict=True))
    known = {  # contest: (winner, Biden votes) from official results
        "South Carolina": ("Joe Biden", 262_336),
        "New Hampshire": ("Bernie Sanders", 24_944),
        "California": ("Bernie Sanders", 1_613_854),
    }
    for contest, (winner, biden_votes) in known.items():
        if contest not in winners:
            problems.append(f"{contest} missing")
            continue
        got_winner, got_votes = winners[contest], biden[contest]
        if got_winner != winner:
            problems.append(f"{contest}: winner is {got_winner}, expected {winner}")
        if got_votes != biden_votes:
            problems.append(f"{contest}: Biden votes {got_votes}, expected {biden_votes}")
    for c in CANDIDATES:
        share = df[f"{c.key}_share"].dropna()
        if share.empty or not share.between(0, 1).all():
            problems.append(f"{c.key} vote shares missing or outside 0-1")
    return problems


def check_polls(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if len(df) < 500:
        problems.append(f"only {len(df)} poll results")
    if set(df["candidate"]) != {c.key for c in CANDIDATES}:
        problems.append("polls don't cover both candidates")
    if not df["pct"].between(0, 100).all():
        problems.append("poll shares outside 0-100")
    if "National" not in set(df["state"]):
        problems.append("no national polls")
    return problems


def check_fec_by_state(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    for c in CANDIDATES:
        states = df.loc[df["candidate"] == c.key, "state"].nunique()
        if states < 51:
            problems.append(f"{c.key}: contributions from only {states} states")
    if (df["itemized_total"] < 0).any():
        problems.append("negative state totals")
    return problems


def check_fec_reports(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    feb = df[(df["report_type"] == "M3")]
    for c in CANDIDATES:
        if c.key not in set(feb["candidate"]):
            problems.append(f"{c.key}: no February 2020 (M3) report")
    if df.duplicated(["candidate", "report_type", "period_end"]).any():
        problems.append("duplicate reports (amendments not resolved)")
    return problems


def check_article_candidates(df: pd.DataFrame) -> list[str]:
    """The finder and the NYT's own tags should mostly agree (they measure different things:
    a tag can come from the body text, which we don't have)."""
    problems: list[str] = []
    for c in CANDIDATES:
        part = df[df["candidate"] == c.key]
        tagged = part[part["tagged"]]
        if tagged.empty:
            problems.append(f"no articles tagged with {c.key}")
            continue
        share = tagged["mentioned"].mean()
        if share < 0.6:
            problems.append(f"{c.key}: only {share:.0%} of tagged articles name him in the text")
    return problems


CHECKS: dict[str, Check] = {
    "articles": check_articles,
    "results": check_results,
    "polls": check_polls,
    "fec_by_state": check_fec_by_state,
    "fec_reports": check_fec_reports,
    "article_candidates": check_article_candidates,
}
