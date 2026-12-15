"""Outcomes: does coverage move with the polls, the results and the money?

The 2020 project trained a logistic regression on 26 states to predict winners
from coverage. That can't work: NYT coverage is national, and the 14 Super
Tuesday states all voted on the same day, so coverage doesn't vary between
them. Any such model only re-learns the polls. This module is descriptive:

1. **Polling averages** over time (national), from FiveThirtyEight's polls.
2. **Coverage vs polls,** day by day, and whether changes in one lead the
   other (exploratory: one month of daily data is short).
3. **Coverage around each early contest:** the days before vs the days after.
4. **Polling error by contest:** the final polling average vs the result. If
   late momentum (coverage, endorsements) moved voters, the polls would
   underestimate the candidate who gained.
5. **Fundraising by month** from the campaigns' FEC reports.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..config import STUDY_END, STUDY_START

#: Preferred population when a poll asked several (likely voters first).
_POPULATION_ORDER = {"lv": 0, "rv": 1, "v": 2, "a": 3}
EARLY_CONTESTS = ("Iowa", "New Hampshire", "Nevada", "South Carolina")


# --- Polls ---------------------------------------------------------------------------------


def one_row_per_poll(polls: pd.DataFrame) -> pd.DataFrame:
    """One row per poll and candidate: the preferred population, averaged over its questions."""
    p = polls.assign(rank=polls["population"].map(_POPULATION_ORDER).fillna(9))
    best = p.groupby("poll_id")["rank"].transform("min")
    p = p[p["rank"] == best]
    keys = ["poll_id", "pollster", "state", "end_date", "candidate"]
    out = p.groupby(keys, as_index=False).agg(
        pct=("pct", "mean"), sample_size=("sample_size", "max")
    )
    return out.sort_values(["end_date", "poll_id", "candidate"]).reset_index(drop=True)


def poll_margins(polls: pd.DataFrame) -> pd.DataFrame:
    """One row per poll: Biden and Sanders shares and Biden's margin (points)."""
    wide = one_row_per_poll(polls).pivot_table(
        index=["poll_id", "pollster", "state", "end_date"], columns="candidate", values="pct"
    )
    wide = wide.dropna(subset=["biden", "sanders"]).reset_index()
    wide["margin"] = wide["biden"] - wide["sanders"]
    return wide


def daily_average(
    polls: pd.DataFrame,
    state: str = "National",
    start: date = STUDY_START,
    end: date = STUDY_END,
    window_days: int = 14,
) -> pd.DataFrame:
    """For each day: the mean of polls that ended in the previous `window_days` days.

    A simple, transparent average: each poll counts once, and a pollster's
    polls are averaged first so frequent trackers don't dominate.
    """
    m = poll_margins(polls)
    m = m[m["state"] == state]
    rows = []
    day = start
    while day <= end:
        recent = m[(m["end_date"] <= day) & (m["end_date"] > day - timedelta(days=window_days))]
        by_pollster = recent.groupby("pollster")[["biden", "sanders", "margin"]].mean()
        rows.append(
            {
                "day": day,
                "polls": len(recent),
                "pollsters": len(by_pollster),
                "biden_poll": by_pollster["biden"].mean() if len(by_pollster) else np.nan,
                "sanders_poll": by_pollster["sanders"].mean() if len(by_pollster) else np.nan,
                "margin_poll": by_pollster["margin"].mean() if len(by_pollster) else np.nan,
            }
        )
        day += timedelta(days=1)
    return pd.DataFrame(rows)


def polling_error(
    polls: pd.DataFrame,
    results: pd.DataFrame,
    last_day: date = date(2020, 3, 3),
    window_days: int = 21,
    min_pollsters: int = 2,
) -> pd.DataFrame:
    """Per contest up to `last_day`: final polling average vs actual margin (Biden - Sanders).

    The average uses polls ending within `window_days` before the contest, one
    value per pollster. Contests with fewer than `min_pollsters` are skipped.
    Error = actual - polls: positive means the polls underestimated Biden.
    """
    m = poll_margins(polls)
    rows = []
    for _, r in results[results["date"] <= last_day].iterrows():
        before = m[
            (m["state"] == r["contest"])
            & (m["end_date"] < r["date"])
            & (m["end_date"] >= r["date"] - timedelta(days=window_days))
        ]
        by_pollster = before.groupby("pollster")["margin"].mean()
        if len(by_pollster) < min_pollsters:
            continue
        actual = 100 * (r["biden_share"] - r["sanders_share"])
        rows.append(
            {
                "contest": r["contest"],
                "date": r["date"],
                "group": "Early contests" if r["contest"] in EARLY_CONTESTS else "Super Tuesday",
                "pollsters": len(by_pollster),
                "poll_margin": by_pollster.mean(),
                "actual_margin": actual,
                "error": actual - by_pollster.mean(),
            }
        )
    return pd.DataFrame(rows)


def summarize_error(errors: pd.DataFrame, n_boot: int = 4000, seed: int = 2020) -> pd.DataFrame:
    """Mean polling error per group of contests, with a 95% bootstrap CI over contests."""
    rng = np.random.default_rng(seed)
    rows = []
    for group, part in [("All", errors), *errors.groupby("group", sort=False)]:
        e = part["error"].to_numpy(float)
        boots = rng.choice(e, (n_boot, len(e))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(
            {
                "group": group,
                "contests": len(e),
                "mean_error": float(e.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "underestimated_biden": int((e > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


# --- Coverage vs polls ---------------------------------------------------------------------


def coverage_share(attention_daily: pd.DataFrame, measure: str = "articles") -> pd.DataFrame:
    """Per day: Biden's share of the two candidates' coverage, raw and 7-day centered."""
    wide = attention_daily.pivot_table(index="day", columns="candidate", values=measure)
    total = wide["biden"] + wide["sanders"]
    out = pd.DataFrame({"day": wide.index})
    out["biden_coverage_share"] = (wide["biden"] / total.replace(0, np.nan)).to_numpy()
    rolled = wide.rolling(7, center=True, min_periods=1).sum()
    out["biden_coverage_share_7d"] = (
        rolled["biden"] / (rolled["biden"] + rolled["sanders"])
    ).to_numpy()
    return out


def aligned(attention_daily: pd.DataFrame, poll_average: pd.DataFrame) -> pd.DataFrame:
    """Coverage share and the polling average side by side, one row per day."""
    cov = coverage_share(attention_daily)
    p = poll_average.assign(
        biden_poll_share=poll_average["biden_poll"]
        / (poll_average["biden_poll"] + poll_average["sanders_poll"])
    )
    return cov.merge(p[["day", "biden_poll_share", "margin_poll"]], on="day", how="left")


def _moving_blocks(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def lead_lag(
    table: pd.DataFrame,
    x: str = "biden_coverage_share_7d",
    y: str = "biden_poll_share",
    lags: Sequence[int] = range(-5, 6),
    block: int = 5,
    n_boot: int = 2000,
    seed: int = 2020,
) -> pd.DataFrame:
    """Correlation of daily *changes* in x and y, with x shifted by each lag.

    Positive lag k: coverage change on day t vs poll change on day t + k
    (coverage leading). Changes, not levels, so a shared trend doesn't create
    a correlation by itself. CIs from a moving-block bootstrap (blocks of days).
    Exploratory: about 30 days of data.
    """
    rng = np.random.default_rng(seed)
    dx = table[x].diff().to_numpy()
    dy = table[y].diff().to_numpy()
    rows = []
    for k in lags:
        a = dx[: len(dx) - k] if k >= 0 else dx[-k:]
        b = dy[k:] if k >= 0 else dy[: len(dy) + k]
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        if len(a) < block * 2:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        boots = []
        for _ in range(n_boot):
            idx = _moving_blocks(len(a), block, rng)
            if np.std(a[idx]) > 0 and np.std(b[idx]) > 0:
                boots.append(np.corrcoef(a[idx], b[idx])[0, 1])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"lag": k, "days": len(a), "r": r, "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(rows)


def around_contests(
    attention_daily: pd.DataFrame, results: pd.DataFrame, days: int = 3
) -> pd.DataFrame:
    """For each early contest: Biden's coverage share in the days before vs after.

    Before: the `days` days before the contest day. After: the `days` days after
    it (results come in that night, or later in Iowa's case).
    """
    wide = attention_daily.pivot_table(index="day", columns="candidate", values="articles")
    rows = []
    for _, r in results[results["contest"].isin(EARLY_CONTESTS)].iterrows():
        d = r["date"]
        before = wide.loc[[x for x in wide.index if d - timedelta(days=days) <= x < d]]
        after = wide.loc[[x for x in wide.index if d < x <= d + timedelta(days=days)]]

        def share(w: pd.DataFrame) -> float:
            total = w["biden"].sum() + w["sanders"].sum()
            return float(w["biden"].sum() / total) if total else np.nan

        rows.append(
            {
                "contest": r["contest"],
                "date": d,
                "winner": r["winner"],
                "biden_margin": 100 * (r["biden_share"] - r["sanders_share"]),
                "days_before": len(before),
                "days_after": len(after),  # fewer near the study's edges
                "share_before": share(before),
                "share_after": share(after),
                "change": share(after) - share(before),
            }
        )
    return pd.DataFrame(rows)


# --- Money ---------------------------------------------------------------------------------


def fundraising_by_month(
    reports: pd.DataFrame, months: Sequence[str] = ("M2", "M3", "M4")
) -> pd.DataFrame:
    """Individual contributions per month (FEC monthly reports: M2 = January, M3 = February...)."""
    r = reports[reports["report_type"].isin(months)]
    wide = r.pivot_table(
        index=["report_type", "period_start", "period_end"],
        columns="candidate",
        values="individual_total",
    )
    wide = wide.reset_index().sort_values("period_start")
    wide["biden_share"] = wide["biden"] / (wide["biden"] + wide["sanders"])
    wide["month"] = pd.to_datetime(wide["period_start"]).dt.strftime("%B %Y")
    return wide[["month", "report_type", "biden", "sanders", "biden_share"]].reset_index(drop=True)


def error_sensitivity(
    polls: pd.DataFrame, results: pd.DataFrame, windows: Sequence[int] = (7, 14, 21)
) -> pd.DataFrame:
    """The polling-error summary for several poll windows, to show it isn't a choice of window."""
    parts = []
    for w in windows:
        errors = polling_error(polls, results, window_days=w)
        parts.append(summarize_error(errors).assign(window_days=w))
    return pd.concat(parts, ignore_index=True)
