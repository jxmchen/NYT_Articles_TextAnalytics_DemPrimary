"""Attention: how much NYT coverage each candidate got, day by day and by phase of the race.

Three measures per candidate, from the mention finder and the NYT's tags:
- **articles:** articles that name or describe him in the headline, abstract or lead;
- **headlines:** articles that name him in the headline (the most prominent coverage);
- **tagged:** articles the NYT itself tagged with him (includes body-only mentions).

Comparisons between the candidates come with 95% intervals from a *block
bootstrap over days*: whole days are resampled, because articles on the same
day share the same news and aren't independent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..config import CANDIDATES, EVENTS, STUDY_END, STUDY_START

MEASURES = ("articles", "headlines", "tagged")
#: A day-level bootstrap needs enough days; shorter phases get no interval (and aren't "clear").
MIN_DAYS_FOR_CI = 5


@dataclass(frozen=True)
class Phase:
    name: str
    start: date
    end: date  # inclusive


#: The period split at each early contest; a contest day starts the phase it opens.
PHASES: tuple[Phase, ...] = (
    Phase("Before Iowa", STUDY_START, date(2020, 2, 2)),
    Phase("Iowa to New Hampshire", date(2020, 2, 3), date(2020, 2, 10)),
    Phase("New Hampshire to Nevada", date(2020, 2, 11), date(2020, 2, 21)),
    Phase("Nevada to South Carolina", date(2020, 2, 22), date(2020, 2, 28)),
    Phase("South Carolina to Super Tuesday", date(2020, 2, 29), STUDY_END),
)


def phase_of(day: date, phases: Sequence[Phase] = PHASES) -> str:
    for p in phases:
        if p.start <= day <= p.end:
            return p.name
    raise ValueError(f"{day} is outside the study period")


def daily(article_candidates: pd.DataFrame, all_articles: pd.DataFrame) -> pd.DataFrame:
    """One row per day and candidate: counts for each measure, and the day's total articles.

    Days with no coverage of a candidate get zeros (they're real data, not missing).
    """
    ac = article_candidates.assign(
        articles=article_candidates["mentioned"],
        headlines=article_candidates["in_headline"],
    )
    counts = ac.groupby(["published_date", "candidate"])[list(MEASURES)].sum().astype(int)
    days = pd.date_range(STUDY_START, STUDY_END).date
    keys = [c.key for c in CANDIDATES]
    full = pd.MultiIndex.from_product([days, keys], names=["published_date", "candidate"])
    out = counts.reindex(full, fill_value=0).reset_index()
    totals = all_articles.groupby("published_date").size().rename("all_articles")
    out = out.merge(totals, left_on="published_date", right_index=True, how="left")
    out["all_articles"] = out["all_articles"].fillna(0).astype(int)
    out["phase"] = out["published_date"].map(phase_of)
    return out.rename(columns={"published_date": "day"})


def with_rolling(daily_df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Adds a centered rolling mean of each measure, per candidate, for charts."""
    parts = []
    for _, part in daily_df.sort_values("day").groupby("candidate", sort=False):
        part = part.copy()
        for m in MEASURES:
            part[f"{m}_{window}d"] = part[m].rolling(window, center=True, min_periods=1).mean()
        parts.append(part)
    return pd.concat(parts).sort_values(["day", "candidate"]).reset_index(drop=True)


def _block_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% interval for sum(a) - sum(b), resampling days (a[i] and b[i] together)."""
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].sum(axis=1) - b[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def compare(
    daily_df: pd.DataFrame,
    first: str = "biden",
    second: str = "sanders",
    n_boot: int = 4000,
    seed: int = 2020,
) -> pd.DataFrame:
    """Per phase (and overall) and measure: each candidate's total, the difference, and its 95% CI.

    "clear" says whether the interval excludes zero.
    """
    rng = np.random.default_rng(seed)
    wide = daily_df.pivot_table(index=["day", "phase"], columns="candidate", values=list(MEASURES))
    rows = []
    groups = [
        ("Whole period", wide),
        *((p.name, wide.xs(p.name, level="phase", drop_level=False)) for p in PHASES),
    ]
    for name, part in groups:
        for m in MEASURES:
            a = part[(m, first)].to_numpy(float)
            b = part[(m, second)].to_numpy(float)
            if len(a) >= MIN_DAYS_FOR_CI:
                lo, hi = _block_bootstrap_diff(a, b, n_boot, rng)
            else:
                lo, hi = float("nan"), float("nan")
            rows.append(
                {
                    "phase": name,
                    "measure": m,
                    "days": len(part),
                    first: int(a.sum()),
                    second: int(b.sum()),
                    "difference": int(a.sum() - b.sum()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "clear": bool(lo > 0 or hi < 0),
                }
            )
    return pd.DataFrame(rows)


def event_table() -> pd.DataFrame:
    return pd.DataFrame([{"day": e.day, "label": e.label, "kind": e.kind} for e in EVENTS])
