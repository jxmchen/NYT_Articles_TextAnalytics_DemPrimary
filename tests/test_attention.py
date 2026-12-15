from datetime import date, timedelta
from itertools import pairwise

import pandas as pd
import pytest

from primary_coverage.analyze.attention import PHASES, compare, daily, phase_of, with_rolling
from primary_coverage.config import STUDY_END, STUDY_START


def test_phases_cover_the_period_without_gaps() -> None:
    assert PHASES[0].start == STUDY_START
    assert PHASES[-1].end == STUDY_END
    for prev, nxt in pairwise(PHASES):
        assert nxt.start == prev.end + timedelta(days=1)
    assert phase_of(date(2020, 2, 3)) == "Iowa to New Hampshire"
    with pytest.raises(ValueError, match="outside"):
        phase_of(date(2020, 3, 3))


def stand_in(biden_per_day: int, sanders_per_day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, arts = [], []
    day = STUDY_START
    n = 0
    while day <= STUDY_END:
        for cand, k in (("biden", biden_per_day), ("sanders", sanders_per_day)):
            for i in range(k):
                rows.append(
                    {
                        "article_id": f"{n}",
                        "published_date": day,
                        "candidate": cand,
                        "mentioned": True,
                        "in_headline": i == 0,
                        "tagged": True,
                    }
                )
                arts.append({"article_id": f"{n}", "published_date": day})
                n += 1
        arts.append({"article_id": f"other{day}", "published_date": day})
        day += timedelta(days=1)
    return pd.DataFrame(rows), pd.DataFrame(arts)


def test_daily_fills_every_day_and_counts() -> None:
    ac, arts = stand_in(3, 1)
    # A day with no Sanders coverage at all must still appear, as zero.
    ac = ac[~((ac["candidate"] == "sanders") & (ac["published_date"] == date(2020, 2, 5)))]
    d = daily(ac, arts)
    assert len(d) == 31 * 2
    row = d[(d["day"] == date(2020, 2, 5)) & (d["candidate"] == "sanders")].iloc[0]
    # The Sanders article still exists; it just isn't counted for him: 3 + 1 + 1 other.
    assert (row["articles"], row["headlines"], row["all_articles"]) == (0, 0, 5)
    biden = d[d["candidate"] == "biden"]
    assert biden["articles"].sum() == 93
    assert biden["headlines"].sum() == 31


def test_rolling_mean_is_per_candidate() -> None:
    ac, arts = stand_in(3, 1)
    r = with_rolling(daily(ac, arts))
    assert set(r.loc[r["candidate"] == "biden", "articles_7d"]) == {3.0}
    assert set(r.loc[r["candidate"] == "sanders", "articles_7d"]) == {1.0}


def test_compare_flags_clear_and_unclear_differences() -> None:
    ac, arts = stand_in(3, 1)
    result = compare(daily(ac, arts), n_boot=500)
    whole = result[(result["phase"] == "Whole period") & (result["measure"] == "articles")].iloc[0]
    assert (whole["biden"], whole["sanders"], whole["difference"]) == (93, 31, 62)
    assert whole["clear"]
    # Equal coverage every day: the interval is exactly zero, so not a clear difference.
    tied = compare(daily(*stand_in(2, 2)), n_boot=200)
    assert not tied["clear"].any()
    assert set(tied["phase"]) == {"Whole period", *(p.name for p in PHASES)}


def test_short_phases_get_no_interval() -> None:
    ac, arts = stand_in(3, 1)
    result = compare(daily(ac, arts), n_boot=200).set_index("phase")
    before_iowa = result.loc["Before Iowa"]  # 2 days
    assert before_iowa["days"].iloc[0] == 2
    assert before_iowa["ci_low"].isna().all()
    assert not before_iowa["clear"].any()
