from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from primary_coverage.analyze import outcomes as o


def poll_rows(
    poll_id: int,
    pollster: str,
    state: str,
    end: date,
    biden: float,
    sanders: float,
    population: str = "lv",
    question: int = 1,
) -> list[dict[str, object]]:
    return [
        {
            "poll_id": poll_id,
            "question_id": question,
            "pollster": pollster,
            "state": state,
            "end_date": end,
            "population": population,
            "candidate": c,
            "pct": v,
            "sample_size": 500,
        }
        for c, v in (("biden", biden), ("sanders", sanders))
    ]


def test_one_row_per_poll_prefers_likely_voters_and_averages_questions() -> None:
    rows = (
        poll_rows(1, "A", "Iowa", date(2020, 2, 1), 20, 30, "lv", 1)
        + poll_rows(1, "A", "Iowa", date(2020, 2, 1), 22, 28, "lv", 2)
        + poll_rows(1, "A", "Iowa", date(2020, 2, 1), 40, 10, "rv", 3)
    )
    out = o.one_row_per_poll(pd.DataFrame(rows)).set_index("candidate")
    assert out.loc["biden", "pct"] == 21
    assert out.loc["sanders", "pct"] == 29


def test_daily_average_counts_each_pollster_once_in_window() -> None:
    rows = []
    # A tracker polls daily (Biden +10); another pollster once (Biden -10).
    for i in range(10):
        rows += poll_rows(
            100 + i, "Tracker", "National", date(2020, 2, 1) + timedelta(days=i), 30, 20
        )
    rows += poll_rows(1, "Other", "National", date(2020, 2, 5), 20, 30)
    avg = o.daily_average(pd.DataFrame(rows), start=date(2020, 2, 10), end=date(2020, 2, 10))
    row = avg.iloc[0]
    assert row["polls"] == 11  # all of Feb 1-10 is inside the 14-day window
    assert row["pollsters"] == 2
    assert row["margin_poll"] == pytest.approx(0)  # +10 and -10, one vote each


def results_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "contest": ["South Carolina", "Texas", "Utah", "Iowa"],
            "date": [date(2020, 2, 29), date(2020, 3, 3), date(2020, 3, 3), date(2020, 2, 3)],
            "biden_share": [0.49, 0.35, 0.18, 0.14],
            "sanders_share": [0.20, 0.30, 0.36, 0.26],
            "winner": ["Joe Biden", "Joe Biden", "Bernie Sanders", "Bernie Sanders"],
        }
    )


def test_polling_error_uses_only_polls_before_the_contest() -> None:
    rows = (
        poll_rows(1, "A", "Texas", date(2020, 2, 25), 25, 30)
        + poll_rows(2, "B", "Texas", date(2020, 3, 1), 27, 29)
        + poll_rows(3, "C", "Texas", date(2020, 3, 3), 99, 0)  # election day: excluded
        + poll_rows(4, "D", "Texas", date(2020, 1, 1), 99, 0)  # too old: excluded
        + poll_rows(5, "A", "Utah", date(2020, 3, 1), 15, 35)  # only one pollster: skipped
    )
    errors = o.polling_error(pd.DataFrame(rows), results_frame()).set_index("contest")
    assert list(errors.index) == ["Texas"]
    assert errors.loc["Texas", "poll_margin"] == pytest.approx(-3.5)
    assert errors.loc["Texas", "actual_margin"] == pytest.approx(5.0)
    assert errors.loc["Texas", "error"] == pytest.approx(8.5)
    assert errors.loc["Texas", "group"] == "Super Tuesday"


def test_summarize_error_groups_and_interval() -> None:
    errors = pd.DataFrame(
        {
            "group": ["Early contests"] * 2 + ["Super Tuesday"] * 3,
            "error": [-2.0, 2.0, 10.0, 12.0, 14.0],
        }
    )
    s = o.summarize_error(errors, n_boot=500).set_index("group")
    st = s.loc["Super Tuesday"].to_dict()
    assert st["mean_error"] == pytest.approx(12)
    assert st["underestimated_biden"] == 3
    assert st["ci_low"] >= 10
    assert s.loc["All"].to_dict()["contests"] == 5


def attention_frame(biden: list[int], sanders: list[int]) -> pd.DataFrame:
    days = [date(2020, 2, 1) + timedelta(days=i) for i in range(len(biden))]
    return pd.DataFrame(
        [{"day": d, "candidate": "biden", "articles": b} for d, b in zip(days, biden, strict=True)]
        + [
            {"day": d, "candidate": "sanders", "articles": s}
            for d, s in zip(days, sanders, strict=True)
        ]
    )


def test_coverage_share_handles_days_without_coverage() -> None:
    cov = o.coverage_share(attention_frame([3, 0, 1], [1, 0, 3]))
    assert cov["biden_coverage_share"].iloc[0] == pytest.approx(0.75)
    assert np.isnan(cov["biden_coverage_share"].iloc[1])
    assert cov["biden_coverage_share_7d"].iloc[1] == pytest.approx(0.5)


def test_lead_lag_finds_a_planted_lead() -> None:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 40))
    y = np.r_[np.zeros(2), x[:-2]] + rng.normal(0, 0.1, 40)  # y follows x by 2 days
    table = pd.DataFrame({"biden_coverage_share_7d": x, "biden_poll_share": y})
    ll = o.lead_lag(table, n_boot=300).set_index("lag")
    assert ll["r"].idxmax() == 2
    assert ll.loc[2].to_dict()["ci_low"] > 0.5
    assert abs(ll.loc[0].to_dict()["r"]) < 0.5


def test_around_contests() -> None:
    biden = [1] * 28 + [5, 5, 5]  # Feb 1..Mar 2; South Carolina is Feb 29 (index 28)
    sanders = [1] * 31
    out = o.around_contests(attention_frame(biden, sanders), results_frame()).set_index("contest")
    sc = out.loc["South Carolina"]
    assert sc["share_before"] == pytest.approx(0.5)
    assert sc["share_after"] == pytest.approx(5 / 6)  # Mar 1 and 2 (data ends Mar 2)
    assert sc["biden_margin"] == pytest.approx(29)
    assert (sc["days_before"], sc["days_after"]) == (3, 2)
    assert "Texas" not in out.index


def test_fundraising_by_month() -> None:
    reports = pd.DataFrame(
        {
            "candidate": ["biden", "sanders", "biden", "sanders", "biden"],
            "report_type": ["M3", "M3", "M4", "M4", "Q1"],
            "period_start": [date(2020, 2, 1)] * 2 + [date(2020, 3, 1)] * 2 + [date(2019, 1, 1)],
            "period_end": [date(2020, 2, 29)] * 2 + [date(2020, 3, 31)] * 2 + [date(2019, 3, 31)],
            "individual_total": [18.0, 47.0, 46.0, 32.0, 1.0],
        }
    )
    out = o.fundraising_by_month(reports)
    assert out["month"].tolist() == ["February 2020", "March 2020"]
    assert out["biden_share"].round(3).tolist() == [round(18 / 65, 3), round(46 / 78, 3)]
