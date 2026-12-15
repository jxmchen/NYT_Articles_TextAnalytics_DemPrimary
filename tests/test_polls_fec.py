import json
from datetime import date
from pathlib import Path

from primary_coverage.fetch.fec import build_by_state, build_reports
from primary_coverage.fetch.polls import build_polls

POLLS_CSV = """poll_id,question_id,pollster,fte_grade,state,start_date,end_date,sample_size,population,cycle,party,candidate_name,pct
1,10,YouGov,B+,,2/20/20,2/24/20,1000,lv,2020,DEM,Joe Biden,20
1,10,YouGov,B+,,2/20/20,2/24/20,1000,lv,2020,DEM,Bernard Sanders,28
1,10,YouGov,B+,,2/20/20,2/24/20,1000,lv,2020,DEM,Elizabeth Warren,15
2,20,Emerson,A-,Iowa,1/28/20,1/31/20,,lv,2020,DEM,Joe Biden,
3,30,Old,B,Iowa,12/1/19,12/5/19,500,lv,2020,DEM,Joe Biden,25
4,40,After,B,Texas,3/2/20,3/3/20,500,lv,2020,DEM,Joe Biden,30
5,50,Rep,B,,2/1/20,2/2/20,500,lv,2020,REP,Joe Biden,1
"""


def test_build_polls_filters_and_labels(tmp_path: Path) -> None:
    path = tmp_path / "polls.csv"
    path.write_text(POLLS_CSV)
    df = build_polls(path)
    assert sorted(df["candidate"]) == ["biden", "sanders"]
    assert set(df["state"]) == {"National"}
    assert df["end_date"].tolist() == [date(2020, 2, 24)] * 2
    assert df["sample_size"].tolist() == [1000, 1000]


def write_pages(folder: Path, pages: list[list[dict[str, object]]]) -> list[Path]:
    folder.mkdir(parents=True)
    paths = []
    for i, results in enumerate(pages, 1):
        p = folder / f"page-{i:02d}.json"
        p.write_text(json.dumps({"pagination": {"pages": len(pages)}, "results": results}))
        paths.append(p)
    return paths


def test_build_by_state_combines_pages_and_skips_blank_states(tmp_path: Path) -> None:
    paths = write_pages(
        tmp_path / "s",
        [
            [{"state": "VT", "state_full": "Vermont", "total": 10.5, "count": 2}],
            [{"state": "", "total": 99, "count": 1}, {"state": "CA", "total": 3, "count": 1}],
        ],
    )
    df = build_by_state({"sanders": paths})
    assert df["state"].tolist() == ["CA", "VT"]
    assert df["itemized_total"].sum() == 13.5


def test_build_reports_keeps_only_latest_amendment(tmp_path: Path) -> None:
    base = {
        "report_type": "M3",
        "coverage_start_date": "2020-02-01T00:00:00",
        "coverage_end_date": "2020-02-29T00:00:00",
        "individual_itemized_contributions_period": 1,
        "total_receipts_period": 5,
    }
    paths = write_pages(
        tmp_path / "r",
        [
            [
                {**base, "most_recent": False, "total_individual_contributions_period": 100},
                {**base, "most_recent": True, "total_individual_contributions_period": 120},
            ]
        ],
    )
    df = build_reports({"biden": paths})
    assert len(df) == 1
    assert df.loc[0, "individual_total"] == 120
    assert df.loc[0, "period_end"] == date(2020, 2, 29)
