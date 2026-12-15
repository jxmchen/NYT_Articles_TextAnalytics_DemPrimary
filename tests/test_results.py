from datetime import date

import pytest

from primary_coverage.fetch.results import parse_results

# A trimmed copy of the Wikipedia summary table's layout (same headings and cell formats).
HTML = """
<table class="wikitable"><tbody>
<tr><th colspan="2">Candidates</th><th>Joe Biden</th><th>Bernie Sanders</th><th>Michael Bloomberg</th>
<th>Other</th><th>Pledged delegates Total votes</th></tr>
<tr><td colspan="2">Popular votes</td><td>19,080,074 51.7%</td><td>9,680,121 26.2%</td>
<td>2,552,320 6.9%</td><td></td><td></td></tr>
<tr><td>Feb 3</td><td>Iowa[B] caucuses</td><td>14% 14 delegates 340 SDE 23,605 votes</td>
<td>26% 9 delegates 562 SDE 45,652 votes</td><td>0% 0 delegates 0 SDE 16 votes</td>
<td>1.9% 0 delegates 26 SDE 3,380 votes[b]</td><td>41 2,151 SDE 172,300 votes</td></tr>
<tr><td>Feb 29</td><td>South Carolina</td><td>49% 39 delegates 262,336 votes</td>
<td>20% 15 delegates 106,605 votes</td><td></td><td>0.5% 0 delegates 3,132 votes[e]</td>
<td>54 539,263 votes</td></tr>
<tr><td>Date</td><td>State/Territory</td><td>Biden</td><td></td><td></td><td></td><td></td></tr>
<tr><td>Mar 3</td><td>American Samoa caucus</td><td>9% 0 delegates 31 votes</td>
<td>11% 0 delegates 37 votes</td><td>50% 4 delegates 175 votes</td><td>1 vote</td><td>6 351 votes</td></tr>
<tr><td>Withdrawal date</td><td>Withdrawal date</td><td></td><td></td><td></td><td></td><td></td></tr>
</tbody></table>
"""


def test_parses_contest_rows_only() -> None:
    df = parse_results(HTML)
    assert df["contest"].tolist() == ["Iowa", "South Carolina", "American Samoa"]
    assert df["kind"].tolist() == ["caucus", "primary", "caucus"]
    assert df["date"].tolist() == [date(2020, 2, 3), date(2020, 2, 29), date(2020, 3, 3)]


def test_votes_delegates_shares_and_winner() -> None:
    sc = parse_results(HTML).set_index("contest").loc["South Carolina"]
    assert sc["biden_votes"] == 262_336
    assert sc["biden_delegates"] == 39
    assert sc["sanders_votes"] == 106_605
    assert sc["total_votes"] == 539_263
    assert sc["total_delegates"] == 54
    assert sc["biden_share"] == pytest.approx(262_336 / 539_263)
    assert sc["winner"] == "Joe Biden"


def test_winner_can_be_another_candidate_and_ignores_other() -> None:
    df = parse_results(HTML).set_index("contest")
    assert df.loc["American Samoa", "winner"] == "Michael Bloomberg"
    # Iowa: "SDE" numbers must not be read as votes or delegates.
    assert df.loc["Iowa", "sanders_votes"] == 45_652
    assert df.loc["Iowa", "sanders_delegates"] == 9


def test_missing_table_is_an_error() -> None:
    with pytest.raises(ValueError, match="summary table"):
        parse_results("<table><tr><th>Nothing</th></tr><tr><td>here</td></tr></table>")
