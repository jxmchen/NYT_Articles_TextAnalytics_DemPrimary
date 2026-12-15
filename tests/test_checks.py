import pandas as pd

from primary_coverage.checks import check_polls, check_results


def results_frame(sc_winner: str = "Joe Biden") -> pd.DataFrame:
    rows = [
        ("South Carolina", sc_winner, 262_336),
        ("New Hampshire", "Bernie Sanders", 24_944),
        ("California", "Bernie Sanders", 1_613_854),
    ] + [(f"State {i}", "Joe Biden", 1) for i in range(54)]
    return pd.DataFrame(
        [
            {"contest": c, "winner": w, "biden_votes": v, "biden_share": 0.5, "sanders_share": 0.3}
            for c, w, v in rows
        ]
    )


def test_results_check_passes_on_known_facts() -> None:
    assert check_results(results_frame()) == []


def test_results_check_catches_a_wrong_winner() -> None:
    problems = check_results(results_frame(sc_winner="Bernie Sanders"))
    assert problems == ["South Carolina: winner is Bernie Sanders, expected Joe Biden"]


def test_polls_check_catches_missing_candidate_and_bad_shares() -> None:
    df = pd.DataFrame({"candidate": ["biden"] * 600, "pct": [101.0] * 600, "state": ["Iowa"] * 600})
    problems = check_polls(df)
    assert "polls don't cover both candidates" in problems
    assert "poll shares outside 0-100" in problems
    assert "no national polls" in problems
