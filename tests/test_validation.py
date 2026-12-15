import math

import pandas as pd
import pytest

from primary_coverage.prepare.validation import cue_pairs, draw_sample, score, wilson


def test_wilson_interval() -> None:
    lo, hi = wilson(45, 50)
    assert lo == pytest.approx(0.786, abs=0.001)
    assert hi == pytest.approx(0.957, abs=0.001)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_cue_pairs_keep_only_articles_that_could_mention_him() -> None:
    articles = pd.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "headline": ["BIDEN SPEAKS", "Weather", "Weather"],
            "abstract": ["", "", "The former vice president rested."],
            "lead_paragraph": ["", "", ""],
        }
    )
    summary = pd.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "candidate": ["biden"] * 3,
            "tagged": [False, False, False],
            "mentioned": [False, False, True],
        }
    )
    assert cue_pairs(articles, summary)["article_id"].tolist() == ["a", "c"]


def pairs(n_flagged: int, n_unflagged: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": [f"x{i}" for i in range(n_flagged + n_unflagged)],
            "candidate": "biden",
            "mentioned": [True] * n_flagged + [False] * n_unflagged,
        }
    )


def test_draw_sample_is_balanced_by_candidate_and_reproducible() -> None:
    population = pd.concat([pairs(500, 80), pairs(300, 60).assign(candidate="sanders")])
    a = draw_sample(population)
    b = draw_sample(population)
    assert a.equals(b)
    counts = a.groupby(["candidate", "mentioned"]).size()
    assert counts.tolist() == [25, 25, 25, 25]


def test_draw_sample_takes_everything_from_a_small_stratum() -> None:
    assert len(draw_sample(pairs(500, 7), per_stratum=50)) == 57


def test_score_weights_recall_by_stratum_size() -> None:
    # Population: 900 flagged, 100 not. Sample: 10 flagged (9 right), 10 not (2 actually mentions).
    sheet = pd.DataFrame(
        {
            "candidate": "biden",
            "finder_found": ["Biden"] * 10 + [""] * 10,
            "refers_to_candidate": ["yes"] * 9 + ["no"] + ["y"] * 2 + ["n"] * 8,
        }
    )
    row = score(sheet, pairs(900, 100)).set_index("candidate").loc["biden"].to_dict()
    assert row["precision"] == pytest.approx(0.9)
    # Estimated true positives 810; estimated misses 100 * 0.2 = 20.
    assert row["recall"] == pytest.approx(810 / 830)
    assert row["false_positives"] == 1
    assert row["misses"] == 2
    assert row["recall_low"] <= row["recall"] <= row["recall_high"] <= 1


def test_score_refuses_unlabeled_rows() -> None:
    sheet = pd.DataFrame(
        {"candidate": ["biden"], "finder_found": ["Biden"], "refers_to_candidate": [""]}
    )
    with pytest.raises(ValueError, match="yes or no"):
        score(sheet, pairs(1, 1))
