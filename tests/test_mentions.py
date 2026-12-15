from datetime import date

import pandas as pd
import pytest

from primary_coverage.prepare.mentions import find_in_text, find_mentions, load_nlp, summarize


def found(text: str, field: str = "lead_paragraph") -> list[tuple[str, str]]:
    doc = None if field == "headline" else load_nlp()(text)
    return [(m.candidate, m.text) for m in find_in_text(text, field, doc=doc)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Name forms, each counted once.
        ("Joseph R. Biden Jr. campaigned in Nevada.", [("biden", "Joseph R. Biden Jr.")]),
        ("Mr. Biden’s campaign raised money.", [("biden", "Biden")]),
        ("Senator Bernie Sanders of Vermont spoke.", [("sanders", "Bernie Sanders")]),
        ("The Biden-Sanders race tightened.", [("biden", "Biden"), ("sanders", "Sanders")]),
        # Descriptions.
        ("The former vice president trailed in Iowa.", [("biden", "former vice president")]),
        ("The Vermont senator drew a crowd.", [("sanders", "Vermont senator")]),
        # A description used as a title: the name is counted instead.
        ("Former Vice President Joseph R. Biden Jr. spoke.", [("biden", "Joseph R. Biden Jr.")]),
        # ...or it's someone else's title.
        ("Former Vice President Al Gore endorsed no one.", []),
        ("Vermont Senator Patrick Leahy voted.", []),
        # Other people with the same surname.
        ("Hunter Biden's business dealings came up again.", []),
        ("Jill Biden pushed a protester away.", []),
        ("Dr. Biden and Mrs. Biden are the same person.", []),
        ("Sarah Huckabee Sanders criticized the field.", []),
        ("Symone D. Sanders, a senior adviser, spoke.", []),
        ("Ms. Sanders, the campaign's spokeswoman, declined.", []),
        ("Deion Sanders was at the game.", []),
        # The word, not the name.
        ("The sanders and drills were on sale.", []),
        ("Bidenomics is not a word.", []),
        # Both candidates, and a namesake beside the candidate.
        (
            "Symone D. Sanders, an adviser to Mr. Biden, attacked Mr. Sanders.",
            [("biden", "Biden"), ("sanders", "Sanders")],
        ),
    ],
)
def test_prose(text: str, expected: list[tuple[str, str]]) -> None:
    assert found(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Biden Wins South Carolina, Reviving His Campaign", [("biden", "Biden")]),
        (
            "Sanders Leads Biden in Nevada as Warren Fades",
            [("sanders", "Sanders"), ("biden", "Biden")],
        ),
        ("Hunter Biden’s Ukraine Ties Return", []),
    ],
)
def test_headlines_without_ner(text: str, expected: list[tuple[str, str]]) -> None:
    assert found(text, "headline") == expected


def test_mentions_keep_their_sentence() -> None:
    text = "Voters lined up early. Mr. Sanders spoke last."
    (m,) = find_in_text(text, "abstract", doc=load_nlp()(text))
    assert m.sentence == "Mr. Sanders spoke last."
    assert text[m.start : m.end] == "Sanders"


def articles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "article_id": "a",
                "published_date": date(2020, 2, 3),
                "headline": "Biden and Sanders Clash",
                "abstract": "Mr. Sanders attacked.",
                "lead_paragraph": "Mr. Sanders attacked.",  # repeat of the abstract: skipped
                "persons": ["Sanders, Bernard"],
            },
            {
                "article_id": "b",
                "published_date": date(2020, 2, 4),
                "headline": "A Day in Iowa",
                "abstract": "",
                "lead_paragraph": "Hunter Biden was not there.",
                "persons": ["Biden, Joseph R Jr"],
            },
        ]
    )


def test_find_mentions_and_summarize() -> None:
    arts = articles()
    mentions = find_mentions(arts)
    assert mentions[["article_id", "candidate", "field"]].to_numpy().tolist() == [
        ["a", "biden", "headline"],
        ["a", "sanders", "headline"],
        ["a", "sanders", "abstract"],
    ]
    summary = summarize(
        arts, mentions, {"biden": "Biden, Joseph R Jr", "sanders": "Sanders, Bernard"}
    )
    rows = summary.set_index(["article_id", "candidate"])
    assert rows.loc[("a", "sanders"), "mentions"] == 2
    assert bool(rows.loc[("a", "sanders"), "in_headline"])
    assert bool(rows.loc[("a", "biden"), "mentioned"])
    assert not bool(rows.loc[("a", "biden"), "tagged"])
    # Tagged by the NYT but only his son is named in these fields.
    assert bool(rows.loc[("b", "biden"), "tagged"])
    assert not bool(rows.loc[("b", "biden"), "mentioned"])
