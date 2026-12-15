from datetime import date
from typing import Any

from primary_coverage.fetch.nyt import build_articles, months_in_period, parse_doc


def doc(uri: str, pub: str, **extra: Any) -> dict[str, Any]:
    return {
        "uri": uri,
        "pub_date": pub,
        "headline": {"main": f"  Headline {uri} "},
        "abstract": "Abstract.",
        "lead_paragraph": None,
        "section_name": "U.S.",
        "news_desk": "Politics",
        "document_type": "article",
        "type_of_material": "News",
        "word_count": 900,
        "web_url": f"https://www.nytimes.com/{uri}",
        "keywords": [
            {"name": "persons", "value": "Sanders, Bernard"},
            {"name": "Person", "value": "Biden, Joseph R Jr"},
            {"name": "subject", "value": "Presidential Election of 2020"},
            {"name": "glocations", "value": "Iowa"},
            {"name": "creative_works", "value": "ignored"},
            {"name": "persons", "value": ""},
        ],
        **extra,
    }


def test_parse_doc_normalizes_fields_and_keyword_types() -> None:
    r = parse_doc(doc("a1", "2020-02-10T12:00:00+0000"))
    assert r["headline"] == "Headline a1"
    assert r["lead_paragraph"] == ""
    assert r["persons"] == ["Sanders, Bernard", "Biden, Joseph R Jr"]
    assert r["subjects"] == ["Presidential Election of 2020"]
    assert r["locations"] == ["Iowa"]
    assert r["word_count"] == 900


def test_parse_doc_tolerates_missing_fields() -> None:
    r = parse_doc({"_id": "x"})
    assert r["article_id"] == "x"
    assert r["headline"] == ""
    assert r["word_count"] is None
    assert r["persons"] == []


def test_build_articles_uses_newsroom_dates_and_dedupes() -> None:
    payload = {
        "response": {
            "docs": [
                # 03:00 UTC on Feb 1 is still Jan 31 in New York: excluded.
                doc("early", "2020-02-01T03:00:00+0000"),
                doc("in", "2020-02-01T06:00:00+0000"),
                doc("in", "2020-02-01T06:00:00+0000"),
                # 03:00 UTC on Mar 3 is Mar 2 in New York: included.
                doc("late", "2020-03-03T03:00:00+0000"),
                doc("after", "2020-03-03T06:00:00+0000"),
                doc("", "2020-02-05T06:00:00+0000"),
            ]
        }
    }
    df = build_articles([payload], date(2020, 2, 1), date(2020, 3, 2))
    assert df["article_id"].tolist() == ["in", "late"]
    assert df["published_date"].tolist() == [date(2020, 2, 1), date(2020, 3, 2)]


def test_months_in_period_spans_year_end() -> None:
    assert months_in_period(date(2019, 12, 5), date(2020, 2, 1)) == [
        (2019, 12),
        (2020, 1),
        (2020, 2),
    ]
