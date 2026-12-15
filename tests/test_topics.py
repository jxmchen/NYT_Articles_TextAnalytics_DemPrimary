from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from primary_coverage.analyze import topics as t


def test_documents_keep_articles_mentioning_either_candidate() -> None:
    articles = pd.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "published_date": [date(2020, 2, 1)] * 3,
            "headline": ["H a", "H b", "H c"],
            "abstract": ["Same.", "", ""],
            "lead_paragraph": ["Same.", "Lead b.", ""],
        }
    )
    ac = pd.DataFrame(
        {
            "article_id": ["a", "a", "b", "b", "c", "c"],
            "candidate": ["biden", "sanders"] * 3,
            "mentioned": [True, True, False, True, False, False],
        }
    )
    docs = t.documents(articles, ac)
    assert docs["article_id"].tolist() == ["a", "b"]
    assert docs["text"].tolist() == ["H a Same.", "H b Lead b."]
    assert docs["biden"].tolist() == [True, False]
    assert docs["sanders"].tolist() == [True, True]


def test_by_candidate_shares_and_intervals() -> None:
    # 100 Biden-only articles: 80 in topic 0. 100 Sanders-only: 20 in topic 0.
    docs = pd.DataFrame(
        {"biden": [True] * 100 + [False] * 100, "sanders": [False] * 100 + [True] * 100}
    )
    topics = np.array([0] * 80 + [1] * 20 + [0] * 20 + [1] * 80)
    row = t.by_candidate(docs, topics, n_boot=500).set_index("topic").loc[0].to_dict()
    assert row["biden_share"] == pytest.approx(0.8)
    assert row["sanders_share"] == pytest.approx(0.2)
    assert row["difference"] == pytest.approx(0.6)
    assert row["ci_low"] > 0.4
    assert row["clear"]
    assert row["biden_articles"] == 80


def test_reviewed_names_apply_only_to_unchanged_topics(tmp_path: Path) -> None:
    info = pd.DataFrame(
        {
            "topic": [-1, 0, 1],
            "size": [5, 50, 40],
            "keywords": ["", "health, care, plan", "iowa, app, caucus"],
            "draft_name": ["(no clear topic)", "health / care / plan", "iowa / app / caucus"],
        }
    )
    names = tmp_path / "topic_names.csv"
    t.write_names_file(info, names)
    sheet = pd.read_csv(names, keep_default_na=False)
    sheet.loc[sheet["topic"] == 0, "name"] = "Health care"
    sheet.loc[sheet["topic"] == 1, "name"] = "Iowa count"
    sheet.loc[sheet["topic"] == 1, "keywords"] = "something, else"  # stale: topic changed
    sheet.to_csv(names, index=False)
    named = t.apply_names(info, names).set_index("topic")
    assert named.loc[0, "name"] == "Health care"
    assert bool(named.loc[0, "reviewed"])
    assert named.loc[1, "name"] == "iowa / app / caucus"
    assert not bool(named.loc[1, "reviewed"])
    # Rewriting the sheet keeps the reviewed name.
    t.write_names_file(info, names)
    assert (
        pd.read_csv(names, keep_default_na=False).set_index("topic").loc[0, "name"] == "Health care"
    )


def clustered(n_per: int = 60, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """Three well-separated groups of documents with matching vocabularies."""
    rng = np.random.default_rng(seed)
    vocab = [
        ["health", "care", "medicare", "insurance", "plan"],
        ["iowa", "caucus", "app", "count", "results"],
        ["debate", "stage", "attack", "moderators", "night"],
    ]
    texts, vecs = [], []
    for k, words in enumerate(vocab):
        center = np.zeros(32)
        center[k * 8] = 10
        for _ in range(n_per):
            texts.append("Mr. Biden’s and Mr. Sanders's " + " ".join(rng.choice(words, 6)))
            vecs.append(center + rng.normal(0, 0.3, 32))
    v = np.array(vecs, dtype=np.float32)
    return texts, v / np.linalg.norm(v, axis=1, keepdims=True)


def test_fit_finds_planted_topics_and_is_stable() -> None:
    pytest.importorskip("bertopic")
    texts, emb = clustered()
    settings = t.TopicSettings(min_cluster_size=10)
    model, topics = t.fit(texts, emb, seed=t.MAIN_SEED, settings=settings)
    assert len(set(topics) - {t.OUTLIER}) == 3
    info = t.topic_info(model, topics)
    words = " ".join(info["keywords"])
    assert "medicare" in words and "caucus" in words
    # Candidate names never become keywords.
    assert "biden" not in words and "sanders" not in words
    # Same seed, same result.
    _, again = t.fit(texts, emb, seed=t.MAIN_SEED, settings=settings)
    assert (again == topics).all()
    stab = t.stability(texts, emb, topics, settings, seeds=(1, 2))
    assert (stab["ari_vs_main"] > 0.95).all()
