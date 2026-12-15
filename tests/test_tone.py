from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from primary_coverage.analyze import tone as t
from primary_coverage.analyze.attention import phase_of


def test_units_one_per_sentence_and_target() -> None:
    mentions = pd.DataFrame(
        {
            "article_id": ["a", "a", "a", "a"],
            "field": ["abstract"] * 4,
            "sentence": ["Mr. Biden beat Mr. Sanders."] * 2 + ["Mr. Biden won.", "Mr. Biden won."],
            "candidate": ["biden", "sanders", "biden", "biden"],
        }
    )
    arts = pd.DataFrame({"article_id": ["a"], "published_date": [date(2020, 2, 29)]})
    u = t.units(mentions, arts)
    assert len(u) == 3
    assert set(u["phase"]) == {"South Carolina to Super Tuesday"}
    assert t.unit_id("a", "abstract", "Mr. Biden won.", "biden") in set(u["unit_id"])
    # Stable across runs: ids are a hash of content, not row order.
    assert t.unit_id("a", "f", "s", "biden") == t.unit_id("a", "f", "s", "biden")
    assert t.unit_id("a", "f", "s", "biden") != t.unit_id("a", "f", "s", "sanders")


def test_label_sheet_is_balanced_and_shows_no_model_output(tmp_path: Path) -> None:
    u = pd.DataFrame(
        {
            "unit_id": [f"u{i}" for i in range(300)],
            "candidate": ["biden"] * 200 + ["sanders"] * 100,
            "sentence": [f"Sentence {i}." for i in range(300)],
        }
    )
    sample = t.draw_label_sample(u, per_candidate=80)
    assert sample["candidate"].value_counts().to_dict() == {"biden": 80, "sanders": 80}
    sheet = pd.read_csv(t.write_label_sheet(sample, tmp_path / "s.csv"), keep_default_na=False)
    assert list(sheet.columns) == t.SHEET_COLUMNS
    assert set(sheet["target"]) == {"Joe Biden", "Bernie Sanders"}
    assert (sheet["label"] == "").all()


def test_clean_labels_accepts_short_forms_and_refuses_blanks() -> None:
    assert t.clean_labels(pd.Series([" Positive", "neg", "0"])).tolist() == [
        "positive",
        "negative",
        "neutral",
    ]
    with pytest.raises(ValueError, match="blank or unclear"):
        t.clean_labels(pd.Series(["positive", ""]))


def test_kappa_matches_known_values() -> None:
    a = ["positive", "neutral", "negative", "neutral"] * 5
    assert t.kappa(a, a) == pytest.approx(1.0)
    # Classic example: 2x2 agreement table [[20, 5], [10, 15]] -> kappa 0.4.
    h = ["positive"] * 25 + ["negative"] * 25
    m = ["positive"] * 20 + ["negative"] * 5 + ["positive"] * 10 + ["negative"] * 15
    assert t.kappa(h, m) == pytest.approx(0.4)
    # With only two categories used, the end-to-end weight is 1, so weighted kappa is the same.
    assert t.kappa(h, m, weighted=True) == pytest.approx(0.4)
    # Weighted kappa forgives near misses (neutral vs positive) more than far ones.
    near = t.kappa(
        ["positive", "negative", "neutral"] * 10,
        ["neutral", "negative", "neutral"] * 10,
        weighted=True,
    )
    far = t.kappa(
        ["positive", "negative", "neutral"] * 10,
        ["negative", "negative", "neutral"] * 10,
        weighted=True,
    )
    assert near > far


def test_verdict_thresholds() -> None:
    assert t.verdict(0.65).startswith("good")
    assert t.verdict(0.5).startswith("moderate")
    assert t.verdict(0.39).startswith("unreliable")
    assert t.verdict(float("nan")).startswith("unreliable")


def test_nli_rule() -> None:
    fav = np.array([0.9, 0.2, 0.6, 0.4, 0.7])
    unfav = np.array([0.1, 0.8, 0.7, 0.3, 0.7])
    labels = np.array(t.LABELS)[t.nli_to_probs(fav, unfav).argmax(axis=1)]
    # Both high and tied -> negative wins ties; both low -> neutral.
    assert labels.tolist() == ["positive", "negative", "negative", "neutral", "negative"]
    assert np.allclose(t.nli_to_probs(fav, unfav).sum(axis=1), 1)


class FakeScorer:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def cache_key(self) -> str:
        return "fake-v1"

    def score(self, sentences: Sequence[str], targets: Sequence[str]) -> np.ndarray:
        self.calls += 1
        out = []
        for s in sentences:
            if "won" in s:
                out.append([0.1, 0.1, 0.8])
            elif "lost" in s:
                out.append([0.8, 0.1, 0.1])
            else:
                out.append([0.1, 0.8, 0.1])
        return np.array(out)


def test_score_units_caches_and_only_scores_new_units(tmp_path: Path) -> None:
    u = pd.DataFrame(
        {"unit_id": ["1", "2"], "sentence": ["He won.", "He lost."], "candidate": ["biden"] * 2}
    )
    scorer = FakeScorer()
    first = t.score_units(u, scorer, tmp_path)
    assert first["label"].tolist() == ["positive", "negative"]
    t.score_units(u, scorer, tmp_path)
    assert scorer.calls == 1
    more = pd.concat(
        [u, pd.DataFrame({"unit_id": ["3"], "sentence": ["He spoke."], "candidate": ["sanders"]})]
    )
    assert t.score_units(more, scorer, tmp_path)["label"].tolist() == [
        "positive",
        "negative",
        "neutral",
    ]
    assert scorer.calls == 2


def test_agreement_and_confusion() -> None:
    human = pd.DataFrame(
        {
            "unit_id": [str(i) for i in range(40)],
            "candidate": ["biden", "sanders"] * 20,
            "label": ["positive", "negative", "neutral", "neutral"] * 10,
        }
    )
    # Rows 0, 10, 20, 30 become neutral; 10 and 30 already were, so 2 real changes.
    model = human.assign(label=human["label"].where(human.index % 10 != 0, "neutral"))
    row = t.agreement(human, model, n_boot=200).set_index("candidate").loc["all"].to_dict()
    assert row["units"] == 40
    assert row["accuracy"] == pytest.approx(38 / 40)
    assert row["kappa_low"] <= row["kappa"] <= row["kappa_high"]
    matrix = t.confusion(human, model)
    assert int(matrix.to_numpy().sum()) == 40
    assert matrix.to_numpy()[2, 1] == 2  # human positive, model neutral


def test_by_phase_and_human_estimate() -> None:
    rows = []
    day = date(2020, 2, 1)
    while day <= date(2020, 3, 2):
        rows += [
            {"published_date": day, "candidate": "biden", "label": "positive"},
            {"published_date": day, "candidate": "biden", "label": "neutral"},
            {"published_date": day, "candidate": "sanders", "label": "negative"},
            {"published_date": day, "candidate": "sanders", "label": "neutral"},
        ]
        day += timedelta(days=1)
    scored = pd.DataFrame(rows)
    scored["phase"] = [phase_of(d) for d in scored["published_date"]]
    result = t.by_phase(scored, n_boot=200).set_index("phase")
    whole = result.loc["Whole period"].to_dict()
    assert whole["biden_net_tone"] == pytest.approx(0.5)
    assert whole["sanders_net_tone"] == pytest.approx(-0.5)
    assert whole["difference"] == pytest.approx(1.0)
    assert whole["clear"]
    est = t.human_estimate(scored, n_boot=200).set_index("candidate")
    assert est.loc["biden", "net_tone"] == pytest.approx(0.5)
    assert est.loc["sanders", "share_negative"] == pytest.approx(0.5)
