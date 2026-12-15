"""Find where each candidate is mentioned in an article's headline, abstract and lead paragraph.

The 2020 project counted the words "biden" and "sanders", which counts Hunter
Biden or Sarah Huckabee Sanders and misses "the former vice president". This
finder works in three layers:

1. **Names:** the candidate's name forms ("Joseph R. Biden Jr.", "Mr. Biden",
   "Biden") and descriptions used only for him in this race ("the former vice
   president", "the Vermont senator"). Matching is case-sensitive for names,
   so the common word "sanders" isn't a hit.
2. **Other people with the same surname:** known relatives and namesakes in
   2020 news (Hunter, Jill and Beau Biden; Sarah Huckabee, Jane and Symone
   Sanders, a Biden adviser), and courtesy titles that mean someone else
   ("Mrs. Biden", "Ms. Sanders").
3. **Named-entity recognition (prose only):** when spaCy marks a name in which
   an unknown first name comes right before the surname ("Deion Sanders"),
   it's someone else. Headlines are skipped here: NYT headlines are in Title
   Case, and the model reads "Biden Wins South Carolina" as one name.

Pronouns ("he") aren't resolved, so a candidate is only counted where he is
named or described. Accuracy is measured on a hand-checked sample (see
`validation.py`).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Doc

FIELDS = ("headline", "abstract", "lead_paragraph")


@dataclass(frozen=True)
class Rules:
    """How one candidate is named, described, and confused with others."""

    key: str
    #: Name patterns (case-sensitive), longest first.
    names: tuple[str, ...]
    #: Descriptions (case-insensitive) that, in this race, mean only this candidate.
    descriptions: tuple[str, ...]
    #: Capitalized words that may come right before the surname in his own name.
    own_name_words: frozenset[str]
    #: First names (or name parts) of other people with the same surname.
    others: tuple[str, ...]
    #: The surname, used to check what precedes a match.
    surname: str


_TITLES_FOR_OTHERS = ("Mrs.", "Ms.", "Miss", "Dr.")
_SHARED_OWN_WORDS = frozenset(
    {"Mr.", "Senator", "Sen.", "Vice", "President", "Former", "Candidate", "Democrat"}
)

RULES: tuple[Rules, ...] = (
    Rules(
        key="biden",
        names=(r"Joseph R\. Biden(?: Jr\.)?", r"Joseph Biden", r"Joe Biden", r"Biden"),
        descriptions=(r"former vice president",),
        own_name_words=_SHARED_OWN_WORDS | {"Joe", "Joseph", "R.", "Jr."},
        others=(
            "Hunter",
            "Beau",
            "Jill",
            "Ashley",
            "James",
            "Jim",
            "Valerie",
            "Frank",
            "Naomi",
            "Finnegan",
            "Hallie",
            "Kathleen",
            "Jean",
        ),
        surname="Biden",
    ),
    Rules(
        key="sanders",
        names=(r"Bernard Sanders", r"Bernie Sanders", r"Sanders"),
        descriptions=(r"Vermont senator", r"senator from Vermont"),
        own_name_words=_SHARED_OWN_WORDS | {"Bernie", "Bernard", "Vermont"},
        others=(
            "Sarah Huckabee",
            "Huckabee",
            "Sarah",
            "Jane O'Meara",
            "Jane",
            "Symone D.",
            "Symone",
            "Deion",
            "Barry",
            "Bernice",
            "Colonel",
            "Harland",
        ),
        surname="Sanders",
    ),
)
RULES_BY_KEY = {r.key: r for r in RULES}


@dataclass(frozen=True)
class Mention:
    candidate: str
    field: str
    start: int
    end: int
    text: str
    #: "name" or "description".
    kind: str
    sentence: str


def _is_other_person(rules: Rules, text: str, start: int) -> bool:
    before = text[:start]
    for other in rules.others:
        if re.search(rf"(?<![\w'’]){re.escape(other)}\s+$", before):
            return True
    return any(re.search(rf"{re.escape(t)}\s+$", before) for t in _TITLES_FOR_OTHERS)


def _ner_says_other(rules: Rules, doc: Doc | None, start: int) -> bool:
    """True if spaCy marks an entity where an unknown capitalized word precedes the surname."""
    if doc is None:
        return False
    span = doc.char_span(start, start + len(rules.surname), alignment_mode="expand")
    if span is None:
        return False
    token = span[0]
    if token.ent_iob_ != "I":
        return False  # the surname starts its entity: nothing precedes it
    i = token.i - 1
    while i >= 0 and doc[i].ent_iob_ in ("B", "I"):
        word = doc[i]
        if word.is_punct or word.lower_ in ("and", "or", "&"):
            return False
        if word.text[:1].isupper() and word.text not in rules.own_name_words and len(word.text) > 2:
            return True
        if doc[i].ent_iob_ == "B":
            break
        i -= 1
    return False


def _used_as_title(text: str, end: int) -> bool:
    """'former Vice President Al Gore' or '... Joseph R. Biden Jr.': the description is a title.

    Either it belongs to someone else, or the name that follows is matched on its own.
    """
    return re.match(r"\s+[A-Z]", text[end:]) is not None


def _sentence_of(text: str, doc: Doc | None, start: int) -> str:
    if doc is None:
        return text
    span = doc.char_span(start, start + 1, alignment_mode="expand")
    return span.sent.text if span is not None else text


def find_in_text(
    text: str, field: str, rules_list: Sequence[Rules] = RULES, doc: Doc | None = None
) -> list[Mention]:
    """All candidate mentions in one piece of text. `doc` is spaCy's parse (None for headlines)."""
    found: list[Mention] = []
    for rules in rules_list:
        taken: list[tuple[int, int]] = []
        for pattern in rules.names:
            for m in re.finditer(rf"(?<!\w){pattern}(?!\w)", text):
                s, e = m.span()
                if any(s < te and ts < e for ts, te in taken):
                    continue  # part of a longer name already matched
                surname_at = text.rfind(rules.surname, s, e)
                if _is_other_person(rules, text, s) or _ner_says_other(rules, doc, surname_at):
                    taken.append((s, e))  # the full other person's name blocks shorter matches
                    continue
                taken.append((s, e))
                found.append(
                    Mention(rules.key, field, s, e, m.group(), "name", _sentence_of(text, doc, s))
                )
        for pattern in rules.descriptions:
            for m in re.finditer(rf"(?<!\w){pattern}(?!\w)", text, flags=re.IGNORECASE):
                s, e = m.span()
                if _used_as_title(text, e):
                    continue
                found.append(
                    Mention(
                        rules.key, field, s, e, m.group(), "description", _sentence_of(text, doc, s)
                    )
                )
    return sorted(found, key=lambda x: (x.start, x.candidate))


@cache
def load_nlp() -> Language:
    import spacy  # slow import, only when needed

    return spacy.load("en_core_web_sm", disable=["lemmatizer"])


def _fields(row: pd.Series) -> Iterator[tuple[str, str]]:
    """The article's text fields, skipping empty ones and exact repeats (abstract == lead)."""
    seen: set[str] = set()
    for field in FIELDS:
        text = str(row[field] or "").strip()
        if text and text not in seen:
            seen.add(text)
            yield field, text


def find_mentions(articles: pd.DataFrame, nlp: Language | None = None) -> pd.DataFrame:
    """One row per mention: article, candidate, field, character span, kind and sentence."""
    nlp = nlp or load_nlp()
    items = [
        (row["article_id"], field, text)
        for _, row in articles.iterrows()
        for field, text in _fields(row)
    ]
    prose = [t for _, f, t in items if f != "headline"]
    docs: Iterator[Doc] = iter(nlp.pipe(prose, batch_size=256))
    rows = []
    for article_id, field, text in items:
        doc = next(docs) if field != "headline" else None
        for m in find_in_text(text, field, doc=doc):
            rows.append({"article_id": article_id, **m.__dict__})
    columns = ["article_id", "candidate", "field", "start", "end", "text", "kind", "sentence"]
    return pd.DataFrame(rows, columns=columns)


def summarize(
    articles: pd.DataFrame, mentions: pd.DataFrame, nyt_persons: dict[str, str]
) -> pd.DataFrame:
    """One row per article and candidate: mention counts, headline mention, and NYT tag.

    `nyt_persons` maps candidate key -> the NYT "persons" tag for him.
    """
    counts = (
        mentions.groupby(["article_id", "candidate"])
        .agg(
            mentions=("text", "size"),
            in_headline=("field", lambda f: bool((f == "headline").any())),
        )
        .reset_index()
    )
    frames = []
    for key, tag in nyt_persons.items():
        part = articles[["article_id", "published_date", "persons"]].copy()
        part["candidate"] = key
        part["tagged"] = part["persons"].map(lambda ps, t=tag: t in list(ps))
        frames.append(part.drop(columns="persons"))
    out = pd.concat(frames).merge(counts, on=["article_id", "candidate"], how="left")
    out["mentions"] = out["mentions"].fillna(0).astype(int)
    out["in_headline"] = out["in_headline"].astype("boolean").fillna(False).astype(bool)
    out["mentioned"] = out["mentions"] > 0
    return out.sort_values(["published_date", "article_id", "candidate"]).reset_index(drop=True)
