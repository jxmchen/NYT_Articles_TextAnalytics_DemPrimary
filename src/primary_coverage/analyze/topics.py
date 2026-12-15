"""Topics: what the coverage of each candidate was about.

The 2020 project ran LSA and LDA on word counts of headlines; the two methods
disagreed and the topics were hard to read. Here each article (headline plus
abstract or lead) becomes a sentence embedding, and BERTopic clusters the
embeddings and describes each cluster by its most distinctive words.

- **Documents:** articles that mention Biden or Sanders (from the mention finder).
- **Candidate names are stop words,** so topics describe *what* the coverage
  was about, not *who*. Which candidate a topic attaches to is the result.
- **Reproducible:** a pinned embedding model run on the CPU, fixed seeds, and
  cached embeddings. Clustering is re-run with other seeds and compared
  (adjusted Rand index) to show how stable the topics are.
- **Named by a person:** names are drafted from each topic's keywords and
  reviewed in labels/topic_names.csv.

Articles that fit no topic (HDBSCAN "outliers") are kept as their own group
rather than forced into one.

Needs the optional model packages: `uv sync --group models`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..config import CANDIDATES
from ..prepare.mentions import FIELDS

if TYPE_CHECKING:
    from bertopic import BERTopic

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
MAIN_SEED = 2020
STABILITY_SEEDS = (1, 2, 3, 4, 5)
OUTLIER = -1

#: Names removed before describing topics, so keywords say what, not who.
NAME_STOP_WORDS = (
    "biden",
    "joseph",
    "joe",
    "jr",
    "sanders",
    "bernie",
    "bernard",
    "mr",
    "ms",
    "mrs",
    "former",
    "vice",
    "president",
    "senator",
    "sen",
    "vermont",
    # BERTopic strips punctuation before describing topics: "Biden's" -> "bidens".
    "bidens",
    "sanderss",
    "bernies",
    "joes",
)


def documents(articles: pd.DataFrame, article_candidates: pd.DataFrame) -> pd.DataFrame:
    """Articles that mention either candidate: id, text, and a flag per candidate."""
    flags = (
        article_candidates.pivot_table(
            index="article_id", columns="candidate", values="mentioned", aggfunc="any"
        )
        .reindex(columns=[c.key for c in CANDIDATES])
        .fillna(False)
        .astype(bool)
    )
    flags = flags[flags.any(axis=1)]
    docs = articles.set_index("article_id").loc[flags.index]

    def text(row: pd.Series) -> str:
        parts: list[str] = []
        for f in FIELDS:
            t = str(row[f] or "").strip()
            if t and t not in parts:
                parts.append(t)
        return " ".join(parts)

    out = pd.DataFrame(
        {
            "article_id": flags.index,
            "published_date": docs["published_date"].to_numpy(),
            "text": [text(r) for _, r in docs.iterrows()],
        }
    )
    for c in CANDIDATES:
        out[c.key] = flags[c.key].to_numpy()
    return out.reset_index(drop=True)


def _texts_hash(texts: Sequence[str]) -> str:
    h = hashlib.sha256(f"{EMBEDDING_MODEL}@{EMBEDDING_REVISION}".encode())
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def embed(texts: Sequence[str], cache_dir: Path) -> np.ndarray:
    """Sentence embeddings, cached by model revision and exact texts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"embeddings-{_texts_hash(texts)}.npy"
    if path.exists():
        cached: np.ndarray = np.load(path)
        return cached
    from sentence_transformers import SentenceTransformer  # slow import, only when needed

    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")
    vectors = model.encode(
        list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    array = np.asarray(vectors, dtype=np.float32)
    np.save(path, array)
    return array


@dataclass(frozen=True)
class TopicSettings:
    min_cluster_size: int = 15
    n_neighbors: int = 15
    n_components: int = 5


def settings_for(n_docs: int) -> TopicSettings:
    """About 1% of documents per smallest topic, but at least 10."""
    return TopicSettings(min_cluster_size=max(10, n_docs // 100))


def fit(
    texts: Sequence[str], embeddings: np.ndarray, seed: int, settings: TopicSettings
) -> tuple[BERTopic, np.ndarray]:
    """Fits BERTopic on precomputed embeddings. Returns the model and each document's topic."""
    from bertopic import BERTopic  # slow imports, only when needed
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=settings.n_neighbors,
        n_components=settings.n_components,
        min_dist=0.0,
        metric="cosine",
        random_state=seed,
        n_jobs=1,  # single-threaded, so results repeat exactly
        compatibility_layout=True,  # the layout BERTopic was designed and tested with
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=settings.min_cluster_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    # BERTopic fits this on one combined document per topic, so min_df must stay 1:
    # a higher value would drop exactly the words unique to one topic.
    vectorizer = CountVectorizer(
        stop_words=sorted(ENGLISH_STOP_WORDS | set(NAME_STOP_WORDS)),
        ngram_range=(1, 2),
    )
    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(list(texts), embeddings)
    return model, np.asarray(topics)


def stability(
    texts: Sequence[str],
    embeddings: np.ndarray,
    main_topics: np.ndarray,
    settings: TopicSettings,
    seeds: Sequence[int] = STABILITY_SEEDS,
) -> pd.DataFrame:
    """Re-fits with other seeds; compares each with the main run (adjusted Rand index).

    ARI is 1 for identical groupings and about 0 for unrelated ones. Computed on
    documents placed in a topic by both runs; outlier shares are shown separately.
    """
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for seed in seeds:
        _, topics = fit(texts, embeddings, seed, settings)
        both = (topics != OUTLIER) & (main_topics != OUTLIER)
        rows.append(
            {
                "seed": seed,
                "topics": len(set(topics) - {OUTLIER}),
                "outlier_share": float((topics == OUTLIER).mean()),
                "ari_vs_main": float(adjusted_rand_score(main_topics[both], topics[both]))
                if both.sum() > 1
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def topic_info(model: Any, topics: np.ndarray, n_words: int = 8) -> pd.DataFrame:
    """Per topic: size, keywords, and a draft name from the top three keywords."""
    rows = []
    for topic in sorted(set(topics.tolist())):
        if topic == OUTLIER:
            words: list[str] = []
            draft = "(no clear topic)"
        else:
            words = [w for w, _ in (model.get_topic(topic) or [])][:n_words]
            draft = " / ".join(words[:3])
        rows.append(
            {
                "topic": topic,
                "size": int((topics == topic).sum()),
                "keywords": ", ".join(words),
                "draft_name": draft,
            }
        )
    return pd.DataFrame(rows)


def apply_names(info: pd.DataFrame, names_file: Path) -> pd.DataFrame:
    """Uses the reviewed name where one is filled in, else the draft.

    Reviewed names only apply if the keywords still match (the topics didn't change).
    """
    info = info.copy()
    info["name"] = info["draft_name"]
    info["reviewed"] = False
    if names_file.exists():
        reviewed = pd.read_csv(names_file, dtype={"topic": int}, keep_default_na=False)
        for _, r in reviewed.iterrows():
            match = (info["topic"] == r["topic"]) & (info["keywords"] == r["keywords"])
            if r.get("name", "").strip() and match.any():
                info.loc[match, "name"] = r["name"].strip()
                info.loc[match, "reviewed"] = True
    return info


def write_names_file(info: pd.DataFrame, names_file: Path) -> None:
    """Writes the naming sheet, keeping names already reviewed for unchanged topics."""
    named = apply_names(info, names_file)
    sheet = named[["topic", "size", "keywords", "draft_name"]].copy()
    sheet["name"] = np.where(named["reviewed"], named["name"], "")
    names_file.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(names_file, index=False)


def by_candidate(
    docs: pd.DataFrame,
    topics: np.ndarray,
    first: str = "biden",
    second: str = "sanders",
    n_boot: int = 4000,
    seed: int = MAIN_SEED,
) -> pd.DataFrame:
    """Per topic: the share of each candidate's articles in it, and the difference with 95% CI.

    Articles mentioning both candidates count for both. The bootstrap resamples articles.
    """
    a = docs[first].to_numpy(bool)
    b = docs[second].to_numpy(bool)
    labels = sorted(set(topics.tolist()))
    onehot = (topics[:, None] == np.array(labels)[None, :]).astype(float)

    def shares(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aa, bb, oh = a[idx], b[idx], onehot[idx]
        return (aa @ oh) / max(aa.sum(), 1), (bb @ oh) / max(bb.sum(), 1)

    share_a, share_b = shares(np.arange(len(docs)))
    rng = np.random.default_rng(seed)
    diffs = np.empty((n_boot, len(labels)))
    for i in range(n_boot):
        sa, sb = shares(rng.integers(0, len(docs), len(docs)))
        diffs[i] = sa - sb
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    out = pd.DataFrame(
        {
            "topic": labels,
            f"{first}_articles": (a[:, None] * onehot).sum(axis=0).astype(int),
            f"{second}_articles": (b[:, None] * onehot).sum(axis=0).astype(int),
            f"{first}_share": share_a,
            f"{second}_share": share_b,
            "difference": share_a - share_b,
            "ci_low": lo,
            "ci_high": hi,
        }
    )
    out["clear"] = (out["ci_low"] > 0) | (out["ci_high"] < 0)
    return out


def representative(docs: pd.DataFrame, model: Any, topics: np.ndarray, n: int = 5) -> pd.DataFrame:
    """A few typical articles per topic, to help a person name it (contains NYT text)."""
    rows = []
    for topic in sorted(set(topics.tolist()) - {OUTLIER}):
        texts = (model.get_representative_docs(topic) or [])[:n]
        for t in texts:
            rows.append({"topic": topic, "text": t})
    return pd.DataFrame(rows, columns=["topic", "text"])
