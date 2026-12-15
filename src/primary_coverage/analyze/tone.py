"""Tone toward each candidate, per sentence, following docs/tone_codebook.md.

The 2020 project scored whole articles with TextBlob, a general-purpose word
list: it measured an article's mood, not its tone toward a candidate, and was
never checked against a person's judgment. Here:

- **The unit** is one sentence and one target candidate (a sentence naming
  both is scored twice).
- **Two local open-source models** label every unit, and the one that agrees
  better with hand labels is used:
  - *NLI:* DeBERTa-v3-large zero-shot rates two statements about the sentence,
    "This presents {name} favorably" and "...unfavorably"; a fixed rule turns
    the two probabilities into a label.
  - *LLM:* Qwen3-4B-Instruct reads a condensed codebook and the sentence; the
    probabilities of its answers "positive", "neutral" and "negative" are read
    directly (no text generation).
- **Agreement** with about 200 hand labels is measured with Cohen's kappa;
  thresholds are fixed in the codebook before any results.

Both models are pinned to exact revisions and their outputs are cached, so the
published numbers reproduce exactly. Needs `uv sync --group models`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ..config import CANDIDATES
from .attention import MIN_DAYS_FOR_CI, PHASES, phase_of

LABELS = ("negative", "neutral", "positive")  # ordered, for weighted kappa
NAMES = {c.key: c.name for c in CANDIDATES}

# --- Units ---------------------------------------------------------------------------------


def unit_id(article_id: str, field: str, sentence: str, candidate: str) -> str:
    key = "\x1f".join((article_id, field, sentence, candidate))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def units(mentions: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """One row per (sentence, target candidate) with a mention."""
    u = mentions.drop_duplicates(["article_id", "field", "sentence", "candidate"])[
        ["article_id", "field", "sentence", "candidate"]
    ].copy()
    u["unit_id"] = [
        unit_id(a, f, s, c)
        for a, f, s, c in u[["article_id", "field", "sentence", "candidate"]].itertuples(
            index=False
        )
    ]
    u = u.merge(articles[["article_id", "published_date"]], on="article_id", how="left")
    u["phase"] = u["published_date"].map(phase_of)
    cols = ["unit_id", "article_id", "published_date", "phase", "field", "candidate", "sentence"]
    return u[cols].sort_values(["published_date", "unit_id"]).reset_index(drop=True)


# --- Hand labels ---------------------------------------------------------------------------

SHEET_COLUMNS = ["sample_id", "unit_id", "target", "sentence", "label", "note"]


def draw_label_sample(u: pd.DataFrame, per_candidate: int = 100, seed: int = 2020) -> pd.DataFrame:
    """A random sample of units, the same number for each candidate, in random order."""
    parts = []
    for _, part in u.groupby("candidate", sort=True):
        parts.append(part.sample(n=min(per_candidate, len(part)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def write_label_sheet(sample: pd.DataFrame, path: Path) -> Path:
    """The sheet the labeler fills in. It shows no model output."""
    sheet = pd.DataFrame(
        {
            "sample_id": range(1, len(sample) + 1),
            "unit_id": sample["unit_id"],
            "target": sample["candidate"].map(NAMES),
            "sentence": sample["sentence"],
            "label": "",
            "note": "",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet[SHEET_COLUMNS].to_csv(path, index=False)
    return path


def draw_recheck(labeled: pd.DataFrame, n: int = 30, seed: int = 7) -> pd.DataFrame:
    """Units to label a second time, a day or more later, for self-agreement."""
    return labeled.sample(n=min(n, len(labeled)), random_state=seed).reset_index(drop=True)


_ALIASES = {
    "pos": "positive",
    "+": "positive",
    "neg": "negative",
    "-": "negative",
    "neu": "neutral",
    "0": "neutral",
}


def clean_labels(values: pd.Series) -> pd.Series:
    """Normalizes hand labels; refuses blanks and unknown values."""
    out = values.astype(str).str.strip().str.lower().replace(_ALIASES)
    bad = out[~out.isin(LABELS)]
    if len(bad):
        raise ValueError(
            f"{len(bad)} labels are blank or unclear (first: {values[bad.index[0]]!r}); "
            "use positive, neutral or negative"
        )
    return out


# --- Models --------------------------------------------------------------------------------


class Scorer(Protocol):
    name: str

    def cache_key(self) -> str: ...

    def score(self, sentences: Sequence[str], targets: Sequence[str]) -> np.ndarray:
        """Probabilities, shape (n, 3), columns in LABELS order."""
        ...


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class NLIScorer:
    """Zero-shot NLI: rates 'favorably' and 'unfavorably' statements separately.

    Rule (fixed in advance): positive if P(favorably) >= 0.5 and exceeds
    P(unfavorably); negative likewise; otherwise neutral.
    """

    model_id: str = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
    revision: str = "cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2"
    favorable: str = "This sentence presents {name} favorably."
    unfavorable: str = "This sentence presents {name} unfavorably."
    batch_size: int = 16
    name: str = "nli"

    def cache_key(self) -> str:
        spec = f"{self.model_id}@{self.revision}|{self.favorable}|{self.unfavorable}"
        return f"{self.name}-{hashlib.sha256(spec.encode()).hexdigest()[:12]}"

    def _entailment(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, revision=self.revision
        )
        device = _device()
        model.to(device).eval()
        entail = next(
            i for i, lab in model.config.id2label.items() if lab.lower().startswith("entail")
        )
        probs: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(premises), self.batch_size):
                enc = tok(
                    premises[i : i + self.batch_size],
                    hypotheses[i : i + self.batch_size],
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits.float()
                probs.extend(torch.softmax(logits, dim=-1)[:, entail].cpu().tolist())
        return np.array(probs)

    def score(self, sentences: Sequence[str], targets: Sequence[str]) -> np.ndarray:
        names = [NAMES[t] for t in targets]
        n = len(sentences)
        p = self._entailment(
            list(sentences) * 2,
            [self.favorable.format(name=x) for x in names]
            + [self.unfavorable.format(name=x) for x in names],
        )
        return nli_to_probs(p[:n], p[n:])


def nli_to_probs(fav: np.ndarray, unfav: np.ndarray) -> np.ndarray:
    """Turns the two entailment probabilities into (negative, neutral, positive) scores.

    The scores are only used for the label (their argmax), which follows the rule above.
    """
    pos = np.where((fav >= 0.5) & (fav > unfav), fav, 0.0)
    neg = np.where((unfav >= 0.5) & (unfav >= fav), unfav, 0.0)
    neu = np.where((pos == 0) & (neg == 0), 1 - np.maximum(fav, unfav), 0.0)
    out = np.stack([neg, neu, pos], axis=1)
    normalized: np.ndarray = out / out.sum(axis=1, keepdims=True)
    return normalized


LLM_SYSTEM = """You label the tone of news sentences toward a target politician.
Question: does the sentence present the target in a favorable or unfavorable light, or neither?
- positive: reports success, strength, momentum, support or praise for the target,
  or describes him favorably.
- negative: reports failure, weakness, decline, criticism, attacks, gaffes, scandal
  or doubts about the target, or describes him unfavorably.
- neutral: no clear slant (schedules, plans, his stated positions, procedural facts),
  or he is only named in passing.
Rules:
1. Horse race counts: winning, leading, surging, raising money, big crowds are positive;
   losing, trailing, slipping are negative.
2. Criticism of the target counts even when attributed to others.
3. The target attacking someone else is neutral for the target, unless the sentence
   judges the attack.
4. The target's own claims about himself are neutral unless the sentence backs them up
   or undercuts them.
5. Mixed sentences: the dominant side; if neither dominates, neutral.
6. Judge the sentence alone, not the policy.
Answer with exactly one word: positive, neutral or negative."""


@dataclass
class LLMScorer:
    """A small instruction model; reads the probability of each answer word."""

    model_id: str = "Qwen/Qwen3-4B-Instruct-2507"
    revision: str = "cdbee75f17c01a7cc42f958dc650907174af0554"
    system: str = LLM_SYSTEM
    batch_size: int = 8
    name: str = "llm"

    def cache_key(self) -> str:
        spec = f"{self.model_id}@{self.revision}|{self.system}"
        return f"{self.name}-{hashlib.sha256(spec.encode()).hexdigest()[:12]}"

    def prompts(self, tok: Any, sentences: Sequence[str], targets: Sequence[str]) -> list[str]:
        return [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": f"Target: {NAMES[t]}\nSentence: {s}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s, t in zip(sentences, targets, strict=True)
        ]

    def score(self, sentences: Sequence[str], targets: Sequence[str]) -> np.ndarray:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.revision, padding_side="left"
        )
        device = _device()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        )
        model.to(device).eval()
        answer_ids = []
        for word in LABELS:
            ids = tok.encode(word, add_special_tokens=False)
            answer_ids.append(ids[0])
        if len(set(answer_ids)) != len(LABELS):
            raise RuntimeError("answer words share a first token; can't read their probabilities")
        texts = self.prompts(tok, sentences, targets)
        out: list[list[float]] = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                enc = tok(texts[i : i + self.batch_size], return_tensors="pt", padding=True).to(
                    device
                )
                logits = model(**enc).logits[:, -1, :].float()
                out.extend(torch.softmax(logits[:, answer_ids], dim=-1).cpu().tolist())
        return np.array(out)


def score_units(u: pd.DataFrame, scorer: Scorer, cache_dir: Path) -> pd.DataFrame:
    """Scores units with a model, reusing cached scores; returns probabilities and label."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{scorer.cache_key()}.parquet"
    cols = [f"p_{lab}" for lab in LABELS]
    cached = (
        pd.read_parquet(cache_path)
        if cache_path.exists()
        else pd.DataFrame(columns=["unit_id", *cols])
    )
    todo = u[~u["unit_id"].isin(cached["unit_id"])].drop_duplicates("unit_id")
    if len(todo):
        probs = scorer.score(todo["sentence"].tolist(), todo["candidate"].tolist())
        new = pd.DataFrame(probs, columns=cols).assign(unit_id=todo["unit_id"].to_numpy())
        cached = pd.concat([cached, new[["unit_id", *cols]]], ignore_index=True)
        cached.to_parquet(cache_path, index=False)
    scored = u[["unit_id"]].merge(cached, on="unit_id", how="left")
    scored["label"] = np.array(LABELS)[scored[cols].to_numpy(float).argmax(axis=1)]
    scored["model"] = scorer.name
    return scored


# --- Agreement -----------------------------------------------------------------------------


def kappa(a: Iterable[str], b: Iterable[str], weighted: bool = False) -> float:
    """Cohen's kappa for two raters over LABELS; linear weights if `weighted` (ordinal)."""
    k = len(LABELS)
    index = {lab: i for i, lab in enumerate(LABELS)}
    m = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        m[index[x], index[y]] += 1
    n = m.sum()
    if n == 0:
        return float("nan")
    i, j = np.indices((k, k))
    w = np.abs(i - j) / (k - 1) if weighted else (i != j).astype(float)
    expected = np.outer(m.sum(axis=1), m.sum(axis=0)) / n
    denom = (w * expected).sum()
    return float(1 - (w * m).sum() / denom) if denom > 0 else float("nan")


def verdict(k: float) -> str:
    """The reporting rule fixed in the codebook."""
    if np.isnan(k) or k < 0.4:
        return "unreliable: not reported as findings"
    if k < 0.6:
        return "moderate: reported with caution"
    return "good: reported as findings"


def agreement(
    human: pd.DataFrame, model: pd.DataFrame, n_boot: int = 2000, seed: int = 2020
) -> pd.DataFrame:
    """Per candidate and overall: accuracy, kappa with 95% CI, weighted kappa, verdict."""
    merged = human.merge(model[["unit_id", "label"]], on="unit_id", suffixes=("_human", "_model"))
    rng = np.random.default_rng(seed)
    rows = []
    for cand in [*sorted(merged["candidate"].unique()), "all"]:
        part = merged if cand == "all" else merged[merged["candidate"] == cand]
        h, m = part["label_human"].to_numpy(), part["label_model"].to_numpy()
        boots = [kappa(h[idx], m[idx]) for idx in rng.integers(0, len(part), (n_boot, len(part)))]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if len(part) else (np.nan, np.nan)
        k = kappa(h, m)
        rows.append(
            {
                "candidate": cand,
                "units": len(part),
                "accuracy": float((h == m).mean()) if len(part) else np.nan,
                "kappa": k,
                "kappa_low": float(lo),
                "kappa_high": float(hi),
                "weighted_kappa": kappa(h, m, weighted=True),
                "verdict": verdict(k),
            }
        )
    return pd.DataFrame(rows)


def confusion(human: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    merged = human.merge(model[["unit_id", "label"]], on="unit_id", suffixes=("_human", "_model"))
    return pd.crosstab(
        pd.Categorical(merged["label_human"], LABELS),
        pd.Categorical(merged["label_model"], LABELS),
        rownames=["human"],
        colnames=["model"],
        dropna=False,
    )


# --- Tone by phase -------------------------------------------------------------------------


def net_tone(labels: pd.Series) -> float:
    """Share positive minus share negative: from -1 (all negative) to +1 (all positive)."""
    return (
        float((labels == "positive").mean() - (labels == "negative").mean())
        if len(labels)
        else np.nan
    )


def _day_counts(part: pd.DataFrame, candidate: str, days: np.ndarray) -> np.ndarray:
    """Per day: (positive, negative, total) units for one candidate. Shape (days, 3)."""
    c = part[part["candidate"] == candidate]
    counts = pd.DataFrame(
        {
            "pos": (c["label"] == "positive").groupby(c["published_date"]).sum(),
            "neg": (c["label"] == "negative").groupby(c["published_date"]).sum(),
            "n": c.groupby("published_date").size(),
        }
    )
    return counts.reindex(days, fill_value=0).to_numpy(float)


def _net(counts: np.ndarray) -> np.ndarray:
    """Net tone from summed (positive, negative, total) counts; works on stacked samples."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray((counts[..., 0] - counts[..., 1]) / counts[..., 2])


def by_phase(
    scored_units: pd.DataFrame,
    first: str = "biden",
    second: str = "sanders",
    n_boot: int = 4000,
    seed: int = 2020,
) -> pd.DataFrame:
    """Net tone per candidate, per phase and overall, and the difference with a 95% CI.

    The bootstrap resamples whole days (sentences from the same day share the same news).
    """
    rng = np.random.default_rng(seed)
    rows = []
    groups = [("Whole period", scored_units)] + [
        (p.name, scored_units[scored_units["phase"] == p.name]) for p in PHASES
    ]
    for name, part in groups:
        days = np.array(sorted(part["published_date"].unique()))
        ca, cb = _day_counts(part, first, days), _day_counts(part, second, days)
        a, b = float(_net(ca.sum(axis=0))), float(_net(cb.sum(axis=0)))
        if len(days) >= MIN_DAYS_FOR_CI:
            idx = rng.integers(0, len(days), (n_boot, len(days)))
            diffs = _net(ca[idx].sum(axis=1)) - _net(cb[idx].sum(axis=1))
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        else:
            lo, hi = np.nan, np.nan
        rows.append(
            {
                "phase": name,
                "days": len(days),
                f"{first}_units": int(ca[:, 2].sum()),
                f"{second}_units": int(cb[:, 2].sum()),
                f"{first}_net_tone": a,
                f"{second}_net_tone": b,
                "difference": a - b,
                "ci_low": float(lo),
                "ci_high": float(hi),
                "clear": bool(lo > 0 or hi < 0),
            }
        )
    return pd.DataFrame(rows)


def human_estimate(labeled: pd.DataFrame, n_boot: int = 4000, seed: int = 2020) -> pd.DataFrame:
    """Net tone per candidate from the hand labels alone (a small, model-free estimate)."""
    rng = np.random.default_rng(seed)
    rows = []
    for cand, part in labeled.groupby("candidate", sort=True):
        labels = part["label"].to_numpy()
        boots = [net_tone(pd.Series(rng.choice(labels, len(labels)))) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(
            {
                "candidate": cand,
                "units": len(part),
                "net_tone": net_tone(part["label"]),
                "ci_low": float(lo),
                "ci_high": float(hi),
                **{f"share_{lab}": float((part["label"] == lab).mean()) for lab in LABELS},
            }
        )
    return pd.DataFrame(rows)
