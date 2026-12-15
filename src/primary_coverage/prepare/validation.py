"""Hand-check the mention finder: draw a sample, label it, and measure accuracy.

**The question a reviewer answers,** for one article and one candidate:
*does the headline, abstract or lead paragraph refer to this candidate (by
name or description)?* Yes or no. Pronouns don't count, matching the finder.

**The sample.** Only articles with a *cue* can mention a candidate: the
surname in any case, one of his descriptions, or the NYT's tag for him.
Article-candidate pairs with a cue are split by candidate and by what the
finder decided, and an equal number is drawn from each part. That gives
enough of the rare misses to estimate recall. Because the two parts are drawn
at different rates, recall weights each part by its full size.

Articles with no cue are assumed to have no mention; the README says so.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .mentions import FIELDS, RULES_BY_KEY

SHEET_COLUMNS = [
    "sample_id",
    "article_id",
    "candidate",
    "headline",
    "abstract",
    "lead_paragraph",
    "finder_found",
    "refers_to_candidate",
    "note",
]


def _has_cue(row: pd.Series, candidate: str) -> bool:
    rules = RULES_BY_KEY[candidate]
    text = " ".join(str(row[f] or "") for f in FIELDS).lower()
    if rules.surname.lower() in text:
        return True
    return bool(row["tagged"]) or any(d.lower() in text for d in rules.descriptions)


def cue_pairs(articles: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Article-candidate pairs with a cue, with the finder's decision."""
    pairs = summary.merge(articles[["article_id", *FIELDS]], on="article_id")
    has_cue = [_has_cue(row, row["candidate"]) for _, row in pairs.iterrows()]
    return pairs[has_cue].reset_index(drop=True)


def draw_sample(pairs: pd.DataFrame, per_stratum: int = 25, seed: int = 2020) -> pd.DataFrame:
    """For each candidate, equal-size random samples of flagged and unflagged pairs.

    With the default, 4 parts of 25: 100 checks. A part with fewer pairs is taken whole.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for _, stratum in pairs.groupby(["candidate", "mentioned"], sort=True):
        n = min(per_stratum, len(stratum))
        parts.append(stratum.iloc[np.sort(rng.choice(len(stratum), size=n, replace=False))])
    # Shuffle, so the reviewer can't tell the parts apart.
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def write_sheet(sample: pd.DataFrame, mentions: pd.DataFrame, path: Path) -> Path:
    """A CSV for the reviewer. The finder's answer is in a column they can hide while labeling."""
    found = (
        mentions.groupby(["article_id", "candidate"])["text"]
        .agg(lambda t: "; ".join(sorted(set(t))))
        .rename("finder_found")
    )
    sheet = sample.merge(found, on=["article_id", "candidate"], how="left")
    sheet["finder_found"] = sheet["finder_found"].fillna("")
    sheet.insert(0, "sample_id", range(1, len(sheet) + 1))
    sheet["refers_to_candidate"] = ""
    sheet["note"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet[SHEET_COLUMNS].to_csv(path, index=False)
    return path


def wilson(successes: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _label(value: object) -> bool:
    text = str(value).strip().lower()
    if text in ("y", "yes", "1", "true"):
        return True
    if text in ("n", "no", "0", "false"):
        return False
    raise ValueError(f"unlabeled or unclear answer: {value!r} (use yes or no)")


def _recall(n_flag: int, n_unflag: int, tp_rate: float, fn_rate: float) -> float:
    tp, fn = n_flag * tp_rate, n_unflag * fn_rate
    return tp / (tp + fn) if tp + fn > 0 else math.nan


def _recall_interval(
    flagged: np.ndarray, unflagged: np.ndarray, n_flag: int, n_unflag: int, seed: int = 2020
) -> tuple[float, float]:
    """95% bootstrap interval, resampling within each part of the sample."""
    if len(flagged) == 0 or len(unflagged) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    draws = [
        _recall(
            n_flag,
            n_unflag,
            rng.choice(flagged, len(flagged)).mean(),
            rng.choice(unflagged, len(unflagged)).mean(),
        )
        for _ in range(2000)
    ]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return (float(lo), float(hi))


def score(sheet: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Precision and recall per candidate (and overall), with 95% intervals.

    `pairs` is the full set of cue pairs the sample was drawn from, for weighting.
    """
    labeled = sheet.assign(truth=sheet["refers_to_candidate"].map(_label))
    labeled["flagged"] = labeled["finder_found"].fillna("").astype(str).str.len() > 0
    rows = []
    for candidate in [*sorted(labeled["candidate"].unique()), "all"]:
        sel = labeled if candidate == "all" else labeled[labeled["candidate"] == candidate]
        pop = pairs if candidate == "all" else pairs[pairs["candidate"] == candidate]
        flagged, unflagged = sel[sel["flagged"]], sel[~sel["flagged"]]
        n_flagged_pop = int(pop["mentioned"].sum())
        n_unflagged_pop = len(pop) - n_flagged_pop
        tp_rate = float(flagged["truth"].mean()) if len(flagged) else math.nan
        fn_rate = float(unflagged["truth"].mean()) if len(unflagged) else math.nan
        recall = _recall(n_flagged_pop, n_unflagged_pop, tp_rate, fn_rate)
        r_lo, r_hi = _recall_interval(
            flagged["truth"].to_numpy(float),
            unflagged["truth"].to_numpy(float),
            n_flagged_pop,
            n_unflagged_pop,
        )
        p_lo, p_hi = wilson(flagged["truth"].sum(), len(flagged))
        rows.append(
            {
                "candidate": candidate,
                "checked": len(sel),
                "precision": tp_rate,
                "precision_low": p_lo,
                "precision_high": p_hi,
                "recall": recall,
                "recall_low": r_lo,
                "recall_high": r_hi,
                "false_positives": int((~flagged["truth"]).sum()),
                "misses": int(unflagged["truth"].sum()),
            }
        )
    return pd.DataFrame(rows)
