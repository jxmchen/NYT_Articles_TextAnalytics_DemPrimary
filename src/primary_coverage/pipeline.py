"""The pipeline stages. Each reads and writes tables in data/interim/."""

from __future__ import annotations

import os
from collections.abc import Collection
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .analyze import attention, outcomes, tone, topics
from .cache import make_client
from .config import CANDIDATES, INTERIM_DIR, LABELS_DIR, PROJECT_ROOT, SHEETS_DIR
from .fetch import fec, nyt, polls, results
from .prepare import mentions, validation

SOURCES = ("nyt", "fec", "polls", "results")


class MissingKeyError(RuntimeError):
    """A required API key isn't set."""


def _key(name: str, default: str | None = None) -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    value = os.environ.get(name, "").strip() or default
    if not value:
        raise MissingKeyError(
            f"{name} is not set. Copy .env.example to .env and add your key "
            "(see README.md, 'Setup')."
        )
    return value


def _save(df: pd.DataFrame, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def run_fetch(
    only: Collection[str] = SOURCES, *, refresh: bool = False, out_dir: Path = INTERIM_DIR
) -> dict[str, Path]:
    """Downloads what isn't cached yet, then rebuilds the tables. Returns table paths."""
    written: dict[str, Path] = {}
    with make_client() as client:
        if "nyt" in only:
            key = _key("NYT_API_KEY")
            paths = [
                nyt.fetch_archive(client, y, m, key, refresh=refresh)
                for y, m in nyt.months_in_period()
            ]
            written["articles"] = _save(
                nyt.build_articles(nyt.load_payloads(paths)), "articles", out_dir
            )
        if "fec" in only:
            key = _key("FEC_API_KEY", default="DEMO_KEY")
            by_state = {
                c.key: fec.fetch_by_state(client, c, key, refresh=refresh) for c in CANDIDATES
            }
            reports = {
                c.key: fec.fetch_reports(client, c, key, refresh=refresh) for c in CANDIDATES
            }
            written["fec_by_state"] = _save(fec.build_by_state(by_state), "fec_by_state", out_dir)
            written["fec_reports"] = _save(fec.build_reports(reports), "fec_reports", out_dir)
        if "polls" in only:
            written["polls"] = _save(
                polls.build_polls(polls.fetch_polls(client, refresh=refresh)), "polls", out_dir
            )
        if "results" in only:
            page = results.fetch_results_page(client, refresh=refresh)
            written["results"] = _save(results.build_results(page), "results", out_dir)
    return written


_STAGE_OF = {
    "mentions": "mentions",
    "article_candidates": "mentions",
    "attention_daily": "attention",
    "attention_compare": "attention",
    "doc_topics": "topics",
    "topic_info": "topics",
    "topic_by_candidate": "topics",
    "topic_stability": "topics",
    "tone_units": "tone --sheet",
    "tone_agreement": "tone --compare",
    "tone_confusion": "tone --compare",
    "tone_human_estimate": "tone --compare",
    "tone_self_agreement": "tone --compare",
    "tone_units_scored": "tone",
    "tone_by_phase": "tone",
    "coverage_vs_polls": "attention",
    "lead_lag": "attention",
    "around_contests": "attention",
}


def load(name: str, out_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    path = out_dir / f"{name}.parquet"
    if not path.exists():
        step = _STAGE_OF.get(name, "fetch")
        raise FileNotFoundError(f"{path.name} not found: run `uv run pipeline {step}` first")
    return pd.read_parquet(path)


# --- Stage 2: candidate mentions -------------------------------------------------------------

MENTIONS_SHEET = SHEETS_DIR / "mentions_check.csv"
MENTIONS_LABELS = LABELS_DIR / "mentions_check.csv"


def run_mentions(out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    articles = load("articles", out_dir)
    found = mentions.find_mentions(articles)
    summary = mentions.summarize(articles, found, {c.key: c.nyt_person for c in CANDIDATES})
    return {
        "mentions": _save(found, "mentions", out_dir),
        "article_candidates": _save(summary, "article_candidates", out_dir),
    }


def _cue_pairs(out_dir: Path) -> pd.DataFrame:
    return validation.cue_pairs(load("articles", out_dir), load("article_candidates", out_dir))


def make_mentions_sheet(per_stratum: int = 25, out_dir: Path = INTERIM_DIR) -> Path:
    sample = validation.draw_sample(_cue_pairs(out_dir), per_stratum=per_stratum)
    return validation.write_sheet(sample, load("mentions", out_dir), MENTIONS_SHEET)


def score_mentions(out_dir: Path = INTERIM_DIR) -> pd.DataFrame:
    """Scores the filled-in sheet, and saves its answers (without NYT text) to labels/."""
    if MENTIONS_SHEET.exists():
        sheet = pd.read_csv(MENTIONS_SHEET, dtype=str, keep_default_na=False)
        keep = [
            "sample_id",
            "article_id",
            "candidate",
            "finder_found",
            "refers_to_candidate",
            "note",
        ]
        MENTIONS_LABELS.parent.mkdir(parents=True, exist_ok=True)
        sheet[keep].to_csv(MENTIONS_LABELS, index=False)
    elif MENTIONS_LABELS.exists():
        sheet = pd.read_csv(MENTIONS_LABELS, dtype=str, keep_default_na=False)
    else:
        raise FileNotFoundError("no hand-check sheet: run `uv run pipeline mentions --sheet` first")
    return validation.score(sheet, _cue_pairs(out_dir))


# --- Stage 3: attention and topics ----------------------------------------------------------

TOPIC_NAMES = LABELS_DIR / "topic_names.csv"
TOPIC_EXAMPLES = SHEETS_DIR / "topic_examples.csv"


def run_attention(out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    days = attention.with_rolling(
        attention.daily(load("article_candidates", out_dir), load("articles", out_dir))
    )
    return {
        "attention_daily": _save(days, "attention_daily", out_dir),
        "attention_compare": _save(attention.compare(days), "attention_compare", out_dir),
    }


def run_topics(out_dir: Path = INTERIM_DIR, check_stability: bool = True) -> dict[str, Path]:
    docs = topics.documents(load("articles", out_dir), load("article_candidates", out_dir))
    texts = docs["text"].tolist()
    embeddings = topics.embed(texts, out_dir / "embeddings")
    settings = topics.settings_for(len(docs))
    model, assigned = topics.fit(texts, embeddings, topics.MAIN_SEED, settings)
    info = topics.topic_info(model, assigned)
    topics.write_names_file(info, TOPIC_NAMES)
    named = topics.apply_names(info, TOPIC_NAMES)
    by_cand = topics.by_candidate(docs, assigned).merge(named[["topic", "name"]], on="topic")
    TOPIC_EXAMPLES.parent.mkdir(parents=True, exist_ok=True)
    topics.representative(docs, model, assigned).to_csv(TOPIC_EXAMPLES, index=False)
    written = {
        "doc_topics": _save(
            docs[["article_id", "published_date", *[c.key for c in CANDIDATES]]].assign(
                topic=assigned
            ),
            "doc_topics",
            out_dir,
        ),
        "topic_info": _save(named, "topic_info", out_dir),
        "topic_by_candidate": _save(by_cand, "topic_by_candidate", out_dir),
    }
    if check_stability:
        written["topic_stability"] = _save(
            topics.stability(texts, embeddings, assigned, settings), "topic_stability", out_dir
        )
    return written


# --- Stage 4: tone ---------------------------------------------------------------------------

TONE_SHEET = SHEETS_DIR / "tone_labels.csv"
TONE_RECHECK_SHEET = SHEETS_DIR / "tone_recheck.csv"
TONE_LABELS = LABELS_DIR / "tone_labels.csv"
TONE_RECHECK = LABELS_DIR / "tone_recheck.csv"
_LABEL_KEEP = ["sample_id", "unit_id", "label", "note"]


def tone_scorers() -> dict[str, tone.Scorer]:
    return {"nli": tone.NLIScorer(), "llm": tone.LLMScorer()}


def make_tone_sheet(per_candidate: int = 100, out_dir: Path = INTERIM_DIR) -> Path:
    u = tone.units(load("mentions", out_dir), load("articles", out_dir))
    _save(u, "tone_units", out_dir)
    return tone.write_label_sheet(tone.draw_label_sample(u, per_candidate), TONE_SHEET)


def _labels(sheet: Path, saved: Path, out_dir: Path) -> pd.DataFrame:
    """Hand labels with each unit's candidate; saves them without NYT text to labels/."""
    if sheet.exists():
        raw = pd.read_csv(sheet, dtype=str, keep_default_na=False)
        saved.parent.mkdir(parents=True, exist_ok=True)
        raw[_LABEL_KEEP].to_csv(saved, index=False)
    elif saved.exists():
        raw = pd.read_csv(saved, dtype=str, keep_default_na=False)
    else:
        raise FileNotFoundError(
            f"no labels yet: run `uv run pipeline tone --sheet` and fill in {sheet.name}"
        )
    raw = raw.assign(label=tone.clean_labels(raw["label"]))
    u = load("tone_units", out_dir)
    return raw[["unit_id", "label"]].merge(u, on="unit_id", how="inner")


def make_tone_recheck(out_dir: Path = INTERIM_DIR) -> Path:
    labeled = _labels(TONE_SHEET, TONE_LABELS, out_dir)
    again = tone.draw_recheck(labeled)
    return tone.write_label_sheet(again, TONE_RECHECK_SHEET)


def compare_tone_models(out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    """Scores only the hand-labeled units with both models and measures agreement."""
    human = _labels(TONE_SHEET, TONE_LABELS, out_dir)
    tables, matrices = [], []
    for name, scorer in tone_scorers().items():
        scored = tone.score_units(human, scorer, out_dir / "tone_cache")
        tables.append(tone.agreement(human, scored).assign(model=name))
        matrix = tone.confusion(human, scored).reset_index()
        long = matrix.melt(id_vars="human", var_name="model_label", value_name="units")
        matrices.append(long.assign(model=name))
    written = {
        "tone_agreement": _save(pd.concat(tables, ignore_index=True), "tone_agreement", out_dir),
        "tone_confusion": _save(pd.concat(matrices, ignore_index=True), "tone_confusion", out_dir),
        "tone_human_estimate": _save(tone.human_estimate(human), "tone_human_estimate", out_dir),
    }
    if TONE_RECHECK_SHEET.exists() or TONE_RECHECK.exists():
        again = _labels(TONE_RECHECK_SHEET, TONE_RECHECK, out_dir)
        pairs = again.merge(
            human[["unit_id", "label"]], on="unit_id", suffixes=("_second", "_first")
        )
        self_k = pd.DataFrame(
            [
                {
                    "units": len(pairs),
                    "kappa": tone.kappa(pairs["label_first"], pairs["label_second"]),
                }
            ]
        )
        written["tone_self_agreement"] = _save(self_k, "tone_self_agreement", out_dir)
    return written


def best_tone_model(out_dir: Path = INTERIM_DIR) -> tuple[str, float]:
    table = load("tone_agreement", out_dir)
    overall = table[table["candidate"] == "all"].sort_values("kappa", ascending=False)
    best = overall.iloc[0]
    return str(best["model"]), float(best["kappa"])


def run_tone(out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    """Scores every unit with the model that agreed best with the hand labels."""
    name, _ = best_tone_model(out_dir)
    u = tone.units(load("mentions", out_dir), load("articles", out_dir))
    scored = tone.score_units(u, tone_scorers()[name], out_dir / "tone_cache")
    scored = u.merge(scored[["unit_id", "label", "model"]], on="unit_id")
    return {
        "tone_units_scored": _save(scored.drop(columns="sentence"), "tone_units_scored", out_dir),
        "tone_by_phase": _save(tone.by_phase(scored), "tone_by_phase", out_dir),
    }


# --- Stage 5: outcomes -----------------------------------------------------------------------


def run_outcomes(out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    """Polls, results and money; plus coverage comparisons once attention has run."""
    polls_df, results_df = load("polls", out_dir), load("results", out_dir)
    errors = outcomes.polling_error(polls_df, results_df)
    poll_avg = outcomes.daily_average(polls_df)
    written = {
        "poll_average": _save(poll_avg, "poll_average", out_dir),
        "polling_error": _save(errors, "polling_error", out_dir),
        "polling_error_summary": _save(
            outcomes.error_sensitivity(polls_df, results_df), "polling_error_summary", out_dir
        ),
        "fundraising_by_month": _save(
            outcomes.fundraising_by_month(load("fec_reports", out_dir)),
            "fundraising_by_month",
            out_dir,
        ),
    }
    if (out_dir / "attention_daily.parquet").exists():
        days = load("attention_daily", out_dir)
        table = outcomes.aligned(days, poll_avg)
        written["coverage_vs_polls"] = _save(table, "coverage_vs_polls", out_dir)
        written["lead_lag"] = _save(outcomes.lead_lag(table), "lead_lag", out_dir)
        written["around_contests"] = _save(
            outcomes.around_contests(days, results_df), "around_contests", out_dir
        )
    return written
