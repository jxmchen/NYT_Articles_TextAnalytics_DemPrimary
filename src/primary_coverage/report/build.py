"""Builds the report's charts (docs/figures/) and its full results tables (docs/results.md).

Everything here is aggregate: counts, shares, averages, intervals and topic
keywords. No NYT text is written, so these files can be committed.

A part whose inputs don't exist yet (for example, before the NYT articles are
fetched) is listed as pending instead of failing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import INTERIM_DIR, PROJECT_ROOT
from . import figures

FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_FILE = PROJECT_ROOT / "docs" / "results.md"


def _fmt(value: Any, kind: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if kind == "int":
        return f"{int(value):,}"
    if kind == "pct":
        return f"{100 * float(value):.0f}%"
    if kind == "pts":
        return f"{float(value):+.1f}"
    if kind == "f2":
        return f"{float(value):.2f}"
    if kind == "f1":
        return f"{float(value):.1f}"
    if kind == "money":
        return f"${float(value) / 1e6:.1f}M"
    if kind == "bool":
        return "yes" if value else "no"
    return str(value)


def table(df: pd.DataFrame, columns: Sequence[tuple[str, str, str]]) -> str:
    """A Markdown table. `columns` is (column, heading, format)."""
    head = "| " + " | ".join(h for _, h, _ in columns) + " |"
    align = "|" + "|".join("---" if k == "str" else "--:" for _, _, k in columns) + "|"
    rows = [
        "| " + " | ".join(_fmt(r[c], k) for c, _, k in columns) + " |" for _, r in df.iterrows()
    ]
    return "\n".join([head, align, *rows])


def interval(df: pd.DataFrame, low: str, high: str, kind: str) -> pd.Series:
    return pd.Series(
        [f"{_fmt(lo, kind)} to {_fmt(hi, kind)}" for lo, hi in zip(df[low], df[high], strict=True)],
        index=df.index,
    )


@dataclass(frozen=True)
class Part:
    title: str
    needs: tuple[str, ...]
    render: Callable[[dict[str, pd.DataFrame], Path], str]


def _polls(t: dict[str, pd.DataFrame], figs: Path) -> str:
    figures.draw(figures.poll_average, t["poll_average"], figs, "poll-average")
    figures.draw(figures.polling_error, t["polling_error"], figs, "polling-error")
    summary = t["polling_error_summary"]
    summary = summary.assign(ci=interval(summary, "ci_low", "ci_high", "pts"))
    errors = t["polling_error"].assign(group=t["polling_error"]["group"])
    return "\n\n".join(
        [
            "Polling error = actual margin minus final polling average (Biden minus Sanders, "
            "in points). Positive means the polls underestimated Biden.",
            table(
                summary,
                [
                    ("window_days", "Poll window (days)", "int"),
                    ("group", "Contests", "str"),
                    ("contests", "n", "int"),
                    ("mean_error", "Mean error", "pts"),
                    ("ci", "95% interval", "str"),
                    ("underestimated_biden", "Polls underestimated Biden", "int"),
                ],
            ),
            "Per contest (21-day window):",
            table(
                errors,
                [
                    ("contest", "Contest", "str"),
                    ("date", "Date", "str"),
                    ("pollsters", "Pollsters", "int"),
                    ("poll_margin", "Final polls", "pts"),
                    ("actual_margin", "Result", "pts"),
                    ("error", "Error", "pts"),
                ],
            ),
        ]
    )


def _money(t: dict[str, pd.DataFrame], figs: Path) -> str:
    figures.draw(figures.fundraising, t["fundraising_by_month"], figs, "fundraising")
    return table(
        t["fundraising_by_month"],
        [
            ("month", "Month", "str"),
            ("biden", "Biden", "money"),
            ("sanders", "Sanders", "money"),
            ("biden_share", "Biden's share", "pct"),
        ],
    )


def _attention(t: dict[str, pd.DataFrame], figs: Path) -> str:
    figures.draw(figures.coverage_over_time, t["attention_daily"], figs, "coverage")
    c = t["attention_compare"]
    c = c.assign(ci=interval(c, "ci_low", "ci_high", "pts"))
    return (
        "Differences are Biden minus Sanders, in articles; intervals resample whole days.\n\n"
        + table(
            c,
            [
                ("phase", "Phase", "str"),
                ("measure", "Measure", "str"),
                ("days", "Days", "int"),
                ("biden", "Biden", "int"),
                ("sanders", "Sanders", "int"),
                ("difference", "Difference", "pts"),
                ("ci", "95% interval", "str"),
                ("clear", "Clear?", "bool"),
            ],
        )
    )


def _coverage_vs_polls(t: dict[str, pd.DataFrame], figs: Path) -> str:
    figures.draw(figures.coverage_vs_polls, t["coverage_vs_polls"], figs, "coverage-vs-polls")
    ll = t["lead_lag"].assign(ci=interval(t["lead_lag"], "ci_low", "ci_high", "f2"))
    ac = t["around_contests"]
    return "\n\n".join(
        [
            "Correlation of daily changes in Biden's coverage share (7-day) and poll share. "
            "Positive lag: coverage change first. Exploratory: about 30 days.",
            table(
                ll,
                [
                    ("lag", "Lag (days)", "int"),
                    ("days", "Days", "int"),
                    ("r", "r", "f2"),
                    ("ci", "95% interval", "str"),
                ],
            ),
            "Biden's share of the two candidates' articles before and after each early contest:",
            table(
                ac,
                [
                    ("contest", "Contest", "str"),
                    ("winner", "Most votes", "str"),
                    ("biden_margin", "Biden margin", "pts"),
                    ("days_before", "Days before", "int"),
                    ("share_before", "Share before", "pct"),
                    ("days_after", "Days after", "int"),
                    ("share_after", "Share after", "pct"),
                ],
            ),
        ]
    )


def _topics(t: dict[str, pd.DataFrame], figs: Path) -> str:
    by = t["topic_by_candidate"]
    figures.draw(figures.topics_by_candidate, by, figs, "topics")
    info = t["topic_info"].merge(by.drop(columns="name"), on="topic")
    info = info.assign(ci=interval(info, "ci_low", "ci_high", "pct"))
    parts = [
        table(
            info,
            [
                ("name", "Topic", "str"),
                ("reviewed", "Name reviewed", "bool"),
                ("keywords", "Keywords", "str"),
                ("size", "Articles", "int"),
                ("biden_share", "Of Biden's", "pct"),
                ("sanders_share", "Of Sanders's", "pct"),
                ("ci", "Difference, 95% interval", "str"),
            ],
        )
    ]
    if "topic_stability" in t:
        parts += [
            "Stability (other seeds vs the main run):",
            table(
                t["topic_stability"],
                [
                    ("seed", "Seed", "int"),
                    ("topics", "Topics", "int"),
                    ("outlier_share", "No clear topic", "pct"),
                    ("ari_vs_main", "Adjusted Rand index", "f2"),
                ],
            ),
        ]
    return "\n\n".join(parts)


def _tone(t: dict[str, pd.DataFrame], figs: Path) -> str:
    figures.draw(figures.tone_by_phase, t["tone_by_phase"], figs, "tone")
    ag = t["tone_agreement"].assign(
        ci=interval(t["tone_agreement"], "kappa_low", "kappa_high", "f2")
    )
    tp = t["tone_by_phase"].assign(ci=interval(t["tone_by_phase"], "ci_low", "ci_high", "f2"))
    he = t["tone_human_estimate"].assign(
        ci=interval(t["tone_human_estimate"], "ci_low", "ci_high", "f2")
    )
    parts = [
        "Agreement of each model with the hand labels:",
        table(
            ag,
            [
                ("model", "Model", "str"),
                ("candidate", "Target", "str"),
                ("units", "Sentences", "int"),
                ("accuracy", "Accuracy", "pct"),
                ("kappa", "Kappa", "f2"),
                ("ci", "95% interval", "str"),
                ("weighted_kappa", "Weighted kappa", "f2"),
                ("verdict", "Verdict", "str"),
            ],
        ),
    ]
    if "tone_self_agreement" in t:
        sa = t["tone_self_agreement"].iloc[0]
        parts.append(
            f"The labeler's agreement with themself on {int(sa['units'])} re-labeled sentences: kappa {sa['kappa']:.2f}."
        )
    parts += [
        "Net tone by phase (model labels; intervals resample whole days):",
        table(
            tp,
            [
                ("phase", "Phase", "str"),
                ("days", "Days", "int"),
                ("biden_units", "Biden sentences", "int"),
                ("biden_net_tone", "Biden", "f2"),
                ("sanders_units", "Sanders sentences", "int"),
                ("sanders_net_tone", "Sanders", "f2"),
                ("difference", "Difference", "f2"),
                ("ci", "95% interval", "str"),
            ],
        ),
        "From the hand labels alone:",
        table(
            he,
            [
                ("candidate", "Target", "str"),
                ("units", "Sentences", "int"),
                ("share_positive", "Positive", "pct"),
                ("share_neutral", "Neutral", "pct"),
                ("share_negative", "Negative", "pct"),
                ("net_tone", "Net tone", "f2"),
                ("ci", "95% interval", "str"),
            ],
        ),
    ]
    return "\n\n".join(parts)


PARTS = (
    Part("Polls vs results", ("poll_average", "polling_error", "polling_error_summary"), _polls),
    Part("Fundraising", ("fundraising_by_month",), _money),
    Part("Coverage over time", ("attention_daily", "attention_compare"), _attention),
    Part(
        "Coverage vs polls",
        ("coverage_vs_polls", "lead_lag", "around_contests"),
        _coverage_vs_polls,
    ),
    Part("Topics", ("topic_info", "topic_by_candidate"), _topics),
    Part("Tone", ("tone_agreement", "tone_by_phase", "tone_human_estimate"), _tone),
)
OPTIONAL = ("topic_stability", "tone_self_agreement")


def build(
    interim: Path = INTERIM_DIR, figs: Path = FIGURES_DIR, results_file: Path = RESULTS_FILE
) -> tuple[list[str], list[str]]:
    """Renders every part whose inputs exist. Returns (done, pending) part titles."""
    wanted = {n for part in PARTS for n in part.needs} | set(OPTIONAL)
    tables = {
        n: pd.read_parquet(interim / f"{n}.parquet")
        for n in wanted
        if (interim / f"{n}.parquet").exists()
    }
    done, pending = [], []
    sections = [
        "# Full results",
        f"*Generated by `uv run pipeline report` on {datetime.now(UTC):%Y-%m-%d}. "
        "Don't edit by hand. The README tells the story; this file has every number.*",
    ]
    for part in PARTS:
        if all(n in tables for n in part.needs):
            sections += [f"## {part.title}", part.render(tables, figs)]
            done.append(part.title)
        else:
            missing = ", ".join(n for n in part.needs if n not in tables)
            sections += [f"## {part.title}", f"*Pending: needs {missing}.*"]
            pending.append(part.title)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    results_file.write_text("\n\n".join(sections) + "\n")
    return done, pending
