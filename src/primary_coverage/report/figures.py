"""Charts for the README, each drawn twice: for light and dark GitHub themes.

Design rules (applied to every chart):
- Each candidate keeps one color everywhere: Biden blue, Sanders orange
  (checked for color-vision deficiency and contrast in both themes).
- Series are labeled directly at the line ends or bars, so identity never
  depends on color alone; every chart has a table beside it in the README.
- One y-axis per chart, thin 2px lines, recessive grid and axes, key dates
  marked with hairlines.
- Intervals are drawn as whiskers wherever the analysis has them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")  # files only, no window
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    baseline: str
    biden: str
    sanders: str


LIGHT = Theme("light", "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230")
DARK = Theme("dark", "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#338ced", "#e76624")
THEMES = (LIGHT, DARK)
NAMES = {"biden": "Biden", "sanders": "Sanders"}
CONTEST_LABELS = {
    date(2020, 2, 3): "Iowa",
    date(2020, 2, 11): "N.H.",
    date(2020, 2, 22): "Nev.",
    date(2020, 2, 29): "S.C.",
}


def color(theme: Theme, candidate: str) -> str:
    return theme.biden if candidate == "biden" else theme.sanders


@contextmanager
def _figure(theme: Theme, width: float = 8.0, height: float = 4.2) -> Iterator[tuple[Figure, Axes]]:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": theme.text,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "axes.edgecolor": theme.baseline,
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
        }
    ):
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
        ax.grid(axis="y", color=theme.grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        yield fig, ax
        plt.close(fig)


def _title(ax: Axes, theme: Theme, title: str, subtitle: str) -> None:
    """Title and subtitle at the figure's left edge, a fixed distance above the plot.

    An empty axes title reserves the room in the layout; the text is placed in
    points from the top of the plot, so chart height and long row labels can't
    move or clip it.
    """
    ax.set_title(" ", pad=34)
    anchor = transforms.blended_transform_factory(ax.figure.transFigure, ax.transAxes)
    styles: tuple[tuple[str, int, dict[str, Any]], ...] = (
        (title, 27, {"fontsize": 12.5, "fontweight": "bold", "color": theme.text}),
        (subtitle, 9, {"fontsize": 9.5, "color": theme.text_secondary}),
    )
    for text, offset, style in styles:
        ax.annotate(
            text,
            xy=(0.012, 1),
            xycoords=anchor,
            xytext=(0, offset),
            textcoords="offset points",
            va="bottom",
            ha="left",
            annotation_clip=False,
            **style,
        )


def _mark_contests(ax: Axes, theme: Theme, top: float) -> None:
    for day, label in CONTEST_LABELS.items():
        x = float(mdates.date2num(day))
        ax.axvline(x, color=theme.baseline, linewidth=0.8, zorder=0)
        ax.text(x, top, f" {label}", fontsize=8.5, color=theme.text_secondary, va="top", ha="left")


def _date_axis(ax: Axes, first: date, last: date, room_days: int) -> None:
    """Weekly ticks on Saturdays within the data, plus room on the right for end labels."""
    ax.set_xlim(float(mdates.date2num(first)), float(mdates.date2num(last)) + room_days)
    ticks = pd.date_range(first, last, freq="W-SAT")
    ax.set_xticks([float(mdates.date2num(t)) for t in ticks], [f"{t:%b} {t.day}" for t in ticks])


def _end_labels(ax: Axes, theme: Theme, ends: dict[str, tuple[date, float]], fmt: str) -> None:
    """Names (and last values) at the end of each line, nudged apart if they'd collide."""
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    span = np.diff(ax.get_ylim())[0]
    placed: list[float] = []
    for cand, (x, y) in items:
        y_text = y if not placed or y - placed[-1] > span * 0.07 else placed[-1] + span * 0.07
        placed.append(y_text)
        ax.annotate(
            f"{NAMES[cand]} {fmt.format(y)}",
            (x, y),
            xytext=(6, (y_text - y) / span * 200),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=theme.text,
            fontweight="bold",
        )
        ax.plot([mdates.date2num(x)], [y], "o", markersize=5, color=color(theme, cand), zorder=3)


# --- Charts ----------------------------------------------------------------------------------


def poll_average(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """National polling average for both candidates over the study month."""
    with _figure(theme) as (fig, ax):
        ends = {}
        for cand in ("biden", "sanders"):
            ax.plot(df["day"], df[f"{cand}_poll"], color=color(theme, cand), linewidth=2)
            last = df.dropna(subset=[f"{cand}_poll"]).iloc[-1]
            ends[cand] = (last["day"], float(last[f"{cand}_poll"]))
        ax.set_ylim(0, max(35.0, float(np.nanmax(df[["biden_poll", "sanders_poll"]]) + 5)))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        _mark_contests(ax, theme, ax.get_ylim()[1])
        _date_axis(ax, df["day"].min(), df["day"].max(), room_days=4)
        _end_labels(ax, theme, ends, "{:.0f}%")
        _title(
            ax,
            theme,
            "Sanders overtook Biden in national polls after New Hampshire",
            "National polling average (polls from the previous 14 days, each pollster counted once)",
        )
        fig.savefig(path, dpi=200)


def polling_error(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Final polling average vs result per contest: Biden's margin over Sanders."""
    d = df.sort_values(["date", "error"]).reset_index(drop=True)
    height = 1.2 + 0.3 * len(d)
    with _figure(theme, height=height) as (fig, ax):
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=theme.grid, linewidth=0.8)
        y = np.arange(len(d))[::-1]
        for yi, (_, r) in zip(y, d.iterrows(), strict=True):
            ax.plot(
                [r["poll_margin"], r["actual_margin"]],
                [yi, yi],
                color=theme.baseline,
                linewidth=2,
                zorder=1,
            )
        ax.scatter(
            d["poll_margin"],
            y,
            s=40,
            facecolors=theme.surface,
            edgecolors=theme.text_secondary,
            linewidths=1.5,
            zorder=2,
            label="Final polls",
        )
        ax.scatter(d["actual_margin"], y, s=40, color=theme.biden, zorder=3, label="Result")
        ax.axvline(0, color=theme.baseline, linewidth=1)
        ax.set_yticks(y, [f"{c}" for c in d["contest"]])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
        ax.set_xlabel("Biden's margin over Sanders (points)    ← Sanders ahead · Biden ahead →")
        split = int((d["group"] == "Early contests").sum())
        if 0 < split < len(d):
            ax.axhline(len(d) - split - 0.5, color=theme.grid, linewidth=1)
        if 0 < split < len(d):
            ax.text(
                ax.get_xlim()[1],
                len(d) - split - 0.62,
                "Super Tuesday, March 3 ",
                ha="right",
                va="top",
                fontsize=8.5,
                color=theme.text_secondary,
            )
        ax.legend(loc="upper right", frameon=False, labelcolor=theme.text, fontsize=9)
        st = d[d["group"] == "Super Tuesday"]
        _title(
            ax,
            theme,
            f"Polls underestimated Biden in {int((st['error'] > 0).sum())} of {len(st)} "
            "Super Tuesday states",
            "Each contest's final polling average (hollow) vs the result (filled)",
        )
        fig.savefig(path, dpi=200)


def fundraising(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Individual contributions per month, both campaigns."""
    with _figure(theme, height=3.8) as (fig, ax):
        x = np.arange(len(df))
        w = 0.36
        for offset, cand in ((-w / 2 - 0.01, "biden"), (w / 2 + 0.01, "sanders")):
            vals = df[cand].to_numpy(float) / 1e6
            ax.bar(x + offset, vals, w, color=color(theme, cand), label=NAMES[cand])
            for xi, v in zip(x + offset, vals, strict=True):
                ax.text(xi, v + 0.8, f"${v:.0f}M", ha="center", fontsize=9, color=theme.text)
        ax.set_xticks(x, [m.replace(" 2020", "") for m in df["month"]])
        ax.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}M")
        ax.legend(loc="upper left", frameon=False, labelcolor=theme.text, fontsize=9.5, ncols=2)
        ax.set_ylim(0, float(np.nanmax(df[["biden", "sanders"]].to_numpy()) / 1e6 * 1.18))
        _title(
            ax,
            theme,
            "Biden out-raised Sanders only in March, after South Carolina",
            "Individual contributions to each campaign, by month (FEC monthly reports)",
        )
        fig.savefig(path, dpi=200)


def coverage_over_time(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Articles naming each candidate per day (7-day average)."""
    with _figure(theme) as (fig, ax):
        ends = {}
        for cand in ("biden", "sanders"):
            part = df[df["candidate"] == cand].sort_values("day")
            ax.plot(part["day"], part["articles_7d"], color=color(theme, cand), linewidth=2)
            ends[cand] = (part["day"].iloc[-1], float(part["articles_7d"].iloc[-1]))
        ax.set_ylim(0, float(df["articles_7d"].max()) * 1.2)
        _mark_contests(ax, theme, ax.get_ylim()[1])
        _date_axis(ax, df["day"].min(), df["day"].max(), room_days=4)
        _end_labels(ax, theme, ends, "{:.0f}")
        _title(
            ax,
            theme,
            "NYT articles naming each candidate",
            "Articles per day naming him in the headline, abstract or lead (7-day average)",
        )
        fig.savefig(path, dpi=200)


def coverage_vs_polls(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Biden's share of coverage and of the two-candidate poll vote, on one 0-100% axis."""
    with _figure(theme) as (fig, ax):
        ax.plot(df["day"], 100 * df["biden_coverage_share_7d"], color=theme.biden, linewidth=2)
        ax.plot(
            df["day"],
            100 * df["biden_poll_share"],
            color=theme.biden,
            linewidth=2,
            linestyle=(0, (3, 2)),
        )
        ax.axhline(50, color=theme.baseline, linewidth=1)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        _mark_contests(ax, theme, 100)
        _date_axis(ax, df["day"].min(), df["day"].max(), room_days=7)
        last = df.iloc[-1]
        for col, label in (("biden_coverage_share_7d", "Coverage"), ("biden_poll_share", "Polls")):
            ax.annotate(
                label,
                (last["day"], 100 * float(last[col])),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.5,
                color=theme.text,
                fontweight="bold",
            )
        _title(
            ax,
            theme,
            "Biden's share of coverage vs his share in the polls",
            "Biden's share of the two candidates' articles (7-day) and of their combined poll support",
        )
        fig.savefig(path, dpi=200)


def _interval_dots(
    ax: Axes,
    theme: Theme,
    labels: list[str],
    values: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
) -> None:
    y = np.arange(len(labels))[::-1]
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.axvline(0, color=theme.baseline, linewidth=1)
    ax.hlines(y, lows, highs, color=theme.text_secondary, linewidth=2)
    ax.scatter(values, y, s=40, color=theme.text, zorder=3)
    for yi, v, lo in zip(y, values, lows, strict=True):
        if np.isnan(lo) and not np.isnan(v):
            ax.annotate(
                "no interval: too few days",
                (v, yi),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=theme.text_secondary,
                fontstyle="italic",
            )
    ax.set_yticks(y, labels)


def topics_by_candidate(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Per topic: Biden's share of his articles minus Sanders's, with 95% CI."""
    d = df[df["topic"] != -1].sort_values("difference")
    with _figure(theme, height=1.2 + 0.32 * len(d)) as (fig, ax):
        _interval_dots(
            ax,
            theme,
            d["name"].tolist(),
            100 * d["difference"].to_numpy(),
            100 * d["ci_low"].to_numpy(),
            100 * d["ci_high"].to_numpy(),
        )
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
        ax.set_xlabel(
            "Share of Biden's articles minus share of Sanders's (points)\n← more Sanders · more Biden →"
        )
        _title(
            ax,
            theme,
            "What each candidate's coverage was about",
            "Difference in topic share, with 95% interval; an interval crossing 0 means no clear difference",
        )
        fig.savefig(path, dpi=200)


def tone_by_phase(df: pd.DataFrame, theme: Theme, path: Path) -> None:
    """Biden's net tone minus Sanders's, per phase and overall, with 95% CI."""
    whole = df["phase"] == "Whole period"
    d = pd.concat([df[~whole], df[whole]])  # phases top to bottom in date order, then overall
    with _figure(theme, height=1.4 + 0.4 * len(d)) as (fig, ax):
        _interval_dots(
            ax,
            theme,
            d["phase"].tolist(),
            d["difference"].to_numpy(float),
            d["ci_low"].to_numpy(float),
            d["ci_high"].to_numpy(float),
        )
        ax.set_xlim(-2, 2)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.1f}" if v else "0")
        ax.set_xlabel(
            "Biden's net tone minus Sanders's   ← better for Sanders · better for Biden →"
        )
        _title(
            ax,
            theme,
            "Tone toward the two candidates, by phase of the race",
            "Net tone = share of positive sentences minus share of negative ones, with 95% interval",
        )
        fig.savefig(path, dpi=200)


Chart = Callable[[pd.DataFrame, Theme, Path], None]


def draw(chart: Chart, df: pd.DataFrame, out_dir: Path, name: str) -> list[Path]:
    """Draws one chart in both themes: <name>.png and <name>-dark.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme in THEMES:
        path = out_dir / (f"{name}.png" if theme is LIGHT else f"{name}-dark.png")
        chart(df, theme, path)
        paths.append(path)
    return paths
