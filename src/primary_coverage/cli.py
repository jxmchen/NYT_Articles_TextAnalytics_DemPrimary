"""Command line: `uv run pipeline <stage>`; see `uv run pipeline --help`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import pipeline
from .analyze.tone import verdict as tone_verdict
from .cache import DataIntegrityError, DownloadError
from .checks import CHECKS
from .config import PROJECT_ROOT


def _fetch(args: argparse.Namespace) -> int:
    only = args.only or list(pipeline.SOURCES)
    for name, path in pipeline.run_fetch(only, refresh=args.refresh).items():
        rows = len(pipeline.load(name))
        print(f"  {name:<14} {rows:>6} rows  -> {path.relative_to(PROJECT_ROOT)}")
    return 0


def _check(_: argparse.Namespace) -> int:
    failed = False
    for name, check in CHECKS.items():
        try:
            problems = check(pipeline.load(name))
        except FileNotFoundError as e:
            problems = [str(e)]
        print(f"  {'ok ' if not problems else 'FAIL'} {name}")
        for p in problems:
            print(f"       - {p}")
        failed = failed or bool(problems)
    return 1 if failed else 0


def _mentions(args: argparse.Namespace) -> int:
    if args.score:
        scores = pipeline.score_mentions()
        print(scores.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        labels = pipeline.MENTIONS_LABELS.relative_to(PROJECT_ROOT)
        print(f"\n  labels saved (without NYT text) to {labels}")
        return 0
    for name, path in pipeline.run_mentions().items():
        print(
            f"  {name:<18} {len(pipeline.load(name)):>6} rows  -> {path.relative_to(PROJECT_ROOT)}"
        )
    if args.sheet:
        path = pipeline.make_mentions_sheet(per_stratum=args.per_stratum)
        print(f"\n  hand-check sheet -> {path.relative_to(PROJECT_ROOT)}")
        print("  Fill in refers_to_candidate (yes/no), then run: uv run pipeline mentions --score")
    return 0


def _report(written: dict[str, Path]) -> None:
    for name, path in written.items():
        print(
            f"  {name:<18} {len(pipeline.load(name)):>6} rows  -> {path.relative_to(PROJECT_ROOT)}"
        )


def _attention(_: argparse.Namespace) -> int:
    _report(pipeline.run_attention())
    table = pipeline.load("attention_compare")
    whole = table[table["phase"] == "Whole period"]
    print("\n" + whole.to_string(index=False, float_format=lambda x: f"{x:.0f}"))
    return 0


def _topics(args: argparse.Namespace) -> int:
    try:
        written = pipeline.run_topics(check_stability=not args.no_stability)
    except ModuleNotFoundError as e:
        print(f"error: {e.name} is missing. Install the model packages: uv sync --group models")
        return 2
    _report(written)
    names = pipeline.TOPIC_NAMES.relative_to(PROJECT_ROOT)
    examples = pipeline.TOPIC_EXAMPLES.relative_to(PROJECT_ROOT)
    print(f"\n  Name the topics in {names} (typical articles: {examples})")
    return 0


def _tone(args: argparse.Namespace) -> int:
    try:
        if args.sheet:
            path = pipeline.make_tone_sheet(per_candidate=args.per_candidate)
            print(f"  labeling sheet -> {path.relative_to(PROJECT_ROOT)}")
            print("  Follow docs/tone_codebook.md, then run: uv run pipeline tone --compare")
            return 0
        if args.recheck:
            path = pipeline.make_tone_recheck()
            print(f"  re-check sheet -> {path.relative_to(PROJECT_ROOT)}")
            print("  Label it a day or more later, without looking at your first answers.")
            return 0
        if args.compare:
            _report(pipeline.compare_tone_models())
            table = pipeline.load("tone_agreement")
            print("\n" + table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
            name, k = pipeline.best_tone_model()
            print(f"\n  Best model: {name} (kappa {k:.2f}, {tone_verdict(k)})")
            print(
                "  Next: uv run pipeline tone  (scores every sentence; the LLM takes about 2 hours)"
            )
            return 0
        _report(pipeline.run_tone())
        print(
            "\n"
            + pipeline.load("tone_by_phase").to_string(
                index=False, float_format=lambda x: f"{x:.2f}"
            )
        )
    except ModuleNotFoundError as e:
        print(f"error: {e.name} is missing. Install the model packages: uv sync --group models")
        return 2
    return 0


def _outcomes(_: argparse.Namespace) -> int:
    written = pipeline.run_outcomes()
    _report(written)
    summary = pipeline.load("polling_error_summary")
    print("\n  Polling error (actual minus polls, Biden - Sanders margin, points):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    if "lead_lag" not in written:
        print("\n  Coverage comparisons skipped: run `uv run pipeline attention` first.")
    return 0


def _report_cmd(_: argparse.Namespace) -> int:
    from .report.build import FIGURES_DIR, RESULTS_FILE, build  # matplotlib: only when needed

    done, pending = build()
    print(f"  built: {', '.join(done) or 'nothing'}")
    if pending:
        print(f"  pending (inputs missing): {', '.join(pending)}")
    figs, results = FIGURES_DIR.relative_to(PROJECT_ROOT), RESULTS_FILE.relative_to(PROJECT_ROOT)
    print(f"  -> {figs}/ and {results}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pipeline", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download (once) and build the data tables")
    f.add_argument("--only", nargs="+", choices=pipeline.SOURCES, help="sources to fetch")
    f.add_argument("--refresh", action="store_true", help="download again even if cached")
    f.set_defaults(run=_fetch)
    c = sub.add_parser("check", help="run the data checks")
    c.set_defaults(run=_check)
    m = sub.add_parser("mentions", help="find candidate mentions; draw or score the hand check")
    m.add_argument("--sheet", action="store_true", help="also write the hand-check sheet")
    m.add_argument(
        "--per-stratum", type=int, default=25, help="checks per candidate and finder answer (25)"
    )
    m.add_argument("--score", action="store_true", help="score the filled-in hand-check sheet")
    m.set_defaults(run=_mentions)
    a = sub.add_parser("attention", help="coverage of each candidate over time")
    a.set_defaults(run=_attention)
    t = sub.add_parser("topics", help="topics of the coverage (needs: uv sync --group models)")
    t.add_argument("--no-stability", action="store_true", help="skip the re-runs with other seeds")
    t.set_defaults(run=_topics)
    tn = sub.add_parser("tone", help="tone toward each candidate (needs: uv sync --group models)")
    step = tn.add_mutually_exclusive_group()
    step.add_argument("--sheet", action="store_true", help="1. write the hand-labeling sheet")
    step.add_argument("--recheck", action="store_true", help="2. write the self-agreement sheet")
    step.add_argument(
        "--compare", action="store_true", help="3. compare both models with the labels"
    )
    tn.add_argument("--per-candidate", type=int, default=100, help="sentences per candidate (100)")
    tn.set_defaults(run=_tone)
    o = sub.add_parser("outcomes", help="coverage vs polls, results and fundraising")
    o.set_defaults(run=_outcomes)
    r = sub.add_parser("report", help="charts (docs/figures/) and full results (docs/results.md)")
    r.set_defaults(run=_report_cmd)
    args = parser.parse_args(argv)
    try:
        code: int = args.run(args)
    except (
        pipeline.MissingKeyError,
        DownloadError,
        DataIntegrityError,
        FileNotFoundError,
        ValueError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
