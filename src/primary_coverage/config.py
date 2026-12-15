"""Study settings: the period, the candidates and where data lives."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # downloaded files, exactly as received (never committed)
INTERIM_DIR = DATA_DIR / "interim"  # cleaned tables (Parquet, never committed)
SHEETS_DIR = DATA_DIR / "sheets"  # hand-check sheets with NYT text (never committed)
LABELS_DIR = PROJECT_ROOT / "labels"  # hand labels without NYT text (committed)

# The month before Super Tuesday (March 3, 2020), as in the 2020 project. Inclusive.
STUDY_START = date(2020, 2, 1)
STUDY_END = date(2020, 3, 2)
# NYT timestamps are UTC; a story's "day" is the newsroom's day.
NEWSROOM_TZ = "America/New_York"


@dataclass(frozen=True)
class Candidate:
    key: str
    name: str
    #: The name as it appears in NYT "persons" keywords.
    nyt_person: str
    #: FEC candidate ID and 2020 principal campaign committee ID. (Biden's committee,
    #: "Biden for President" in 2020, was later renamed.)
    fec_candidate_id: str
    fec_committee_id: str
    #: The name as it appears in FiveThirtyEight's poll data.
    poll_name: str
    #: The column heading in the Wikipedia results table.
    results_name: str


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        key="biden",
        name="Joe Biden",
        nyt_person="Biden, Joseph R Jr",
        fec_candidate_id="P80000722",
        fec_committee_id="C00703975",
        poll_name="Joe Biden",
        results_name="Joe Biden",
    ),
    Candidate(
        key="sanders",
        name="Bernie Sanders",
        nyt_person="Sanders, Bernard",
        fec_candidate_id="P60007168",
        fec_committee_id="C00696948",
        poll_name="Bernard Sanders",
        results_name="Bernie Sanders",
    ),
)

USER_AGENT = (
    "primary-coverage/0.1 (non-commercial research; "
    "+https://github.com/jxmchen/NYT_Articles_TextAnalytics_DemPrimary)"
)


@dataclass(frozen=True)
class Event:
    day: date
    label: str
    kind: str  # "contest", "debate" or "dropout"


#: Key events in the study period, marked on charts and used to split it into phases.
EVENTS: tuple[Event, ...] = (
    Event(date(2020, 2, 3), "Iowa caucuses", "contest"),
    Event(date(2020, 2, 7), "Debate (Manchester, NH)", "debate"),
    Event(date(2020, 2, 11), "New Hampshire primary", "contest"),
    Event(date(2020, 2, 19), "Debate (Las Vegas)", "debate"),
    Event(date(2020, 2, 22), "Nevada caucuses", "contest"),
    Event(date(2020, 2, 25), "Debate (Charleston, SC)", "debate"),
    Event(date(2020, 2, 29), "South Carolina primary", "contest"),
    Event(date(2020, 3, 1), "Buttigieg drops out", "dropout"),
    Event(date(2020, 3, 2), "Klobuchar drops out, endorses Biden", "dropout"),
)
