from pathlib import Path

import pytest

from primary_coverage import pipeline
from primary_coverage.cli import main


def test_missing_nyt_key_gives_a_helpful_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("NYT_API_KEY", "")
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)  # no .env here
    assert main(["fetch", "--only", "nyt"]) == 2
    err = capsys.readouterr().err
    assert "NYT_API_KEY is not set" in err
    assert ".env.example" in err


def test_optional_key_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("FEC_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    assert pipeline._key("FEC_API_KEY", default="DEMO_KEY") == "DEMO_KEY"


def test_load_explains_missing_tables(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="pipeline fetch"):
        pipeline.load("articles", tmp_path)
