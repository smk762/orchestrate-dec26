"""The evaluator CLI makes no API call unless a spend cap is given with ``--judge live``."""

from __future__ import annotations

from pathlib import Path

import pytest

import campaign_agent.evaluate_cli as cli
from campaign_agent.config import Settings
from campaign_agent.evaluate_run import SpendCapRequiredError, run_evaluation
from campaign_agent.repository import Repository

pytestmark = pytest.mark.unit


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    monkeypatch.delenv(cli.SPEND_ENV, raising=False)

    class NoNetwork:
        def __init__(self, *a: object, **k: object) -> None:
            raise AssertionError("an API client was constructed")

    monkeypatch.setattr(cli, "AnthropicLLM", NoNetwork)
    requests = tmp_path / "requests.csv"
    requests.write_text("case_id\ncase_x\n", encoding="utf-8")
    usage = tmp_path / "usage.jsonl"
    usage.write_text("", encoding="utf-8")
    (tmp_path / "traces").mkdir()
    return {"requests": requests, "usage": usage, "traces": tmp_path / "traces", "tmp": tmp_path}


def argv(files: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--output", str(files["tmp"] / "output.csv"), "--requests", str(files["requests"]),
        "--traces", str(files["traces"]), "--usage", str(files["usage"]),
        "--report-dir", str(files["tmp"] / "rep"), *extra,
    ]  # fmt: skip


def test_live_without_a_cap_is_refused_before_any_call(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv(files, "--judge", "live")) == 2
    err = capsys.readouterr().err
    assert "spend cap" in err and "No call was made" in err and cli.SPEND_ENV in err
    assert cli.main(argv(files, "--judge", "live", "--max-spend-usd", "0")) == 2


def test_bad_env_cap_is_refused(
    files: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(cli.SPEND_ENV, "lots")
    assert cli.main(argv(files, "--judge", "live")) == 2
    assert "must be a number" in capsys.readouterr().err


def test_env_cap_is_accepted_up_to_the_missing_output(
    files: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Quiet:
        def __init__(self, *a: object, **k: object) -> None:
            pass

    monkeypatch.setattr(cli, "AnthropicLLM", Quiet)
    monkeypatch.setenv(cli.SPEND_ENV, "2.5")
    # the cap passed; the run then stops because output.csv does not exist
    assert cli.main(argv(files, "--judge", "live")) == 2


def test_missing_output_file_is_a_clear_error(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv(files)) == 2
    assert "cannot read output file" in capsys.readouterr().err


def test_library_refuses_live_without_a_cap(files: dict[str, Path]) -> None:
    with pytest.raises(SpendCapRequiredError):
        run_evaluation(
            requests_csv=files["requests"], output_csv=files["tmp"] / "o.csv",
            traces_dir=files["traces"], repo=Repository(files["tmp"]), settings=Settings(),
            judge_mode="live", llm=None,
        )  # fmt: skip
    with pytest.raises(ValueError, match="needs an LLM client"):
        run_evaluation(
            requests_csv=files["requests"], output_csv=files["tmp"] / "o.csv",
            traces_dir=files["traces"], repo=Repository(files["tmp"]), settings=Settings(),
            judge_mode="live", llm=None, max_spend_usd=1.0,
        )  # fmt: skip
    with pytest.raises(ValueError, match="judge mode"):
        run_evaluation(
            requests_csv=files["requests"], output_csv=files["tmp"] / "o.csv",
            traces_dir=files["traces"], repo=Repository(files["tmp"]), settings=Settings(),
            judge_mode="maybe",  # type: ignore[arg-type]
        )  # fmt: skip


def test_script_entry_point_runs(files: dict[str, Path]) -> None:
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "evaluation" / "main.py"
    done = subprocess.run(
        [sys.executable, str(script), *argv(files, "--judge", "live")],
        capture_output=True, text=True, check=False, cwd=files["tmp"],
    )  # fmt: skip
    assert done.returncode == 2 and "spend cap" in done.stderr


def test_require_all_flag_is_parsed() -> None:
    assert (
        not cli.build_parser()
        .parse_args(["--output", "o", "--requests", "r", "--traces", "t", "--usage", "u"])
        .require_all
    )
    assert (
        cli.build_parser()
        .parse_args(
            ["--output", "o", "--requests", "r", "--traces", "t", "--usage", "u", "--require-all"]
        )
        .require_all
    )
