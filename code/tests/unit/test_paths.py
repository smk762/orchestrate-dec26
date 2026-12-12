from __future__ import annotations

from pathlib import Path

import pytest

from campaign_agent.paths import DATASET_ENV_VAR, code_dir, dataset_dir, repo_root

pytestmark = pytest.mark.unit


def test_layout_is_relative_to_the_package() -> None:
    assert (code_dir() / "campaign_agent" / "paths.py").is_file()
    assert repo_root() == code_dir().parent


def test_default_dataset_dir_is_under_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATASET_ENV_VAR, raising=False)
    assert dataset_dir() == repo_root() / "dataset"


def test_env_var_overrides_dataset_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(DATASET_ENV_VAR, str(tmp_path))
    assert dataset_dir() == tmp_path.resolve()


def test_empty_env_var_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DATASET_ENV_VAR, "")
    assert dataset_dir() == repo_root() / "dataset"
