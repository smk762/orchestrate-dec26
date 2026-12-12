"""Locate the repository root and the read-only ``dataset/`` directory.

Resolved relative to this file rather than the working directory so the agent,
the evaluator and the tests all agree no matter where they are launched from.
"""

from __future__ import annotations

import os
from pathlib import Path

DATASET_ENV_VAR = "ORCH_DATASET_DIR"

_PACKAGE_DIR = Path(__file__).resolve().parent


def code_dir() -> Path:
    """Return the ``code/`` directory, the root of everything that ships in code.zip."""
    return _PACKAGE_DIR.parent


def repo_root() -> Path:
    """Return the repository root (the parent of ``code/``)."""
    return code_dir().parent


def dataset_dir() -> Path:
    """Return the dataset directory, honouring ``ORCH_DATASET_DIR`` when it is set.

    The override exists because code.zip does not carry the dataset, so a
    graded run must be able to point at wherever the inputs were unpacked.
    """
    override = os.environ.get(DATASET_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "dataset"
