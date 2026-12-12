"""Regenerate ``dataset_manifest.json`` after an intentional dataset update.

Run from ``code/``: ``uv run python -m tests.integration.make_dataset_manifest``
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from campaign_agent.paths import dataset_dir

MANIFEST_PATH = Path(__file__).with_name("dataset_manifest.json")
HASHED_SUFFIXES = {".sqlite", ".csv", ".md"}
SKIPPED_DIRS = {"media"}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_files(root: Path) -> list[Path]:
    """Every hashed non-media file, sorted for a stable manifest."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in HASHED_SUFFIXES
        and not SKIPPED_DIRS.intersection(p.relative_to(root).parts)
    )


def build_manifest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256_of(p) for p in dataset_files(root)}


def main() -> None:
    manifest = build_manifest(dataset_dir())
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(manifest)} entries to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
