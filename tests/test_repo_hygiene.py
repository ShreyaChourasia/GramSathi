"""Guards against silent repository mistakes.

Written after a real one: an unanchored `data/` line in .gitignore matched
`src/gramsaathi/data/` as well as the dataset directory, so the whole data
package was silently excluded from git. Everything still imported and every
test still passed, because the files were present on disk — the loss would only
have shown up on a fresh clone.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    ).stdout


def _in_git_repo() -> bool:
    return (REPO_ROOT / ".git").exists()


SOURCE_DIRS = ("src", "tests", "scripts", "configs")


@pytest.mark.skipif(not _in_git_repo(), reason="not a git checkout")
def test_no_source_file_is_excluded_by_gitignore() -> None:
    """No file under a source directory may be ignored by .gitignore.

    Checks *ignored*, not merely untracked — a newly written file is legitimately
    untracked until you stage it, but a source file matching an ignore pattern is
    always a bug, and a silent one: it still imports and still passes tests
    locally, and only vanishes on a fresh clone.
    """
    ignored = [
        line
        for line in _git(
            "ls-files", "--others", "--ignored", "--exclude-standard", *SOURCE_DIRS
        ).splitlines()
        if "__pycache__" not in line and not line.endswith((".pyc", ".parquet"))
    ]

    assert not ignored, ".gitignore is excluding source files:\n  " + "\n  ".join(ignored)


@pytest.mark.skipif(not _in_git_repo(), reason="not a git checkout")
def test_dataset_directory_is_still_ignored(tmp_path: Path) -> None:
    """The other half: the DATA RULES exclusion must actually work."""
    probe = REPO_ROOT / "data" / "raw" / "_hygiene_probe.csv"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("probe\n", encoding="utf-8")
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(probe)],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, "data/ is NOT ignored — patient data could be committed"
    finally:
        probe.unlink(missing_ok=True)


@pytest.mark.skipif(not _in_git_repo(), reason="not a git checkout")
def test_no_dataset_file_has_ever_been_committed() -> None:
    """Belt and braces: nothing under data/ should be in the index at all."""
    committed = [line for line in _git("ls-files").splitlines() if line.startswith("data/")]
    assert not committed, f"dataset files are tracked by git: {committed}"
