"""Which version of this repository's code produced a result: the git commit, and whether tracked files had
uncommitted changes (then the commit alone does not describe the code). Recorded with embeddings
(``mlops/loading/weights.weights_summary``) and with PPA-kernel results (``ppa_kernel/run/provenance.py``).
"""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str | None:
    """Output of a git command in the repository, or None (git missing, not a checkout, error)."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@lru_cache(maxsize=None)
def code_version() -> dict:
    """``{"git_commit", "git_dirty"}`` (both None outside a git checkout). Computed once per process."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status)}
