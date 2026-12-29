"""Which code and libraries produced a result: recorded in ``results.json`` and every stage's ``done.json``.

The git commit of this repository, whether tracked files had uncommitted changes (then the commit alone does
not describe the code; both from ``mlops/code_version.py``), and the versions of Python and the numeric
libraries. Computed once per process.
"""
from __future__ import annotations

import platform
from functools import lru_cache
from importlib import metadata

from mlops.code_version import code_version

PACKAGES = ("torch", "transformers", "peft", "numpy")


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=None)
def provenance() -> dict:
    """``{"git_commit", "git_dirty", "python", "packages"}`` (git values None outside a git checkout)."""
    return {**code_version(), "python": platform.python_version(), "packages": {p: _version(p) for p in PACKAGES}}
