"""Text rules shared by the data pipeline: comment-insensitive fingerprints, testbench and standard-cell tests,
and a text-fixed pseudo-random number for deterministic sampling. Pure text, no datasets (importable from
everywhere in mlops/data without import cycles; pipeline.py re-exports the names it always had).
"""
from __future__ import annotations

import hashlib
import re

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TESTBENCH = re.compile(r"\$(finish|stop)\b|\bmodule\s+\w+\s*(\(\s*\))?\s*;")


def normalized_key(text: str) -> str:
    """Fingerprint of a text that ignores comments and whitespace.

    Args:
        text: any Verilog / prompt text.

    Returns:
        MD5 hex digest of the text with ``//`` and ``/* */`` comments and all
        whitespace removed, so reformatted or re-commented copies collide.

    Used by: ``data.filters.dedup = "normalized"``.
    """
    t = re.sub(r"\s+", "", _COMMENT.sub("", text))
    return hashlib.md5(t.encode()).hexdigest()


def is_testbench(text: str) -> bool:
    """Simulation-only code: $finish/$stop or a module without ports.

    Testbenches are never synthesised, so they have no area/power/timing - the
    properties our embeddings target - and their descriptions describe stimulus,
    not circuits (see mlops/data/README.md, "Why these filters").
    """
    return bool(_TESTBENCH.search(text))


def is_stdcell(text: str) -> bool:
    """sky130 standard-cell wrappers / stubs: very numerous and nearly identical.

    Thousands of rows differ only in cell name or drive strength (and many are
    empty black boxes), so they skew the training mix and inflate metrics with
    trivial tokens; a deterministic 10 % is kept (see mlops/data/README.md).
    """
    return "sky130_fd_" in text


def _stable_unit(text: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) derived from a text.

    Args:
        text: the row text.
        seed: mixed into the hash so different seeds keep different subsets.

    Returns:
        A float in [0, 1). The same text always gets the same number, so
        sampling with it (e.g. keeping 10 % of sky130 stubs) selects the same
        rows for every model and every run.
    """
    return int(hashlib.md5(f"{seed}:{text}".encode()).hexdigest()[:8], 16) / 2**32
