"""Reading multi-file RTL designs and cutting them into model-sized chunks.

Expected layout (as in github.com/NZheludkov/RTL-Dataset)::

    designs/<name>/config.tcl     # contains: set top_level "<top module>"
    designs/<name>/rtl/**/*.v, *.sv

All Verilog / SystemVerilog source files (``SOURCE_SUFFIXES``) of a design are concatenated in sorted
path order, each preceded by ``// file: <relative path>``. (Until October 2026 only ``.v`` files were
read, so RTL-Dataset's MC6803_gen2, written in SystemVerilog, was skipped: 61 instead of 62 designs.)

Module-aware chunking
---------------------
The text is cut into *units*: one unit per ``module ... endmodule``, together
with the text before it (file header, includes, comments, defines). Units are
packed greedily, in order, into chunks of at most ``max_tokens`` tokens, so a
module is never split while it fits into one chunk. A unit that is too large
on its own is cut into windows that are all exactly ``max_tokens`` long; the
number of windows is the smallest one that leaves at least ``min_overlap``
tokens of overlap between neighbours, and the windows are spread evenly, so
the overlap is no larger than needed. If the unit is too large only because
of its leading text, that text becomes a unit of its own first.

Every chunk remembers which source lines it covers (used for Yosys weights).
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MODULE = re.compile(r"^\s*(?:macro)?module\s+([A-Za-z_][\w$]*)")
_ENDMODULE = re.compile(r"\bendmodule\b")


SOURCE_SUFFIXES = (".v", ".sv")       # Verilog and SystemVerilog sources (headers are only `include-d)

@dataclass
class Design:
    """One multi-file RTL design.

    Attributes:
        name: folder name, e.g. "ac97_top".
        rtl_dir: folder that holds the ``.v`` files (``<design>/rtl``).
        files: the ``.v`` files used, in sorted order.
        top: top module from ``config.tcl`` (None if absent).
        text: all files concatenated, each preceded by ``// file: <path>``.
    """
    name: str
    rtl_dir: Path
    files: list[Path]
    top: str | None
    text: str = ""


@dataclass
class Chunk:
    """A piece of a design that is embedded on its own.

    Attributes:
        ids: code token ids (at most ``rtl.chunk_tokens``).
        line_start, line_end: the source lines it covers in ``Design.text``
            (end exclusive); used to map Yosys weights onto chunks.
        meta: ``{"split": True}`` for windows of a module too big for one chunk.
    """
    ids: list[int]
    line_start: int
    line_end: int          # exclusive
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- reading

def read_top(design_dir: Path) -> str | None:
    """Top module name from ``<design>/config.tcl`` (``set top_level "name"``), or None."""
    cfg = design_dir / "config.tcl"
    if cfg.exists():
        m = re.search(r'set\s+top_level\s+"?([\w$]+)"?', cfg.read_text(errors="ignore"))
        if m:
            return m.group(1)
    return None


def load_design(design_dir: Path, exclude: list[str], dedupe_identical: bool = True) -> Design:
    """Read one design folder into a ``Design``.

    Args:
        design_dir: ``<designs>/<name>`` with an ``rtl/`` sub-folder (or the
            ``.v`` files directly) and optionally ``config.tcl``.
        exclude: file names to skip (default ``latch_map.v``, a Yosys techmap
            that is identical in every RTL-Dataset design).
        dedupe_identical: skip files whose bytes equal an earlier file (e.g. the
            same file copied into ``include/``).

    Returns:
        The ``Design`` with its concatenated ``text`` (``files`` may be empty).
    """
    rtl_dir = design_dir / "rtl" if (design_dir / "rtl").is_dir() else design_dir
    files, seen = [], set()
    sources = (p for p in rtl_dir.rglob("*") if p.is_file() and p.suffix in SOURCE_SUFFIXES)
    for f in sorted(sources, key=lambda p: str(p.relative_to(rtl_dir))):
        if f.name in exclude:
            continue
        digest = hashlib.md5(f.read_bytes()).hexdigest()
        if dedupe_identical and digest in seen:   # e.g. the same file copied into include/
            continue
        seen.add(digest)
        files.append(f)
    parts = [f"// file: {f.relative_to(rtl_dir)}\n{f.read_text(errors='ignore').rstrip()}\n" for f in files]
    return Design(design_dir.name, rtl_dir, files, read_top(design_dir), "\n".join(parts))


def module_spans(text: str) -> list[tuple[str, int, int]]:
    """Find every ``module ... endmodule`` in a text.

    Comments are blanked first (keeping line breaks), so ``module`` inside a
    comment is ignored and line numbers stay aligned with ``text``.

    Args:
        text: Verilog source (e.g. ``Design.text``).

    Returns:
        List of ``(module_name, first_line, last_line + 1)`` in source order.

    Used by: module-aware chunking and Yosys chunk weights.
    """
    clean = _COMMENTS.sub(lambda m: "\n" * m.group().count("\n"), text)
    spans, current, start = [], None, 0
    for i, line in enumerate(clean.split("\n")):
        m = _MODULE.match(line)
        if m and current is None:
            current, start = m.group(1), i
        if current is not None and _ENDMODULE.search(line):
            spans.append((current, start, i + 1))
            current = None
    return spans


# --------------------------------------------------------------------------- chunking

def _units(text: str, n_lines: int) -> list[tuple[int, int, int]]:
    """Cut a design into units: the text before a module plus the module.

    Args:
        text: the design text.
        n_lines: its number of lines.

    Returns:
        List of ``(start, module_start, end)`` line ranges, in order; text after
        the last module is appended to the last unit, and a text without modules
        is a single unit ``(0, 0, n_lines)``.
    """
    spans = module_spans(text)
    if not spans:
        return [(0, 0, n_lines)]
    units, prev_end = [], 0
    for _, s, e in spans:
        units.append((prev_end, s, e))
        prev_end = e
    last = units[-1]
    units[-1] = (last[0], last[1], n_lines)
    return units


def _windows(ids: list[int], token_line: list[int], max_tokens: int, min_overlap: int) -> list[Chunk]:
    """Cut a too-long unit into evenly spread, full-size, overlapping windows.

    Uses the smallest number of windows n such that neighbours overlap by at
    least ``min_overlap`` tokens, all exactly ``max_tokens`` long, with start
    offsets spread evenly from 0 to ``len(ids) - max_tokens``.

    Args:
        ids: token ids of the unit.
        token_line: source line of every token (same length as ``ids``).
        max_tokens: window length.
        min_overlap: minimum overlap between neighbouring windows.

    Returns:
        List of ``Chunk`` with ``meta = {"split": True}``.
    """
    n_tok = len(ids)
    stride = max(1, max_tokens - min_overlap)
    n = 1 + math.ceil((n_tok - max_tokens) / stride)
    starts = [round(i * (n_tok - max_tokens) / (n - 1)) for i in range(n)]
    return [Chunk(ids[a:a + max_tokens], token_line[a], token_line[a + max_tokens - 1] + 1, {"split": True})
            for a in starts]


def chunk_design(text: str, tokenizer, max_tokens: int, min_overlap: int) -> list[Chunk]:
    """Module-aware chunking of a design (see the module docstring).

    Whole units (leading text + one module) are packed greedily, in order, into
    chunks of at most ``max_tokens`` tokens; a module is never split while it
    fits. A unit that is too big becomes full-size windows (``_windows``); if
    only its leading text makes it too big, that text becomes its own unit.

    Args:
        text: the design text.
        tokenizer: the model's tokenizer (lines are tokenized one by one).
        max_tokens: chunk size in code tokens (``rtl.chunk_tokens``).
        min_overlap: minimum window overlap (``rtl.min_overlap_tokens``).

    Returns:
        List of ``Chunk`` covering the whole text in order.
    """
    lines = text.split("\n")
    line_ids = tokenizer([line + "\n" for line in lines], add_special_tokens=False)["input_ids"]

    def span(a: int, b: int):
        """Token ids of lines [a, b) and the source line of every token."""
        ids, token_line = [], []
        for i in range(a, b):
            ids += line_ids[i]
            token_line += [i] * len(line_ids[i])
        return ids, token_line

    # units that fit, or are split into windows; leading text gets separated if it is the problem
    pieces: list[Chunk] = []
    for start, mod_start, end in _units(text, len(lines)):
        ids, tl = span(start, end)
        if len(ids) <= max_tokens:
            pieces.append(Chunk(ids, start, end))
            continue
        parts = [(start, mod_start), (mod_start, end)] if mod_start > start else [(start, end)]
        if len(parts) == 2 and len(span(mod_start, end)[0]) > max_tokens:
            parts = [(start, end)]                 # the module itself is too big: window the whole unit
        for a, b in parts:
            ids, tl = span(a, b)
            if not ids:
                continue
            pieces += [Chunk(ids, a, b)] if len(ids) <= max_tokens else _windows(ids, tl, max_tokens, min_overlap)

    # greedy packing of whole pieces, in order; windows are always chunks of their own
    chunks: list[Chunk] = []
    for p in pieces:
        last = chunks[-1] if chunks else None
        if (last is not None and not last.meta.get("split") and not p.meta.get("split")
                and len(last.ids) + len(p.ids) <= max_tokens):
            last.ids += p.ids
            last.line_end = p.line_end
        else:
            chunks.append(Chunk(list(p.ids), p.line_start, p.line_end, dict(p.meta)))
    return [c for c in chunks if c.ids]
