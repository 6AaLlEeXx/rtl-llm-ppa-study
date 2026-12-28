"""Yosys-based importance weights for RTL chunks.

Why: a design embedding averaged uniformly over text chunks over-weights code
that produces little or no hardware (comments, defines, unused alternatives,
simulation helpers) and under-weights small modules that are instantiated
many times. We instead weight each chunk by how much of the *synthesised*
design it describes.

How:
1. ``synth`` the design with Yosys (generic, technology-independent cells),
   hierarchy kept, and read ``stat -json``.
2. For every module m: ``own(m)`` = its own cells (``metric``: all cells,
   flip-flops only, or combinational only; submodule instances excluded), and
   ``count(m)`` = how many times it is instantiated under the top module.
   Its contribution to the design is ``count(m) * own(m)``. Parameterised
   copies (``$paramod...``) are mapped back to their source module.
3. A module's contribution is spread evenly over the source lines of its
   ``module ... endmodule`` span; a chunk's weight is the sum over its lines
   (a line shared by overlapping chunks is split between them).
4. Weights go through ``transform`` (``linear`` | ``sqrt`` | ``log1p``; the
   concave ones keep one huge module from dominating), get ``smoothing`` x
   mean added so no chunk is ignored entirely, and are normalised to sum to 1.

Generic cell counts are a robust, technology-free proxy for area; they are
not a sign-off number. If Yosys fails on a design, the caller falls back to
token-count weights and records why.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .chunking import module_spans



def find_yosys(binary: str = "auto") -> str | None:
    """Locate a Yosys executable.

    Args:
        binary: ``rtl.yosys.binary``; "auto" tries ``yosys`` then
            ``yowasp-yosys`` (pip-installable WebAssembly build), anything else is
            looked up on PATH as given.

    Returns:
        Path of the executable, or None if not found.
    """
    if binary != "auto":
        return shutil.which(binary)
    return shutil.which("yosys") or shutil.which("yowasp-yosys")


def stage_design(rtl_dir: Path, files: list[Path], top: str | None, tmp: Path) -> list[str]:
    """Copy a design into a scratch folder and decide what Yosys should read (shared by all Yosys uses).

    * data files (``$readmemh`` .mif/.hex, ...) and every Verilog source are copied, so includes and
      memory initialisation files are found; form feeds (legal Verilog whitespace that Yosys rejects)
      become spaces;
    * files pulled in with `` `include`` by another file are not read on their own (reading both would
      nest a module inside a module);
    * files that only redefine modules defined by an earlier file (vendor black-box stubs next to the
      real module) are skipped, stubs (``*_bb``, ``*_stub``, ``*blackbox*``) last;
    * the file defining ``top`` is read first (some designs need its `` `define`` s first).

    Args:
        rtl_dir: folder the file paths are relative to.
        files: the design's Verilog files.
        top: top module name, or None.
        tmp: empty scratch folder.

    Returns:
        The ``read_verilog`` commands (with include paths), relative to ``tmp``.
    """
    rel = [f.relative_to(rtl_dir) for f in files]
    for f in Path(rtl_dir).rglob("*"):
        if not f.is_file():
            continue
        dst = tmp / f.relative_to(rtl_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in (".v", ".sv", ".vh", ".svh"):
            dst.write_text(f.read_text(errors="ignore").replace("\f", " "))
        elif f.stat().st_size < 20_000_000:
            shutil.copy(f, dst)
    for f, r in zip(files, rel):                         # files outside rtl_dir's tree cannot occur, but be safe
        if not (tmp / r).exists():
            (tmp / r).parent.mkdir(parents=True, exist_ok=True)
            (tmp / r).write_text(f.read_text(errors="ignore").replace("\f", " "))
    included = set()
    for f in files:
        included |= {Path(x).name for x in re.findall(r'`include\s+"([^"]+)"', f.read_text(errors="ignore"))}
    srcs = [r for r in rel if r.name not in included] or rel
    srcs.sort(key=lambda r: bool(re.search(r"(_bb|blackbox|_stub)\b", r.stem)))
    defined, kept = set(), []
    for r in srcs:
        mods = set(re.findall(r"(?m)^\s*module\s+([A-Za-z_][\w$]*)", (tmp / r).read_text(errors="ignore")))
        if mods and mods <= defined:
            continue
        defined |= mods; kept.append(r)
    srcs = kept
    if top:
        first = [r for r in srcs if re.search(rf"\bmodule\s+{re.escape(top)}\b", (tmp / r).read_text(errors="ignore"))]
        srcs = first[:1] + [r for r in srcs if r not in first[:1]]
    incs = " ".join(f"-I{d}" for d in sorted({str(r.parent) for r in rel}))
    v = " ".join(str(r) for r in srcs if r.suffix != ".sv")
    sv = " ".join(str(r) for r in srcs if r.suffix == ".sv")
    return ([f"read_verilog {incs} {v}"] if v else []) + ([f"read_verilog -sv {incs} {sv}"] if sv else [])


def run_yosys(rtl_dir: Path, files: list[Path], top: str | None, binary: str, timeout_s: int) -> dict:
    """Synthesise a design to generic gates and return Yosys' ``stat -json``.

    Runs ``read_verilog`` (``-sv`` for ``.sv`` files, include paths = every file's
    folder), ``hierarchy -top``, ``synth -top`` and ``stat -json`` in a scratch
    directory with relative paths (this also works for the sandboxed
    WebAssembly build).

    Args:
        rtl_dir: folder the file paths are relative to.
        files: the design's Verilog files.
        top: top module name, or None for ``hierarchy -auto-top``.
        binary: Yosys executable (``find_yosys``).
        timeout_s: give up after this many seconds.

    Returns:
        The parsed JSON: ``{"modules": {name: {"num_cells_by_type": ..., ...}}, ...}``.

    Raises:
        RuntimeError: Yosys failed (message = last ERROR line).
        subprocess.TimeoutExpired: on timeout.
    """
    with tempfile.TemporaryDirectory(prefix="yosys_") as tmp:
        tmp = Path(tmp)
        script = stage_design(rtl_dir, files, top, tmp)
        script += [f"hierarchy -top {top}" if top else "hierarchy -auto-top",
                   "synth" + (f" -top {top}" if top else ""), "tee -q -o stat.json stat -json"]
        (tmp / "run.ys").write_text("\n".join(script) + "\n")
        res = subprocess.run([binary, "-q", "-s", "run.ys"], cwd=tmp, capture_output=True,
                             text=True, timeout=timeout_s)
        if res.returncode != 0 or not (tmp / "stat.json").exists():
            err = [l for l in (res.stdout + res.stderr).splitlines() if "ERROR" in l]
            raise RuntimeError(err[-1] if err else f"yosys exited with {res.returncode}")
        return json.loads((tmp / "stat.json").read_text())


def source_name(yosys_name: str) -> str:
    """Map a Yosys module name back to the Verilog module it came from.

    Yosys prefixes names with a backslash and names parameterised copies
    ``$paramod`` + backslash + name + parameters; both are reduced to the plain
    source name (e.g. a ``fifo`` instantiated with ``DEPTH=8`` -> ``fifo``).

    Args:
        yosys_name: a key of ``stats["modules"]``.

    Returns:
        The source module name.
    """
    name = yosys_name.lstrip("\\")
    if name.startswith("$paramod"):
        name = name.split("\\")[1]
    return name


def module_contributions(stats: dict, metric: str = "cells") -> dict[str, float]:
    """How much synthesised logic each source module contributes to the whole design.

    contribution(m) = (number of instances of m under the top module) x
    (m's own cells, excluding its sub-module instances), summed over
    parameterised copies of the same source module.

    Args:
        stats: ``run_yosys`` output.
        metric: which own cells count: "cells" (all), "flops" (flip-flops and
            latches) or "comb" (everything else).

    Returns:
        Dict source module name -> contribution (cell count).
    """
    modules = stats["modules"]

    def own(entry):
        """Own cells of one module per ``metric`` (sub-module instances excluded)."""
        by_type = entry.get("num_cells_by_type", {})
        cells = {t: n for t, n in by_type.items() if t not in modules}   # drop submodule instances
        flops = sum(n for t, n in cells.items() if "FF" in t or "LATCH" in t)
        total = sum(cells.values())
        return {"cells": total, "flops": flops, "comb": total - flops}[metric]

    children = {m: {c: n for c, n in e.get("num_cells_by_type", {}).items() if c in modules}
                for m, e in modules.items()}
    # top = the module nobody instantiates
    instantiated = {c for ch in children.values() for c in ch}
    tops = [m for m in modules if m not in instantiated]

    # instance counts by propagating down a topological order (DAG)
    order, seen = [], set()

    def visit(m):
        """Depth-first post-order walk of the instance hierarchy (children before parents)."""
        if m in seen:
            return
        seen.add(m)
        for c in children[m]:
            visit(c)
        order.append(m)
    for t in tops:
        visit(t)
    count = defaultdict(float, {t: 1.0 for t in tops})
    for m in reversed(order):           # parents before children
        for c, n in children[m].items():
            count[c] += count[m] * n

    contrib = defaultdict(float)
    for m, entry in modules.items():
        contrib[source_name(m)] += count[m] * own(entry)
    return dict(contrib)


def chunk_weights(text: str, chunk_line_ranges: list[tuple[int, int]], contrib: dict[str, float],
                  transform: str = "sqrt", smoothing: float = 0.05) -> np.ndarray:
    """Per-chunk importance weights from Yosys module contributions.

    Each module's contribution is spread evenly over the lines of its
    ``module ... endmodule`` span; a chunk's weight is the sum over its lines
    (lines shared by overlapping chunks are split between them). Then
    ``transform`` is applied, ``smoothing`` x mean is added so no chunk gets
    zero weight, and the weights are normalised.

    Args:
        text: the design text.
        chunk_line_ranges: ``(line_start, line_end)`` of every chunk.
        contrib: ``module_contributions`` output.
        transform: "linear", "sqrt" (default; one huge module cannot dominate)
            or "log1p".
        smoothing: fraction of the mean weight added to every chunk.

    Returns:
        [n_chunks] weights summing to 1.

    Raises:
        RuntimeError: if no synthesised logic maps onto the chunks.
    """
    n_lines = text.count("\n") + 1
    line_w = np.zeros(n_lines)
    spans = defaultdict(list)
    for name, s, e in module_spans(text):
        spans[name].append((s, e))
    for name, ranges in spans.items():          # a module defined twice shares its contribution
        size = sum(e - s for s, e in ranges)
        for s, e in ranges:
            line_w[s:e] += contrib.get(name, 0.0) / size
    cover = np.zeros(n_lines)
    for s, e in chunk_line_ranges:
        cover[s:e] += 1
    shared = line_w / np.maximum(cover, 1)
    w = np.array([shared[s:e].sum() for s, e in chunk_line_ranges])
    w = {"linear": w, "sqrt": np.sqrt(w), "log1p": np.log1p(w)}[transform]
    if w.sum() <= 0:
        raise RuntimeError("no synthesised logic maps onto the source chunks")
    w = w + smoothing * w.mean()
    return w / w.sum()
