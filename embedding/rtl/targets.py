"""Verilog of a comparison set: the designs of a CircuitNet 3.0 / design folder, or the rows of a training file.

Used by ``tools/leakage.py`` (which designs of a target set appear in training data) and by the data
pipeline's leak removal (``data.cross_leak``: drop training rows whose module is a near-copy of a design we
evaluate on). Both read a set the same way:

* ``target_designs(folder)``: a CircuitNet 3.0 folder (its designs with PPA labels) or any folder of
  ``.v`` files (one design per sub-folder or per file) -> design id -> Verilog text;
* ``reference_file_texts(file)``: RTLCoder's ``Resyn27k.json`` format (JSON Lines or one JSON list of
  ``{"Instruction": str, "Response": str | [str, ...]}``) -> one text per row.

A path that is neither stops with an error: a leak check must never pass because nothing was read.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def target_designs(path: Path) -> dict[str, str]:
    """Design id -> Verilog text of the target set (CircuitNet 3.0 folder, or a folder of .v files)."""
    from embedding.pipelines.circuitnet import _rtl_file, find_root
    if not path.exists():
        raise SystemExit(f"{path}: no such folder")
    cn = find_root(path)
    if cn is not None:                                           # CircuitNet 3.0: the designs with PPA
        path, out = cn, {}
        for d in sorted(p for p in (path / "dataset" / "Final").iterdir() if p.is_dir()):
            f = _rtl_file(path, d.name)
            if f is not None:
                out[d.name] = f.read_text(errors="ignore")
        return out
    from embedding.rtl.chunking import SOURCE_SUFFIXES
    files = sorted(f for f in path.rglob("*") if f.is_file() and f.suffix in SOURCE_SUFFIXES)
    by_design = defaultdict(list)                                # RTL-Dataset style: one design per sub-folder
    for f in files:
        rel = f.relative_to(path).parts
        by_design[rel[0] if len(rel) > 1 else f.stem].append(f.read_text(errors="ignore"))
    if not by_design:
        raise SystemExit(f"{path}: neither a CircuitNet 3.0 folder (<folder>/dataset/Final/) nor a folder with .v files")
    return {k: "\n".join(v) for k, v in by_design.items()}


REFERENCE_KEYS = ("Instruction", "Response")           # RTLCoder's Resyn27k.json format


def reference_file_texts(path: Path) -> list[str]:
    """Training texts of a reference file (``--reference``): instruction + response(s) of every row.

    Args:
        path: JSON Lines file, or one JSON list, of ``{"Instruction": str, "Response": str | [str, ...]}``.

    Raises:
        SystemExit: the file is missing or empty, or a row is not in this format (its line / position is named).
    """
    if not path.is_file():
        raise SystemExit(f"--reference {path}: no such file")
    raw = path.read_text(encoding="utf-8")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:                                   # JSON Lines: one row per line
        rows, where = [], []
        for n, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"--reference {path}: line {n} is not JSON ({e.msg})") from None
                where.append(f"line {n}")
    else:
        if not isinstance(rows, list):
            raise SystemExit(f"--reference {path}: a JSON document that is not a list of rows")
        where = [f"item {i}" for i in range(len(rows))]
    if not rows:
        raise SystemExit(f"--reference {path}: no rows")
    texts = []
    for row, at in zip(rows, where):
        resp = row.get("Response") if isinstance(row, dict) else None
        if isinstance(resp, str):
            resp = [resp]
        ok = (isinstance(row, dict) and set(row) == set(REFERENCE_KEYS) and isinstance(row["Instruction"], str)
              and isinstance(resp, list) and len(resp) > 0 and all(isinstance(r, str) for r in resp))
        if not ok:
            got = sorted(row) if isinstance(row, dict) else type(row).__name__
            raise SystemExit(f"--reference {path}: {at} is not a row {{\"Instruction\": str, \"Response\": str or "
                             f"[str, ...]}} (got {got}); is this RTLCoder's Resyn27k.json format?")
        texts.append(row["Instruction"] + "\n" + "\n".join(resp))
    return texts
