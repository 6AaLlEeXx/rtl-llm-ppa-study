"""Remove training rows whose code is a near-copy of a design we evaluate on (``data.cross_leak``).

    "cross_leak": {"targets": {"circuitnet": "data/circuitNetv3"}, "threshold": 0.8, "min_tokens": 30}

Every module of every target design (``embedding/rtl/targets.py``: a CircuitNet 3.0 folder or any folder of
``.v`` files) with at least ``min_tokens`` tokens is indexed. A training row is removed when any module of its
code (``codekeys.row_code``; the whole code when it has no complete module) has token 5-gram Jaccard
similarity >= ``threshold`` to a target module - and with it every row of the same group (the other direction
and the other description of that module). Line rows are removed when their line occurs only in removed modules. ``targets: {}`` turns this off.

A target folder that does not exist stops the run: a leak check must never pass because nothing was read.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from embedding.rtl.similarity import LSHIndex, modules

from .codekeys import code_units, module_lines

DEFAULTS = {"targets": {}, "threshold": 0.8, "min_tokens": 30}


class CrossLeakConfigError(SystemExit):
    """A ``data.cross_leak`` target that cannot be read."""


def settings(dcfg: dict) -> dict:
    """``data.cross_leak`` with defaults filled in (``targets`` {} = off)."""
    s = {**DEFAULTS, **(dcfg.get("cross_leak") or {})}
    if not isinstance(s["targets"], dict) or not all(isinstance(p, str) and p for p in s["targets"].values()):
        raise CrossLeakConfigError(f"data.cross_leak.targets must map a name to a folder, got {s['targets']!r}")
    if not 0 < s["threshold"] <= 1 or s["min_tokens"] < 1:
        raise CrossLeakConfigError(f"data.cross_leak: threshold must be in (0, 1] and min_tokens >= 1, got "
                                   f"{s['threshold']} and {s['min_tokens']}")
    return s


@lru_cache(maxsize=8)
def _designs(path: str) -> tuple[tuple[str, str], ...]:
    """(design id, Verilog) of a target folder, read once per process."""
    from embedding.rtl.targets import target_designs
    p = Path(path).expanduser()
    if not p.exists():
        raise CrossLeakConfigError(
            f"data.cross_leak.targets: {path} does not exist. The training data is checked against these designs "
            "so that no near-copy of an evaluation design is trained on. Point it to your copy (e.g. "
            "data.cross_leak.targets='{\"circuitnet\": \"/data/circuitNetv3\"}') or turn the check off with "
            "data.cross_leak.targets='{}' (then say so in any results).")
    designs = tuple(sorted(target_designs(p).items()))
    if not designs:
        raise CrossLeakConfigError(f"data.cross_leak.targets: no designs found in {path}")
    return designs


def fingerprint(s: dict) -> dict:
    """What the leak removal depends on, for the text cache key: settings and a hash of every target's designs."""
    out = {"threshold": s["threshold"], "min_tokens": s["min_tokens"], "targets": {}}
    for name, path in sorted(s["targets"].items()):
        h = hashlib.md5()
        for d, text in _designs(str(path)):
            h.update(d.encode() + b"\x00" + text.encode() + b"\x00")
        out["targets"][name] = h.hexdigest()[:12]
    return out


def remove_leaks(keys: list[str], mods: list[str | None], s: dict) -> tuple[list[int], dict, list[tuple]]:
    """Rows to keep after removing near-copies of the target designs.

    Args:
        keys: group key of every row (``codekeys.row_key``).
        mods: code of every row (``codekeys.row_key``; None for line rows and rows without code).
        s: ``settings(...)`` (non-empty ``targets``).

    Returns:
        ``(kept indices, report, pairs)``; a pair is ``(group key, target name, design id, jaccard)``, one per
        removed group (its best match).
    """
    index, owner = LSHIndex(), []
    for name, path in sorted(s["targets"].items()):
        for d, text in _designs(str(path)):
            for _, toks in modules(text, s["min_tokens"]):
                index.add(toks)
                owner.append((name, d))
    removed: dict[str, tuple] = {}
    done, compared, short = set(), 0, 0
    for k, code in zip(keys, mods):                    # once per group: its rows have the same code
        if code is None or k in done:
            continue
        done.add(k)
        units = [t for t in code_units(code) if len(t) >= s["min_tokens"]]
        if not units:
            short += 1
            continue
        compared += 1
        sim, n = max(index.best(t) for t in units)
        if sim >= s["threshold"]:
            removed[k] = (k, *owner[n], round(sim, 4))
    lines_removed, lines_kept, done = set(), set(), set()
    for k, m in zip(keys, mods):                       # lines of every module, for the line rows below
        if m and k not in done:
            done.add(k)
            (lines_removed if k in removed else lines_kept).update(module_lines(m))
    drop_lines = lines_removed - lines_kept
    kept, n_line = [], 0
    for i, k in enumerate(keys):
        if k in removed:
            continue
        if k.startswith("l:") and k[2:] in drop_lines:
            n_line += 1
            continue
        kept.append(i)
    per_target: dict[str, int] = {}
    for _, name, _, _ in removed.values():
        per_target[name] = per_target.get(name, 0) + 1
    report = {"targets": {n: str(p) for n, p in s["targets"].items()}, "threshold": s["threshold"],
              "min_tokens": s["min_tokens"], "target_modules": len(owner),
              "groups_compared": compared, "groups_not_compared_below_min_tokens": short,
              "rows_without_code_not_compared": sum(c is None and not k.startswith("l:") for k, c in zip(keys, mods)),
              "removed_groups": len(removed), "removed_groups_per_target": per_target,
              "removed_rows": len(keys) - len(kept), "removed_line_rows": n_line,
              "target_designs_matched": len({(p[1], p[2]) for p in removed.values()})}
    return kept, report, sorted(removed.values(), key=lambda p: -p[3])
