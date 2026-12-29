"""Seen / clean designs: joining the leakage tool's output to this run's near-duplicate groups.

``tools/leakage.py <CircuitNet> <base config> --dedup`` writes ``dedup.csv`` (the group of every design and
``group_leaked``: does any member of the group match the fine-tuning data) and ``report.json`` (the settings
of that check). A representative here is **seen** if its group is leaked, **clean** otherwise.

Representatives are mapped to their group by membership, never by "kept" ids: two dedup runs may keep
different copies of a group. Every way the leakage run can disagree with this run stops, because a wrong
seen / clean split would put training-data designs into validation and still "work":

* made without ``--dedup``, or with another dedup threshold or match threshold;
* checked against other training sources or other data settings (subsample, filters, seed, ...);
* other near-duplicate groups, or a design missing from its table.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_KEYS = ("sources", "max_chars", "subsample", "filters")      # what decides the training texts (+ seed)


def source_names(sources) -> list[str]:
    """Names of ``data.sources`` exactly as ``tools/leakage.py`` records them."""
    return [str(s) if isinstance(s, str) else str(s.get("registry", s.get("hf_id", s.get("path")))) for s in sources]


def read_leakage(leakage_dir: Path) -> tuple[dict, dict]:
    """``(summary, rows)`` of a leakage run: ``report.json``'s summary and ``dedup.csv`` by design id.

    Raises:
        SystemExit: the folder lacks either file.
    """
    report, table = leakage_dir / "report.json", leakage_dir / "dedup.csv"
    if not report.exists() or not table.exists():
        raise SystemExit(f"{leakage_dir}: no report.json / dedup.csv. Run the leakage check with dedup first:\n"
                         "  python tools/leakage.py <CircuitNet folder> <base config> --dedup")
    summary = json.loads(report.read_text())["summary"]
    rows = {r["id"]: r for r in csv.DictReader(table.open())}
    return summary, rows


def check_leakage_data(summary: dict, cfg: dict) -> None:
    """The leakage run must have checked the same training texts as the evaluated model was trained on.

    ``tools/leakage.py`` records only its config's name; that config is loaded (``mlops/configs/<name>.json``, or the
    base config itself when the names agree) and its data settings compared with the base config's.

    Raises:
        SystemExit: the config cannot be found, or its data settings differ.
    """
    from config import CONFIGS_DIR, load_config
    name = summary.get("config")
    if name == cfg.get("_config_name"):
        theirs = cfg
    elif name and (CONFIGS_DIR / f"{name}.json").exists():
        theirs = load_config(f"{name}.json")
    else:
        raise SystemExit(f"the leakage run used config {name!r}, which is not in mlops/configs/; rerun tools/leakage.py "
                         f"with the base config ({cfg.get('_config_name')})")
    diff = [k for k in DATA_KEYS if json.dumps(theirs["data"].get(k), sort_keys=True) != json.dumps(cfg["data"].get(k), sort_keys=True)]
    if theirs.get("seed") != cfg.get("seed"):
        diff.append("seed")
    if diff:
        raise SystemExit(f"the leakage run's config {name!r} selects other training texts than the base config "
                         f"(different {', '.join(diff)}); rerun tools/leakage.py with the base config")


def _check_settings(summary: dict, leakage_dir: Path, dedup: float, sources: list[str], threshold: float | None) -> None:
    """The leakage run's dedup threshold, match threshold and training sources equal this run's."""
    if "dedup" not in summary:
        raise SystemExit(f"{leakage_dir}: the leakage run was made without --dedup; rerun it with --dedup")
    if abs(summary["dedup"]["threshold"] - dedup) > 1e-12:
        raise SystemExit(f"{leakage_dir}: dedup threshold {summary['dedup']['threshold']} there, {dedup} here")
    if threshold is not None and abs(summary["threshold"] - threshold) > 1e-12:
        raise SystemExit(f"{leakage_dir}: matches counted at similarity >= {summary['threshold']} there, "
                         f"dataset.leakage_threshold = {threshold} here")
    if list(summary["sources"]) != list(sources):
        raise SystemExit(f"{leakage_dir}: checked against training sources {summary['sources']}, but the model was "
                         f"trained on {sources}; run tools/leakage.py with the base config")


def _check_groups(entries: list[dict], rows: dict, leakage_dir: Path, dedup: float) -> None:
    """Every design of this run is in the table, and the table's groups are exactly this run's groups."""
    members = [m for e in entries for m in e["group"]]
    missing = sorted(set(members) - set(rows))
    if missing:
        raise SystemExit(f"{leakage_dir}: {len(missing)} designs of this dataset are not in its dedup.csv "
                         f"(e.g. {missing[:3]}); is it the same CircuitNet folder?")
    theirs: dict[str, set] = {}
    for i, r in rows.items():
        theirs.setdefault(r["group"], set()).add(i)
    if {frozenset(e["group"]) for e in entries} != {frozenset(g) for g in theirs.values()}:
        raise SystemExit(f"{leakage_dir}: its near-duplicate groups differ from this run's (same threshold "
                         f"{dedup}); rerun tools/leakage.py --dedup with the current code and folder")


def join_leakage(entries: list[dict], leakage_dir: Path, dedup: float, sources: list[str],
                 threshold: float | None = None, cfg: dict | None = None) -> dict[str, bool]:
    """Seen flag of every representative: True if any member of its group matches the training data.

    Args:
        entries: ``dedup_index`` entries (``id``, ``group`` = all member ids).
        leakage_dir: output folder of ``tools/leakage.py --dedup``.
        dedup: this run's dedup threshold.
        sources: names of the training sources of the evaluated model (``data.sources``).
        threshold: the similarity that counts as a match (``dataset.leakage_threshold``); must equal the run's.
        cfg: the base config, to compare the leakage run's data settings (``check_leakage_data``).

    Raises:
        SystemExit: any mismatch listed in the module docstring.
    """
    summary, rows = read_leakage(leakage_dir)
    _check_settings(summary, leakage_dir, dedup, sources, threshold)
    if cfg is not None:
        check_leakage_data(summary, cfg)
    _check_groups(entries, rows, leakage_dir, dedup)
    seen = {}
    for e in entries:
        flags = {rows[m]["group_leaked"] == "1" for m in e["group"]}
        if len(flags) != 1:
            raise SystemExit(f"{leakage_dir}: group of {e['id']} has inconsistent group_leaked values")
        seen[e["id"]] = flags.pop()
    return seen
