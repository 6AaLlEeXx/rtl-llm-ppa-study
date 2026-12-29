"""The text-level data preparation, step by step, with a report of what every step did.

    load -> category -> filters + dedup -> categories off -> cross-leak removal -> shuffle -> subsample
         -> split (row / module / similarity) -> category sampling of the training rows

Every step is text-level, so every model (diffusion LM and its causal partner) gets the same rows. Each step
records how many rows it removed, per category and, for filters, per reason; ``Report.write`` saves this as
``report.json``, ``report.md`` and CSV files next to the cached splits (the trainer copies them into the run
folder). With the settings of the ``legacy_extended`` preset every new step is a no-op and the rows are exactly
those of the pipeline before these steps existed.

Rows get two extra columns: ``category`` (DeepRTL: line_level / functional / specs; "other" for other sources
or with ``data.deeprtl = null``) and ``direction`` (code2text / text2code; "" for other rows).
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from config import ADDED_SETTINGS

from . import cross_leak
from .codekeys import row_key
from .deeprtl import DEFAULTS as DEEPRTL_DEFAULTS
from .deeprtl import INSTRUCTIONS, classify, is_deeprtl, sample_train, settings
from .split import similarity_split
from .textrules import _stable_unit, is_stdcell, is_testbench, normalized_key


class Report:
    """What the preparation did: a list of steps (rows in / out, per category) plus CSV tables."""

    def __init__(self):
        self.steps: list[dict] = []
        self.tables: dict[str, tuple[list[str], list[tuple]]] = {}
        self.notes: list[str] = []

    def step(self, name: str, before: list[str], after: list[str], **extra) -> None:
        """Record one step from the categories of the rows before and after it."""
        b, a = Counter(before), Counter(after)
        self.steps.append({"step": name, "rows_in": len(before), "rows_out": len(after),
                           "removed_per_category": {c: b[c] - a[c] for c in sorted(b) if b[c] != a[c]},
                           "rows_per_category": dict(sorted(a.items())), **extra})
        print(f"[data] {name}: {len(after):,} / {len(before):,} rows")

    def note(self, text: str) -> None:
        print(f"[data] note: {text}")
        self.notes.append(text)

    def write(self, folder: Path) -> None:
        """``report.json``, ``report.md`` and one CSV per table in ``folder``."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report.json").write_text(json.dumps({"steps": self.steps, "notes": self.notes}, indent=2))
        for name, (header, rows) in self.tables.items():
            with open(folder / f"{name}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        md = ["# Data preparation report", "", "| step | rows in | rows out | removed per category |", "|---|---:|---:|---|"]
        for s in self.steps:
            rem = ", ".join(f"{c} {n:,}" for c, n in s["removed_per_category"].items()) or "-"
            md.append(f"| {s['step']} | {s['rows_in']:,} | {s['rows_out']:,} | {rem} |")
        for s in self.steps:
            extra = {k: v for k, v in s.items() if k not in ("step", "rows_in", "rows_out", "removed_per_category")}
            md += ["", f"## {s['step']}", "", "```json", json.dumps(extra, indent=2), "```"]
        if self.notes:
            md += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        if self.tables:
            md += ["", "Tables: " + ", ".join(f"`{n}.csv`" for n in self.tables)]
        (folder / "report.md").write_text("\n".join(md) + "\n")


# steps
class UndeclaredDeepRTL(SystemExit):
    """A source with DeepRTL's rows that the config does not declare as DeepRTL."""


def check_undeclared_deeprtl(ds, spec: dict, dcfg: dict) -> None:
    """Stop when a source that is not declared DeepRTL (e.g. a local copy given only by ``path``) has DeepRTL's
    instructions while ``data.deeprtl`` selects something: its rows would silently skip the selection (line rows
    kept, no fractions / curriculum). With every category at 1.0 and no curriculum it makes no difference."""
    neutral = ADDED_SETTINGS["data.deeprtl"]                 # every row, no curriculum: the same as no categories
    if is_deeprtl(spec) or len(ds) == 0 or settings(dcfg) in (None, settings({"deeprtl": neutral})):
        return
    sample = ds.select(range(min(len(ds), 2000)))["prompt"]
    known = sum(p.split("\n\n", 1)[0].strip() in INSTRUCTIONS for p in sample)
    if known > len(sample) / 2:
        name = spec.get("path", spec.get("hf_id"))
        raise UndeclaredDeepRTL(
            f"[data] source {name}: {known} of {len(sample)} rows start with a DeepRTL instruction, but the source is "
            "not declared as DeepRTL, so data.deeprtl (categories, curriculum) would not apply to it. Write it as "
            f'{{"registry": "deeprtl", "path": "{name}"}}, or set data.deeprtl = null to use it without categories.')


def categorize(ds, spec: dict, deeprtl_on: bool):
    """Add ``category`` / ``direction`` columns (DeepRTL rows classified by their instruction)."""
    if deeprtl_on and is_deeprtl(spec):
        cd = [classify(p) for p in ds["prompt"]]
        cats, dirs = [c for c, _ in cd], [d for _, d in cd]
    else:
        cats, dirs = ["other"] * len(ds), [""] * len(ds)
    return ds.add_column("category", cats).add_column("direction", dirs)


def filter_reasons(prompts: list[str], responses: list[str], dcfg: dict, seed: int) -> list[str]:
    """Why each row is dropped by the filters ("" = kept): the rules of the pipeline before (see README)."""
    fcfg = dcfg["filters"]
    out = []
    for p, r in zip(prompts, responses):
        text = p + "\n" + r
        if len(r.strip()) < fcfg.get("min_chars", 0):
            out.append("short_response")
        elif dcfg.get("max_chars") and len(text) > dcfg["max_chars"]:
            out.append("max_chars")
        elif fcfg.get("drop_testbenches") and is_testbench(text):
            out.append("testbench")
        elif is_stdcell(text) and _stable_unit(text, seed) >= fcfg.get("stdcell_keep_prob", 1.0):
            out.append("stdcell")
        else:
            out.append("")
    dedup = fcfg.get("dedup", "none")
    if dedup != "none":                                       # first occurrence among the rows still kept
        seen = set()
        for i, (p, r) in enumerate(zip(prompts, responses)):
            if out[i]:
                continue
            k = (hashlib.md5((p + "\x00" + r).encode()).hexdigest() if dedup == "exact"
                 else normalized_key(p + "\x00" + r))
            if k in seen:
                out[i] = "duplicate"
            seen.add(k)
    return out


def clean(ds, dcfg: dict, seed: int, report: Report):
    """Filters and deduplication, with the reason of every removal counted per category."""
    reasons = filter_reasons(ds["prompt"], ds["response"], dcfg, seed)
    cats = ds["category"]
    keep = [i for i, r in enumerate(reasons) if not r]
    per = Counter((r, c) for r, c in zip(reasons, cats) if r)
    by_reason = {}
    for (r, c), n in sorted(per.items()):
        by_reason.setdefault(r, {})[c] = n
    report.step("filters", cats, [cats[i] for i in keep], removed_per_reason=by_reason)
    return ds if len(keep) == len(ds) else ds.select(keep)


def deeprtl_settings(dcfg: dict, specs: list[dict], report: Report) -> dict | None:
    """The validated ``data.deeprtl`` settings; stops when they are set but no source is DeepRTL."""
    s = settings(dcfg)
    if s is None or any(is_deeprtl(sp) for sp in specs):
        return s
    neutral = ADDED_SETTINGS["data.deeprtl"]
    plain = {k: s[k] for k in DEEPRTL_DEFAULTS}
    if plain not in ({k: DEEPRTL_DEFAULTS[k] for k in DEEPRTL_DEFAULTS}, neutral):
        raise SystemExit(f"data.deeprtl is set to {dcfg['deeprtl']}, but no source is DeepRTL (sources: "
                         f"{[sp.get('hf_id', sp.get('path')) for sp in specs]}); remove the setting or add the source")
    report.note("no DeepRTL source: data.deeprtl (categories, curriculum) does not apply")
    return None


def drop_off_categories(ds, s: dict | None, report: Report):
    """Remove the DeepRTL categories with fraction 0 (from training and validation)."""
    if s is None:
        return ds
    cats = ds["category"]
    off = {c for c, f in s["categories"].items() if f == 0}
    keep = [i for i, c in enumerate(cats) if c not in off]
    report.step("categories off", cats, [cats[i] for i in keep], off=sorted(off))
    return ds if len(keep) == len(ds) else ds.select(keep)


def keys_of(ds) -> tuple[list[str], list[str | None]]:
    """Group key and module text of every row (``codekeys.row_key``)."""
    out = [row_key(p, r, c, d) for p, r, c, d in zip(ds["prompt"], ds["response"], ds["category"], ds["direction"])]
    return [k for k, _ in out], [m for _, m in out]


def remove_cross_leaks(ds, dcfg: dict, report: Report):
    """``data.cross_leak``: drop near-copies of the evaluation designs (off with ``targets: {}``)."""
    s = cross_leak.settings(dcfg)
    if not s["targets"]:
        report.note("data.cross_leak.targets is empty: training rows were NOT checked against evaluation designs")
        return ds
    keys, mods = keys_of(ds)
    kept, rep, pairs = cross_leak.remove_leaks(keys, mods, s)
    cats = ds["category"]
    report.step("cross-leak removal", cats, [cats[i] for i in kept], **rep)
    report.tables["cross_leak_pairs"] = (["group_key", "target", "design", "jaccard"],
                                         [(k[:40], t, d, j) for k, t, d, j in pairs])
    return ds if len(kept) == len(ds) else ds.select(kept)


def split(ds, dcfg: dict, seed: int, report: Report):
    """Train / validation split by ``data.split_by`` (row / module / similarity)."""
    how = dcfg.get("split_by", "row")
    if not 0 < dcfg["val_fraction"] < 1:
        raise SystemExit(f"data.val_fraction = {dcfg['val_fraction']}: a share in (0, 1) is needed")
    if how == "similarity" and not (0 < dcfg["split_threshold"] <= 1 and dcfg["split_min_tokens"] >= 1):
        raise SystemExit(f"data.split_threshold must be in (0, 1] and data.split_min_tokens >= 1, got "
                         f"{dcfg['split_threshold']} and {dcfg['split_min_tokens']}")
    cats = ds["category"]
    n_val = max(1, int(len(ds) * dcfg["val_fraction"]))
    if how in ("similarity", "module"):                        # "module": the same without the purge
        keys, mods = keys_of(ds)
        threshold = dcfg["split_threshold"] if how == "similarity" else float("inf")
        tr, va, drop, rep, pairs = similarity_split(keys, mods, dcfg["val_fraction"], threshold,
                                                    dcfg["split_min_tokens"], seed)
        report.step(f"split ({how})", cats, [cats[i] for i in tr + va], **rep,
                    val_rows_per_category=dict(Counter(cats[i] for i in va)))
        if how == "similarity":
            report.tables["split_purge"] = (["train_group_key", "val_group_key", "jaccard"],
                                            [(a[:40], b[:40], j) for a, b, j in pairs])
        return ds.select(tr), ds.select(va)
    else:                                                      # the last n_val rows (already shuffled)
        parts = ds.train_test_split(test_size=n_val, shuffle=False)
        train, val = parts["train"], parts["test"]
    report.step(f"split ({how})", cats, cats, method=how, train_rows=len(train), val_rows=len(val),
                val_rows_per_category=dict(Counter(val["category"])))
    return train, val


def sample_categories(train, s: dict | None, seed: int, report: Report):
    """``data.deeprtl`` fractions / mix shares applied to the training rows."""
    if s is None:
        return train
    cats = train["category"]
    texts = [p + "\x00" + r for p, r in zip(train["prompt"], train["response"])]
    keep, rep = sample_train(cats, texts, s, seed)
    report.step("category sampling (train)", cats, [cats[i] for i in keep], **rep)
    return train if len(keep) == len(train) else train.select(keep)


def prepare(cfg: dict, load_source, source_spec) -> tuple:
    """All text-level steps; returns ``(train, val, report)`` (see the module docstring)."""
    from datasets import concatenate_datasets
    dcfg, seed = cfg["data"], cfg["seed"]
    report = Report()
    specs = [source_spec(s) for s in dcfg["sources"]]
    s = deeprtl_settings(dcfg, specs, report)
    parts = []
    for sp in specs:
        part = load_source(sp, dcfg["num_proc"])
        check_undeclared_deeprtl(part, sp, dcfg)
        parts.append(categorize(part, sp, s is not None))
    ds = concatenate_datasets(parts)
    report.step("load", [], ds["category"],
                sources={sp.get("hf_id", sp.get("path")): len(p) for sp, p in zip(specs, parts)})
    ds = clean(ds, dcfg, seed, report)
    ds = drop_off_categories(ds, s, report)
    ds = remove_cross_leaks(ds, dcfg, report)
    ds = ds.shuffle(seed=seed)
    if dcfg.get("subsample"):
        before = ds["category"]
        ds = ds.select(range(min(int(dcfg["subsample"]), len(ds))))
        report.step("subsample", before, ds["category"], subsample=dcfg["subsample"])
    train, val = split(ds, dcfg, seed, report)
    train = sample_categories(train, s, seed, report)
    report.step("final", [], train["category"], train_rows=len(train), val_rows=len(val),
                val_rows_per_category=dict(Counter(val["category"])))
    if len(val) == 0 or len(train) == 0:
        raise SystemExit(f"[data] the split left {len(train)} training and {len(val)} validation rows; "
                         "check data.val_fraction, data.subsample and data.deeprtl")
    missing = sorted(set(train["category"]) - set(val["category"]))
    if missing:                                               # per-category validation would silently lack them
        raise SystemExit(f"[data] validation has no rows of {missing} (validation rows per category: "
                         f"{dict(Counter(val['category']))}); raise data.val_fraction or data.subsample")
    return train, val, report


def text_key_additions(dcfg: dict) -> dict:
    """The new settings that change the text splits, for the text cache key: only those that differ from
    their value before they existed (``ADDED_SETTINGS``), so caches of old configs keep their names."""
    out = {}
    if dcfg.get("split_by", "row") == "similarity":
        out["split_threshold"], out["split_min_tokens"] = dcfg["split_threshold"], dcfg["split_min_tokens"]
    if dcfg.get("split_by", "row") == "module":
        out["module_grouping"] = 2                            # codekeys grouping, random group order (split.py)
    d = dcfg.get("deeprtl", ADDED_SETTINGS["data.deeprtl"])
    if d != ADDED_SETTINGS["data.deeprtl"]:
        out["deeprtl"] = settings(dcfg)
    cl = cross_leak.settings(dcfg)
    if cl["targets"]:
        out["cross_leak"] = cross_leak.fingerprint(cl)
    if out:
        out["prepare_version"] = 2                           # 2: DeepRTL code read by position (codekeys.py)
    return out


NEW_DATA_KEYS = ("split_threshold", "split_min_tokens", "deeprtl", "cross_leak")


def legacy_view(dcfg: dict) -> dict:
    """``data`` without the settings added later (``NEW_DATA_KEYS``), plus ``text_key_additions``: the form
    the tokenized cache key is built from, so old configs keep their tokenized caches."""
    out = {k: v for k, v in dcfg.items() if k not in NEW_DATA_KEYS}
    extra = text_key_additions(dcfg)
    if extra:
        out["_added"] = extra
    return out
