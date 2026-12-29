"""Leakage check: which target designs (also) appear in the training data?

Compares the Verilog modules of a target set with the modules in the training data of a config,
before embeddings of the target are used for evaluation. Two kinds of matches:

* exact: identical after removing comments and whitespace;
* near: MinHash / LSH over token 5-grams, confirmed with the exact Jaccard similarity >= ``--threshold``.

The training data is what the model actually saw: ``data.build_text_splits`` of the config (sources,
filters, ``max_chars``; train + validation). Without a config: mlops/configs/default.json,
i.e. DeepRTL only.

``--reference FILE`` checks against a model whose training data is one file instead, read as it is (no
filters, every row): RTLCoder's ``Resyn27k.json``. The file is JSON Lines (or one JSON list) of rows
``{"Instruction": str, "Response": str | [str, ...]}``; a row's text is its instruction plus its response(s),
as for config data (prompt + response). Any other row stops the run with its line number. Everything else
(targets, ``--dedup``, thresholds, outputs) is the same; the output folder is ``<target>__<file stem>``, and
``report.json`` records the file (path, sha256, rows) as the only source, so it is never mistaken for a
config's leakage run. Modules shorter than ``--min-tokens`` tokens are ignored (tiny modules such as a
2-input mux match by chance).

Training datasets from Hugging Face are kept as plain folders in ``--data-dir`` (default
``<data.cache_dir>/datasets/<org>__<name>/``). A dataset that is not there is downloaded there first
(``--no-download`` stops instead); a folder made by ``hf download ... --local-dir`` works as well.

``--dedup`` first groups near-duplicates *inside* the target set (code similarity >= ``--dedup-threshold``,
default 0.8; a duplicate of a duplicate joins the same group; the best-written copy is kept,
``--dedup-keep``) and
then reports leakage per group as well: a group leaks if any of its designs matches the training data.
Extra outputs: ``dedup.csv`` (id, group, size, kept, group leaked) and ``clean_dedup.txt`` (the kept
design of every group without leakage). The same grouping is used by ``cli.py embed --circuitnet --dedup``.

Targets: a CircuitNet 3.0 folder (its 2004 designs with PPA, see embedding/pipelines/circuitnet.py) or any
folder of ``.v`` files (one design per file, e.g. RTL-Dataset's designs folder: one per sub-folder).

    python tools/leakage.py data/circuitNetv3                               # against DeepRTL
    python tools/leakage.py data/circuitNetv3 llada_instruct.json           # against that config's data
    python tools/leakage.py data/circuitNetv3 --data-dir data/datasets      # datasets kept / downloaded there
    python tools/leakage.py data/circuitNetv3 --dedup                       # + duplicates inside CircuitNet
    python tools/leakage.py cache/RTL-Dataset/designs llada_instruct_mixdata.json --threshold 0.7
    python tools/leakage.py data/circuitNetv3 --reference path/to/Resyn27k.json --dedup   # RTLCoder's data

Writes ``<embeddings_dir>/leakage/<target>__<config or reference file stem>/``: ``report.json`` (summary and every design, with
its ``max_similarity``), ``pairs.csv`` (each module matched at ``--threshold`` or above), ``exclude.txt``
(designs with such a match: leave them out of evaluation) and ``levels.csv``: for every ``--levels`` value,
the share of designs (by their most similar module) and of modules whose best training match reaches it,
e.g. "similarity >= 0.95: 12 % of designs".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from embedding.rtl.similarity import LSHIndex, dedup_groups, keep_order, modules  # noqa: E402  (after sys.path)
from embedding.pipelines.options import add_dedup_options  # noqa: E402
from embedding.pipelines.circuitnet import id_order  # noqa: E402,F401  (CircuitNet ids by their number)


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


# With 16 LSH bands x 4 rows a training module with Jaccard similarity J becomes a candidate with
# probability 1 - (1 - J^4)^16: 0.99 at J = 0.7, 0.89 at 0.6, 0.64 at 0.5. Shares for levels below ~0.6
# therefore miss some matches (they are lower bounds); levels >= 0.7 are essentially exact.
LEVELS_NOTE = "shares for levels below 0.6 are lower bounds (MinHash/LSH finds such weak matches only sometimes)"

DATA_SUFFIXES = {".parquet", ".json", ".jsonl", ".csv", ".arrow", ".txt"}


def localize_sources(cfg: dict, data_dir: Path, download: bool) -> None:
    """Use a local copy of every Hugging Face dataset in ``data.sources``, downloading missing ones.

    Each ``hf_id`` source is expected in ``<data_dir>/<org>__<name>/`` (the dataset repository's files,
    as ``hf download`` saves them). If it is not there, it is downloaded (``download``) or the script
    stops with the command to do it. The source is then read from that folder, with the registry's
    prompt / response formatting and filters unchanged. Local ``path`` sources are left as they are.
    """
    from mlops.data.pipeline import _source_spec
    sources = []
    for src in cfg["data"]["sources"]:
        spec = _source_spec(src)
        if "hf_id" not in spec or Path(spec["hf_id"]).exists():
            sources.append(src)
            continue
        local = data_dir / spec["hf_id"].replace("/", "__")
        has_data = local.is_dir() and any(f.suffix in DATA_SUFFIXES and ".cache" not in f.parts for f in local.rglob("*"))
        if not has_data:
            if not download:
                raise SystemExit(f"{spec['hf_id']} not found in {local}. Download it with\n  hf download {spec['hf_id']} "
                                 f"--repo-type dataset --local-dir {local}\nor run without --no-download.")
            from huggingface_hub import snapshot_download
            print(f"[leakage] {spec['hf_id']} not found in {local} - downloading it there")
            try:
                snapshot_download(repo_id=spec["hf_id"], repo_type="dataset", local_dir=str(local))
            except Exception as e:  # noqa: BLE001 - no network, gated dataset, ...
                raise SystemExit(f"Could not download {spec['hf_id']} ({type(e).__name__}: {str(e)[:200]}). "
                                 f"Download it on a machine with access (hf download {spec['hf_id']} --repo-type "
                                 f"dataset --local-dir <folder>) and copy it to {local}")
        else:
            print(f"[leakage] {spec['hf_id']}: using the local copy in {local}")
        sources.append({**spec, "hf_id": str(local)})          # load_dataset reads a local folder like the hub
    cfg["data"]["sources"] = sources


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="CircuitNet 3.0 folder, or a folder of .v files")
    ap.add_argument("config", nargs="?", help="config whose training data to check against (default: DeepRTL only)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.sources='[\"deeprtl\",\"verigen\"]'")
    ap.add_argument("--threshold", type=float, default=0.8, help="Jaccard similarity of a near-duplicate")
    ap.add_argument("--min-tokens", type=int, default=30, help="ignore modules shorter than this")
    ap.add_argument("--levels", default="1.0,0.95,0.9,0.8,0.7,0.6",
                    help="similarity levels of the distribution table: %% of designs / modules whose best "
                         "match is at least each level (levels below ~0.6 are lower bounds, see LEVELS_NOTE)")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--data-dir", help="where the training datasets are expected, one sub-folder per dataset "
                                       "(<org>__<name>); default <data.cache_dir>/datasets")
    ap.add_argument("--no-download", action="store_true",
                    help="stop if a dataset is missing from --data-dir instead of downloading it")
    ap.add_argument("--reference", help="check against this training-data file instead of a config's data: "
                                        "RTLCoder's Resyn27k.json (JSON Lines of Instruction / Response rows), all rows")
    add_dedup_options(ap, "", "first group near-duplicates inside the target set (code similarity >= "
                      "--dedup-threshold), then report leakage per group: a group leaks if any of its designs does",
                      keep_note="; the kept one is only listed, the counts do not change")
    args = ap.parse_args(argv)
    try:
        level_values = sorted({float(x) for x in args.levels.split(",") if x.strip()}, reverse=True)
    except ValueError:
        ap.error(f"--levels {args.levels!r}: comma-separated numbers, e.g. 1.0,0.95,0.8")
    if not level_values or not all(0 < v <= 1 for v in level_values):
        ap.error(f"--levels {args.levels!r}: every level must be in (0, 1]")

    if args.reference and (args.config or args.overrides):
        ap.error("--reference replaces the config's training data: give either a config or --reference")

    from config import load_config
    from mlops.data.pipeline import build_text_splits
    cfg = load_config(args.config, args.overrides)               # with --reference: only the default folders
    target = Path(args.target)
    reference = Path(args.reference).expanduser().resolve() if args.reference else None
    tag = reference.stem if reference else cfg["_config_name"]
    out = Path(args.out or Path(cfg["embeddings_dir"]) / "leakage" / f"{target.name.replace(' ', '_')}__{tag}")
    out.mkdir(parents=True, exist_ok=True)

    designs = target_designs(target)                             # first, so a wrong path fails before loading data
    print(f"[leakage] target: {len(designs)} designs in {target}")
    if args.dedup:                                               # near-duplicates inside the target set
        group, kept = dedup_groups(designs, args.dedup_threshold, args.min_tokens,
                                   order=keep_order(designs, args.dedup_keep))
        print(f"[leakage] dedup at similarity >= {args.dedup_threshold}: {len(designs)} designs -> {len(kept)} groups")
    # ---- reference: every module of the training texts, indexed exactly and by LSH bands
    ref = LSHIndex()
    if reference:                                                # one file, every row (RTLCoder's Resyn27k)
        texts = reference_file_texts(reference)
        names = [f"file:{reference.name}"]
        ref_file = {"path": str(reference), "sha256": hashlib.sha256(reference.read_bytes()).hexdigest(), "rows": len(texts)}
        for t in texts:
            for _, toks in modules(t, args.min_tokens):
                ref.add(toks)
        n_rows = len(texts)
    else:                                                        # a config's training data, as the model saw it
        names = [str(s) if isinstance(s, str) else s.get("registry", s.get("hf_id", s.get("path"))) for s in cfg["data"]["sources"]]
        localize_sources(cfg, Path(args.data_dir or Path(cfg["data"]["cache_dir"]) / "datasets"), not args.no_download)
        train, val = build_text_splits(cfg)
        for split in (train, val):
            for r in split:
                for _, toks in modules(r["prompt"] + "\n" + r["response"], args.min_tokens):
                    ref.add(toks)
            print(f"[leakage] reference: {len(ref.sets):,} modules so far")
        n_rows = len(train) + len(val)
    print(f"[leakage] reference: {len(ref.sets):,} modules from {n_rows:,} training rows "
          f"({', '.join(map(str, names))})")

    # ---- targets: per design, its modules and their best match
    report, pairs, module_best = {}, [], []                      # module_best: best similarity of every module
    for name, text in designs.items():
        mods = modules(text, args.min_tokens)
        hits, bests = [], []
        for mod_name, toks in mods:
            sim, k = ref.best(toks)
            bests.append(sim)
            if " ".join(toks) in ref.exact:
                hits.append((mod_name, "exact", 1.0, k))
            elif sim >= args.threshold:
                hits.append((mod_name, "near", round(sim, 3), k))
        module_best += bests
        report[name] = {"modules": len(mods), "exact": sum(h[1] == "exact" for h in hits),
                        "near": sum(h[1] == "near" for h in hits), "leaked": bool(hits),
                        "max_similarity": round(max(bests), 4) if bests else None}
        pairs += [(name, *h) for h in hits]

    if args.dedup:                                               # a group leaks if any of its designs does
        members = defaultdict(list)
        for n in designs:
            members[group[n]].append(n)
        best = {g: max((report[n]["max_similarity"] or 0.0) for n in m) for g, m in members.items()}
        group_leaked = {g: any(report[n]["leaked"] for n in m) for g, m in members.items()}
        with open(out / "dedup.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "group", "group_size", "kept", "group_leaked", "group_max_similarity"])
            for n in sorted(designs, key=id_order):
                g = group[n]
                w.writerow([n, g, len(members[g]), int(n in set(kept)), int(group_leaked[g]), round(best[g], 4)])
        clean = [n for n in kept if not group_leaked[group[n]]]
        (out / "clean_dedup.txt").write_text("".join(n + "\n" for n in clean))

    leaked = sorted(n for n, r in report.items() if r["leaked"])
    checked = [n for n, r in report.items() if r["modules"]]
    # distribution: share of designs (by their best module) and of modules whose best match >= each level
    design_best = [r["max_similarity"] for r in report.values() if r["max_similarity"] is not None]
    levels = []
    for lv in level_values:
        nd, nm = sum(b >= lv for b in design_best), sum(b >= lv for b in module_best)
        levels.append({"level": lv, "designs": nd, "designs_pct": round(100 * nd / max(len(design_best), 1), 2),
                       "modules": nm, "modules_pct": round(100 * nm / max(len(module_best), 1), 2)})
        if args.dedup:
            ng = sum(b >= lv for b in best.values())
            levels[-1].update(groups=ng, groups_pct=round(100 * ng / max(len(best), 1), 2))
    summary = {"target": str(target), "config": None if reference else cfg["_config_name"], "sources": names,
               "threshold": args.threshold, "min_tokens": args.min_tokens,
               "designs": len(designs), "designs_with_modules": len(checked), "designs_leaked": len(leaked),
               "designs_fully_exact": sum(r["modules"] and r["exact"] == r["modules"] for r in report.values()),
               "reference_modules": len(ref.sets), "target_modules": len(module_best),
               "levels": levels, "levels_note": LEVELS_NOTE}
    if reference:
        summary["reference_file"] = ref_file
    if args.dedup:
        summary["dedup"] = {"threshold": args.dedup_threshold, "groups": len(kept),
                            "groups_leaked": sum(group_leaked.values()), "groups_clean": len(clean)}
    (out / "report.json").write_text(json.dumps({"summary": summary, "designs": report}, indent=2))
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "module", "kind", "jaccard", "reference_module_index"])
        w.writerows(pairs)
    (out / "exclude.txt").write_text("".join(n + "\n" for n in leaked))
    with open(out / "levels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(levels[0]) if levels else ["level"])
        w.writeheader()
        w.writerows(levels)
    print(f"[leakage] best training match per design ({len(design_best)} designs) and per module "
          f"({len(module_best)} modules):")
    print(f"[leakage]   {'similarity >=':>14} {'designs':>16} {'modules':>16}" + (f" {'dedup groups':>16}" if args.dedup else ""))
    for lv in levels:
        print(f"[leakage]   {lv['level']:>14.2f} {lv['designs_pct']:>7.2f} % ({lv['designs']:>5}) "
              f"{lv['modules_pct']:>7.2f} % ({lv['modules']:>5})"
              + (f" {lv['groups_pct']:>7.2f} % ({lv['groups']:>5})" if args.dedup else ""))
    if any(lv["level"] < 0.6 for lv in levels):
        print(f"[leakage]   note: {LEVELS_NOTE}")
    print(f"[leakage] {len(leaked)} / {len(checked)} designs share a module with the training data "
          f"({summary['designs_fully_exact']} entirely exact copies) -> {out}")
    if args.dedup:
        d = summary["dedup"]
        print(f"[leakage] after dedup: {d['groups']} groups, {d['groups_leaked']} with a design in the training data, "
              f"{d['groups_clean']} clean (their kept designs: clean_dedup.txt; all groups: dedup.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
