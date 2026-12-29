"""The simple-feature experiment and its building blocks.

    python cli.py experiments --simple [config]        # the experiment: fit (if needed), extract all, validate, index
    python cli.py features fit [config]               # fit TokenFeatures on DeepRTL + VeriGen modules
    python cli.py features extract [config] [--extractors keywords,tokens,hw_regex,hw_yosys] [--only A,B]
    python cli.py features validate [config]          # regex vs Yosys agreement table on the designs

Settings live in the ``simple_features`` section of the config (see mlops/configs/default.json); dotted
overrides work as everywhere (``simple_features.tokens.top_k=256``).

Experiment outputs (``embeddings/experiments/inhouse/simple_features/``, like the embedding experiments)::

    README.md                                table: extractor -> description, dims, time, Yosys status
    experiment.json                          the same, machine-readable, plus settings
    all_designs.npz                          names + "<extractor>__features" / "<extractor>__feature_names"
    <extractor>/design_features.npz          names, features [designs x d], feature_names (+ yosys_ok)
    <extractor>/meta.json                    settings and per-design notes
    validation.md                            regex vs Yosys Spearman correlations

The fitted TokenFeatures lives in ``simple_features.out_dir`` (default ``features/token_features.pkl``),
like trained weights live in ``runs/``; ``cli.py features extract`` also writes there by default.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]                  # the repository root
sys.path.insert(0, str(ROOT))

from config import load_config  # noqa: E402

from .hardware_stats import HardwareStats  # noqa: E402
from .keyword_counts import KeywordCounts  # noqa: E402
from .token_features import TokenFeatures, extract_code  # noqa: E402

ALL = ["keywords", "tokens", "hw_regex", "hw_yosys"]


def _sf(cfg):
    return cfg["simple_features"]


def token_path(cfg) -> Path:
    p = _sf(cfg)["tokens"]["path"]
    return Path(_sf(cfg)["out_dir"]) / "token_features.pkl" if p in (None, "auto") else Path(p)


def training_texts(cfg) -> list[str]:
    """Code texts for fitting TokenFeatures: the configured sources through the repo's data
    pipeline (filters, dedup, train split); from every row, each side that contains Verilog."""
    from mlops.data import build_text_splits
    from mlops.data.pipeline import normalized_key
    tcfg = _sf(cfg)["tokens"]
    c = copy.deepcopy(cfg)
    c["data"]["sources"] = tcfg["train_sources"]
    c["data"].pop("mixture", None)                 # in configs of runs made while mixtures existed
    c["data"]["max_chars"] = tcfg["max_chars"]
    train, _ = build_text_splits(c)
    out, seen = [], set()
    for row in train:
        for side in (row["prompt"], row["response"]):
            code = extract_code(side) if side else None
            if code:
                k = normalized_key(code)
                if k not in seen:
                    seen.add(k); out.append(code)
    print(f"[features] {len(out):,} distinct code texts for fitting")
    return out


def fit_tokens(cfg) -> Path:
    """Fit TokenFeatures and save it."""
    t = _sf(cfg)["tokens"]
    ext = TokenFeatures(vocab_size=t["vocab_size"], top_k=t["top_k"], variance=t["variance"],
                        n_components=t["n_components"], module_weights=t["module_weights"], log_size=t["log_size"],
                        seed=cfg["seed"], yosys_binary=cfg["rtl"]["yosys"]["binary"],
                        yosys_timeout_s=_sf(cfg)["hardware"]["timeout_s"])
    ext.fit(training_texts(cfg), max_modules=t["max_modules"], bins=t["module_count_bins"],
            min_bin_share=t["min_bin_share"], num_proc=t["num_proc"])
    path = token_path(cfg)
    ext.save(path)
    (path.with_suffix(".json")).write_text(json.dumps({"fit_info": ext.fit_info, "settings": t}, indent=2))
    print(f"[features] saved {path}")
    return path


def build_extractors(cfg, names: list[str]) -> dict:
    """Instantiate the requested extractors (TokenFeatures is loaded, fitting it first if missing)."""
    h = _sf(cfg)["hardware"]
    exts = {}
    for n in names:
        if n == "keywords":
            exts[n] = KeywordCounts()
        elif n == "tokens":
            p = token_path(cfg)
            if not p.exists():
                print(f"[features] {p} not found -> fitting TokenFeatures first")
                fit_tokens(cfg)
            exts[n] = TokenFeatures.load(p)
            exts[n].module_weights = _sf(cfg)["tokens"]["module_weights"]
        elif n in ("hw_regex", "hw_yosys"):
            exts[n] = HardwareStats(backend=n.split("_")[1], hierarchy=h["hierarchy"],
                                    yosys_binary=cfg["rtl"]["yosys"]["binary"], timeout_s=h["timeout_s"],
                                    liberty=h["liberty"], alpha_fanout=h["alpha_fanout"],
                                    cache_dir=h["cache_dir"] or str(Path(cfg["data"]["cache_dir"]) / "sog"))
        else:
            raise SystemExit(f"unknown extractor {n!r}; choose from {ALL}")
        exts[n].exclude = tuple(cfg["rtl"]["exclude_files"])
    return exts


def load_designs(cfg, designs_dir=None, only=None):
    from embedding.pipelines.designs import designs_root, select_designs
    root = designs_root(cfg, designs_dir)
    designs = select_designs(cfg, root, only)              # the same designs as the embedding pipeline
    print(f"[features] {len(designs)} designs from {root}")
    return designs


def extract(cfg, names=None, designs_dir=None, only=None, out=None, combined_name="all_features.npz") -> dict:
    """Extract every requested feature set for every design and save them."""
    names = names or _sf(cfg)["extractors"]
    out = Path(out or _sf(cfg)["out_dir"])
    designs = load_designs(cfg, designs_dir, only)
    exts = build_extractors(cfg, names)
    combined = {"names": np.array([d.name for d in designs])}
    summary = {"designs": len(designs), "extractors": {}}
    for n, ext in exts.items():
        t0, rows, notes = time.time(), [], {}
        for i, d in enumerate(designs, 1):
            t1 = time.time()
            rows.append(ext._from_design(d))
            if n == "hw_yosys":                               # slow: show progress per design
                notes[d.name] = ext.last_notes
                status = "ok" if ext.last_notes.get("yosys_ok") else f"FAILED ({ext.last_notes.get('error')})"
                print(f"[features]   yosys {i}/{len(designs)} {d.name}: {status} {time.time() - t1:.1f}s", flush=True)
        X = np.array(rows, dtype=np.float64)
        fn = np.array(ext.feature_names())
        folder = out / n
        folder.mkdir(parents=True, exist_ok=True)
        extra = {}
        if n == "hw_yosys":
            extra["yosys_ok"] = X[:, -1].astype(bool)
        np.savez(folder / "design_features.npz", names=combined["names"], features=X, feature_names=fn, **extra)
        meta = {"extractor": n, "dim": int(X.shape[1]), "designs": len(designs), "seconds": round(time.time() - t0, 1),
                "settings": _sf(cfg), "notes": notes}
        if n == "tokens":
            meta["fit_info"] = ext.fit_info
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        combined[f"{n}__features"], combined[f"{n}__feature_names"] = X, fn
        ok = f", Yosys ok {int(extra['yosys_ok'].sum())}/{len(designs)}" if n == "hw_yosys" else ""
        summary["extractors"][n] = {"dims": int(X.shape[1]), "seconds": meta["seconds"],
                                    "yosys_ok": int(extra["yosys_ok"].sum()) if n == "hw_yosys" else None}
        print(f"[features] {n:9s} {X.shape[1]:>4} dims  {time.time() - t0:6.1f}s{ok} -> {folder}")
    np.savez(out / combined_name, **combined)
    print(f"[features] all extractors -> {out / combined_name}")
    return summary


def spearman(x, y) -> float:
    """Spearman rank correlation (average ranks for ties); NaN if a side is constant or too short."""
    def rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v)); r[order] = np.arange(len(v))
        for val in np.unique(v):                         # average ranks of ties
            idx = v == val
            r[idx] = r[idx].mean()
        return r
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


# regex estimate -> the SOG quantity it should track (adders are XOR-heavy, multipliers AND-heavy)
PAIRS = [("total_dff_bits", "sog_dff"), ("memory_bits", "memory_bits"), ("num_mul", "sog_and"),
         ("num_mux_branches", "sog_mux"), ("num_add_sub", "sog_xor"), ("num_logic_ops", "sog_nodes"),
         ("input_bits", "num_input_bits"), ("output_bits", "num_output_bits")]


def validate(cfg, designs_dir=None, only=None, out=None) -> Path:
    """Spearman correlation between regex estimates and Yosys SOG values over the designs."""
    out = Path(out or _sf(cfg)["out_dir"])
    designs = load_designs(cfg, designs_dir, only)
    exts = build_extractors(cfg, ["hw_regex", "hw_yosys"])
    R = np.array([exts["hw_regex"]._from_design(d) for d in designs])
    Y = np.array([exts["hw_yosys"]._from_design(d) for d in designs])
    rn = [n.split("/")[1] for n in exts["hw_regex"].feature_names()]
    yn = [n.split("/")[1] for n in exts["hw_yosys"].feature_names()]
    ok = Y[:, -1] > 0
    lines = ["# Regex vs Yosys agreement", "",
             f"{int(ok.sum())} of {len(designs)} designs synthesized with Yosys. Spearman rank correlation over those designs:", "",
             "| regex feature | Yosys SOG feature | Spearman ρ |", "|---|---|---|"]
    for a, b in PAIRS:
        x, y = R[ok, rn.index(a)], Y[ok, yn.index(b)]
        rho = spearman(x, y)
        lines.append(f"| `{a}` | `{b}` | {rho:.2f} |")
    failed = [d.name for d, o in zip(designs, ok) if not o]
    lines += ["", f"Yosys failed on: {', '.join(failed) if failed else 'none'}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out / "validation.md"


DESCRIPTIONS = {
    "keywords": "KeywordCounts: raw counts of 37 Verilog keywords",
    "tokens": "TokenFeatures: identifier-normalized BPE token frequencies -> z-score -> PCA (+ log size), per-module mean",
    "hw_regex": "HardwareStats (regex): register / memory / port bits, operator and mux counts, hierarchical sums",
    "hw_yosys": "HardwareStats (Yosys): MasterRTL-style SOG features (node counts, fan-out, path depths, critical path)",
}


def run_simple_experiment(argv=None) -> Path:
    """``cli.py experiments --simple``: fit TokenFeatures if needed, extract every feature set for every
    design, validate regex vs Yosys, and write an index like the embedding experiments."""
    ap = argparse.ArgumentParser(prog="cli.py experiments --simple", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="config (default: mlops/configs/default.json)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. simple_features.tokens.top_k=256")
    ap.add_argument("--extractors", help=f"comma-separated subset of {','.join(ALL)} (default: all)")
    ap.add_argument("--designs", help="folder with one sub-folder per design (default: RTL-Dataset)")
    ap.add_argument("--only", help="comma-separated design names")
    ap.add_argument("--out", help="output folder (default: embeddings/experiments/inhouse/simple_features)")
    ap.add_argument("--refit", action="store_true", help="refit TokenFeatures even if a fitted one exists")
    ap.add_argument("--list", action="store_true", help="list the extractors and exit")
    args = ap.parse_intermixed_args(argv)
    if args.config and "=" in args.config:
        args.overrides.insert(0, args.config); args.config = None
    names = args.extractors.split(",") if args.extractors else _sf(load_config(None))["extractors"]
    if args.list:
        for n in names:
            print(f"{n:9s} {DESCRIPTIONS.get(n, '')}")
        return Path(".")
    cfg = load_config(args.config, args.overrides)
    only = args.only.split(",") if args.only else None
    root = Path(args.out or Path(cfg["embeddings_dir"]) / "experiments" / "inhouse" / "simple_features")
    root.mkdir(parents=True, exist_ok=True)
    if "tokens" in names and (args.refit or not token_path(cfg).exists()):
        fit_tokens(cfg)
    summary = extract(cfg, names, args.designs, only, out=root, combined_name="all_designs.npz")
    if "hw_yosys" in names:
        validate(cfg, args.designs, only, out=root)
    rows = ["# Simple-feature experiment", "",
            f"- designs: {args.designs or 'RTL-Dataset (cloned)'} ({summary['designs']})",
            f"- TokenFeatures: `{token_path(cfg)}`" if "tokens" in names else "",
            "- validation (regex vs Yosys): `validation.md`" if "hw_yosys" in names else "", "",
            "| folder | description | dims | seconds | Yosys ok |", "|---|---|---|---|---|"]
    for n, info in summary["extractors"].items():
        ok = f"{info['yosys_ok']}/{summary['designs']}" if info["yosys_ok"] is not None else ""
        rows.append(f"| `{n}/` | {DESCRIPTIONS.get(n, '')} | {info['dims']} | {info['seconds']} | {ok} |")
    rows += ["", "```python", "import numpy as np", f'd = np.load("{root / "all_designs.npz"}")',
             'd["names"], d["hw_yosys__features"], d["hw_yosys__feature_names"]', "```"]
    (root / "README.md").write_text("\n".join(r for r in rows if r is not None) + "\n")
    (root / "experiment.json").write_text(json.dumps({"experiment": "simple_features", **summary,
                                                      "settings": _sf(cfg)}, indent=2, default=str))
    print(f"[experiment] simple_features done -> {root / 'README.md'}")
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cli.py features", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fit", "extract", "validate"],
                    help="building blocks; the full experiment is 'cli.py experiments --simple'")
    ap.add_argument("config", nargs="?", help="config (default: mlops/configs/default.json)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. simple_features.tokens.top_k=256")
    ap.add_argument("--extractors", help=f"comma-separated subset of {','.join(ALL)}")
    ap.add_argument("--designs", help="folder with one sub-folder per design (default: RTL-Dataset)")
    ap.add_argument("--only", help="comma-separated design names")
    ap.add_argument("--out", help="output folder (default: simple_features.out_dir)")
    args = ap.parse_intermixed_args(argv)
    if args.config and "=" in args.config:
        args.overrides.insert(0, args.config); args.config = None
    cfg = load_config(args.config, args.overrides)
    names = args.extractors.split(",") if args.extractors else None
    only = args.only.split(",") if args.only else None
    if args.out:
        cfg["simple_features"]["out_dir"] = args.out
    if args.command == "fit":
        fit_tokens(cfg)
    elif args.command == "extract":
        extract(cfg, names, args.designs, only)
    else:
        validate(cfg, args.designs, only)


if __name__ == "__main__":
    main()
