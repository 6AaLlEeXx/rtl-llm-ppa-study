"""CircuitNet 3.0 designs -> embeddings + PPA labels, written in resumable packages.

Behind ``python cli.py embed <config> --circuitnet <dataset folder> [--limit N] [--package-size 64]``;
explained for users in ``embedding/pipelines/CIRCUITNET_RU.md``.

The dataset folder (as downloaded) has, among other things::

    dataset/Final/<id>_<top>/feature.json        every placed cell; registers also have "AT" and "slack"
    dataset/Final/<id>_<top>/power_summary.txt   "Total Power: <number>"
    dataset_augment/RTL/<id>.<top>.<clock>.v     the RTL of the design (some also in dataset/RTL/)

Only the 2004 designs in ``dataset/Final`` are used: they have both RTL and PPA. (The augmented
designs in ``dataset_augment/Final`` have labels, but their mutated RTL is not in the dataset.)

Steps:

1. ``build_index``: find the designs, read their labels (``LABELS``), cache the result in
   ``<data.cache_dir>/circuitnet/index_<hash>.json`` (parsing ~2000 feature.json files takes a minute).
2. Select: shuffle once with ``cfg["seed"]``, keep the first ``limit``. A larger limit later only adds designs.
3. Embed package by package (``package_size`` designs each): chunk every design like ``cli.py embed``
   does, embed the chunks with the configured ``Embedder``, combine each design's chunks into one vector
   (token-weighted and plain mean), and write ``package_<k>.npz`` atomically; then append its ids to
   ``manifest.jsonl``. A rerun skips the ids already in the manifest.

``cli.py experiments <kind> --dataset circuitnet --data-dir <folder>`` runs every experiment job through
``embed_circuitnet`` with one loaded model (one package folder per result).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np

from ..core.embedder import Embedder
from ..rtl.similarity import id_order  # noqa: F401  (CircuitNet ids by their number; imported from here too)
from ..rtl.chunking import chunk_design
from .designs import (changed_settings, check_context, combine_chunks, resolve_checkpoint, settings_fingerprint,
                      unit_rows, weights_summary)

LABELS = ["power_total", "wns", "tns", "max_at", "n_endpoints", "n_cells"]


def read_labels(final_dir: Path) -> list[float]:
    """The six PPA labels of one design folder (order of ``LABELS``).

    ``power_total`` is taken from ``power_summary.txt`` as is. The timing labels are computed from the
    per-register ``slack`` / ``AT`` entries of ``feature.json``: WNS = min slack, TNS = sum of the negative
    slacks, max_at = largest arrival time, n_endpoints = registers with timing; n_cells = number of cells.
    """
    power = float((final_dir / "power_summary.txt").read_text().split(":")[-1])
    cells = json.loads((final_dir / "feature.json").read_text())

    def numbers(key):
        """All parseable values of ``key`` over the cells ("N/A" and missing skipped)."""
        out = []
        for c in cells.values():
            try:
                out.append(float(c[key]))
            except (KeyError, ValueError, TypeError):
                pass
        return out

    slack, at = numbers("slack"), numbers("AT")
    return [power,
            min(slack) if slack else float("nan"),
            sum(s for s in slack if s < 0) if slack else float("nan"),
            max(at) if at else float("nan"),
            float(len(slack)),
            float(len(cells))]


def _rtl_file(root: Path, design: str) -> Path | None:
    """The RTL file of ``<id>_<top>``: ``<id>.<top>.<clock>.v`` in dataset_augment/RTL, else dataset/RTL."""
    i, top = design.split("_", 1)
    for folder in ("dataset_augment/RTL", "dataset/RTL"):
        hits = sorted((root / folder).glob(f"{i}.{top}.*.v"))
        if hits:
            return hits[0]
    return None


def find_root(path) -> Path | None:
    """The CircuitNet 3.0 folder (the one holding ``dataset/Final``): ``path`` itself or a sub-folder one
    level down (an unpacked archive often adds one, e.g. ``circuitNetv3/circuitNetv3 2/``); None if neither."""
    path = Path(path)
    if (path / "dataset" / "Final").is_dir():
        return path
    inner = sorted(p.parent.parent for p in path.glob("*/dataset/Final") if p.is_dir()) if path.is_dir() else []
    return inner[0] if len(inner) == 1 else None


def build_index(root: Path, cache_dir: Path) -> list[dict]:
    """All designs with RTL and labels: ``[{"id", "rtl", "labels"}]``, sorted by id (cached).

    Designs without an RTL file or with unreadable labels are skipped and counted.
    """
    found = find_root(root)
    if found is None:
        raise SystemExit(f"{root}: no CircuitNet 3.0 folder here (expected <folder>/dataset/Final/<id>_<top>/; "
                         f"{'the path does not exist' if not Path(root).exists() else 'check the path'})")
    root = found.resolve()
    finals = sorted(p for p in (root / "dataset" / "Final").iterdir() if p.is_dir())
    rtls = [p for sub in ("dataset/RTL", "dataset_augment/RTL") if (root / sub).is_dir() for p in (root / sub).iterdir()]
    # the folder's content is part of the key: a changed download is indexed again, never read from a stale cache
    stamp = (str(root), [p.name for p in finals], len(rtls), max((p.stat().st_mtime for p in finals + rtls), default=0))
    cache = cache_dir / "circuitnet" / f"index_{hashlib.md5(repr(stamp).encode()).hexdigest()[:10]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if not finals:
        raise SystemExit(f"No dataset/Final/<id>_<top> folders in {root} - is the download complete?")
    index, skipped = [], []
    for k, d in enumerate(finals):
        rtl = _rtl_file(root, d.name)
        if rtl is not None and not rtl.read_text(errors="ignore").strip():
            rtl = None                                       # an empty RTL file gives no chunks to embed
        try:
            labels = read_labels(d)
        except (OSError, ValueError, json.JSONDecodeError):
            labels = None
        if rtl is None or labels is None:
            skipped.append(d.name)
        else:
            index.append({"id": d.name, "rtl": str(rtl.relative_to(root)), "labels": labels})
        print(f"\r[circuitnet] indexing {k + 1}/{len(finals)}", end="", flush=True)
    print(f"\n[circuitnet] {len(index)} designs with RTL and PPA" + (f", {len(skipped)} skipped" if skipped else ""))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index))
    return index


STRATEGY_KEYS = ("embedding.", "prompt_style", "rtl.", "model.", "seed")    # overrides that change the vectors


def folder_name(cfg: dict) -> str:
    """Output folder name: the config name, plus the command-line overrides that change the vectors.

    ``cli.py embed embed_robust.json --circuitnet ...`` -> ``embed_robust``;
    ``... embedding.layers=[0.5] embedding.pooling=[\"code_mean\"]`` -> ``embed_robust__layers=0.5__pooling=code_mean``.
    So every strategy gets its own folder and resumes on its own (long tags are shortened with a hash).
    """
    tags = [o.removeprefix("embedding.") for o in cfg.get("_overrides", [])
            if o.startswith(STRATEGY_KEYS) and not o.startswith("model.path=")]   # a local copy: same vectors
    return tagged_name(cfg["_config_name"], tags)


def tagged_name(name: str, tags: list[str]) -> str:
    """``name__tag1__tag2``: tags stripped of characters unsafe in folder names, shortened with a hash
    when longer than 60 characters (also used by ``ppa_kernel`` result folders)."""
    tag = "__".join(re.sub(r"[^\w.=,+-]+", "", t) for t in tags)
    if len(tag) > 60:
        tag = tag[:50] + "_" + hashlib.md5(tag.encode()).hexdigest()[:8]
    return name + (f"__{tag}" if tag else "")





def dedup_index(index: list[dict], root: Path, cache_dir: Path, threshold: float,
                keep: str = "structure") -> list[dict]:
    """One design per group of near-duplicates (code similarity >= ``threshold``, ``embedding.rtl.similarity``).

    The kept design is the best-written copy (``keep="structure"``: comments, indentation, line length;
    ties by id) or the lowest id (``"lowest_id"``); its labels become the **mean over its group** (copies of
    the same code can have slightly different PPA, see CIRCUITNET_RU.md). Each kept entry gets ``group``
    (all ids of its group, the kept one first). Cached in ``<cache_dir>/circuitnet/dedup_<hash>.json``.
    """
    from embedding.rtl.similarity import dedup_groups, keep_order
    key = hashlib.md5(repr((str(root.resolve()), threshold, keep, [s["id"] for s in index])).encode()).hexdigest()[:10]
    cache = cache_dir / "circuitnet" / f"dedup_{key}.json"
    if cache.exists():
        groups = json.loads(cache.read_text())
    else:
        texts = {s["id"]: (root / s["rtl"]).read_text(errors="ignore") for s in index}
        order = keep_order(texts, keep)
        group, kept = dedup_groups(texts, threshold, order=order)
        members = {}
        for i, g in group.items():
            members.setdefault(g, []).append(i)
        groups = {i: sorted(members[group[i]], key=order) for i in kept}      # kept design first
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(groups))
    by_id = {s["id"]: s for s in index}
    out = []
    for i, mem in groups.items():
        labels = np.nanmean(np.array([by_id[m]["labels"] for m in mem], dtype=float), axis=0)
        out.append({**by_id[i], "labels": labels.tolist(), "group": mem})
    print(f"[circuitnet] dedup at similarity >= {threshold}: {len(index)} designs -> {len(out)} kept "
          f"({'best-written copy' if keep == 'structure' else 'lowest id'} per group, labels = group means)")
    return out


def embed_circuitnet(cfg: dict, root: str, checkpoint: str | None = None, out: str | None = None,
                     limit: int | None = None, package_size: int = 64, dedup: float | None = None,
                     dedup_keep: str = "structure", loaded=None, output_dirs: dict[str, str] | None = None,
                     weights: dict | None = None) -> Path:
    """Embed CircuitNet 3.0 designs with PPA labels into ``package_<k>.npz`` files (resumable).

    Args:
        cfg: resolved config (``embedding``, ``rtl.chunk_tokens`` ...).
        root: the downloaded CircuitNet 3.0 folder.
        checkpoint: weights (as ``cli.py embed --checkpoint``; default: this config's run).
        out: output folder (default ``embeddings/<run_name>/circuitnet/<folder_name(cfg)>``: the config
            name plus the overrides that change the vectors).
        limit: number of designs to embed in total (None = all); a larger value later adds designs.
        package_size: designs per package file.
        dedup: if set, keep one design per group of near-duplicates (code similarity >= dedup, e.g. 0.8)
            with the group's mean labels (``dedup_index``); ``dedup.csv`` in the output lists the groups.
        dedup_keep: which duplicate is kept: "structure" (best-written copy, default) or "lowest_id".
        loaded: an already loaded model (``mlops.loading.Loaded``) to reuse; ``checkpoint`` is then only recorded.
        output_dirs: where to write each embedder output (``Embedder.output_names``); by default
            ``"main"`` goes to ``out`` and every other output to ``out/<name>``. Each gets its own packages.
        weights: the ``weights_summary`` of the weights, recorded in ``meta.json`` (default: computed from ``checkpoint``).

    Returns:
        The output folder with ``package_*.npz``, ``manifest.jsonl`` and ``meta.json``.
    """
    if package_size < 1 or (limit is not None and limit < 1):
        raise SystemExit("--package-size and --limit must be >= 1")
    if dedup is not None and not 0 < dedup <= 1:
        raise SystemExit("--dedup-threshold must be in (0, 1]")
    root = find_root(root) or Path(root)                      # build_index explains a wrong path
    out = (output_dirs or {}).get("main") or out
    out = Path(out or Path(cfg["embeddings_dir"]) / cfg["run_name"] / "circuitnet" / folder_name(cfg))
    out.mkdir(parents=True, exist_ok=True)
    index = build_index(root, Path(cfg["data"]["cache_dir"]))
    root = find_root(root) or root
    if dedup is not None:
        index = dedup_index(index, root, Path(cfg["data"]["cache_dir"]), dedup, dedup_keep)
        with open(out / "dedup.csv", "w") as f:
            f.write("id,group,group_size,kept\n")
            for g, s in enumerate(sorted(index, key=lambda s: int(s["id"].split("_", 1)[0]))):   # kept first
                for m in s["group"]:
                    f.write(f"{m},{g},{len(s['group'])},{int(m == s['id'])}\n")
    order = sorted(index, key=lambda s: s["id"])
    random.Random(cfg["seed"]).shuffle(order)                 # fixed order: --limit N takes a stable prefix
    selected = order[:limit] if limit is not None else order

    ckpt = checkpoint if loaded is not None else resolve_checkpoint(cfg, checkpoint)
    meta_path, fp = out / "meta.json", {**settings_fingerprint(cfg, ckpt), "dedup": dedup,
                                        "dedup_keep": dedup_keep if dedup is not None else None}
    changed = changed_settings(json.loads(meta_path.read_text())["fingerprint"], fp) if meta_path.exists() else []
    if changed:
        raise SystemExit(f"{out} holds embeddings made with other settings ({', '.join(changed)}); "
                         "use another --out or delete the folder")
    print(f"[circuitnet] strategy: {cfg['_config_name']} {' '.join(cfg.get('_overrides', []))}".rstrip())
    meta_path.write_text(json.dumps({"dataset": str(root.resolve()), "label_names": LABELS, "fingerprint": fp,
                                     "weights": weights or weights_summary(cfg, ckpt), "config": cfg}, indent=2))

    manifest = out / "manifest.jsonl"
    packages = [json.loads(l) for l in manifest.read_text().splitlines()] if manifest.exists() else []
    done = {i for p in packages for i in p["ids"]}
    todo = [s for s in selected if s["id"] not in done]
    print(f"[circuitnet] {len(selected)} selected, {len(selected) - len(todo)} already embedded, "
          f"{len(todo)} to go -> {out}")
    if not todo:
        return out

    emb = Embedder(cfg, loaded=loaded) if loaded is not None else Embedder(cfg, checkpoint=ckpt)
    rcfg = cfg["rtl"]
    check_context(emb, rcfg["chunk_tokens"])
    dirs = {name: out if name == "main" else out / name for name in emb.output_names()}
    dirs.update({k: Path(v) for k, v in (output_dirs or {}).items()})
    for name, d in dirs.items():                               # extra outputs: own meta, same fingerprint
        if name != "main":
            d.mkdir(parents=True, exist_ok=True)
            (d / "meta.json").write_text(json.dumps({**json.loads(meta_path.read_text()), "output": name}, indent=2))
    for start in range(0, len(todo), package_size):
        batch = todo[start:start + package_size]
        codes, owner = [], []                                  # chunk token ids, design index of each chunk
        for d, s in enumerate(batch):
            text = (root / s["rtl"]).read_text(errors="ignore")
            for c in chunk_design(text, emb.tok, rcfg["chunk_tokens"], rcfg["min_overlap_tokens"]):
                codes.append(c.ids)
                owner.append(d)
        outputs = emb.embed_code_ids_multi(codes)
        owner, ntok = np.array(owner), np.array([len(c) for c in codes], dtype=float)
        name = f"package_{len(packages):05d}.npz"
        entry = {"package": name, "ids": [s["id"] for s in batch]}
        # the main output last: its manifest decides what is done, so a crash in between only redoes this package
        for key in sorted(outputs, key=lambda k: k == "main"):
            _write_package(dirs[key], name, entry, batch, outputs[key], owner, ntok, rcfg["normalize_chunks"])
        packages.append(entry)
        print(f"[circuitnet] {name}: {len(batch)} designs ({len(done) + start + len(batch)}/{len(selected)})")
    if emb.layout.opening is not None:            # "{module}" opening: chunks of this call without a module name
        meta = json.loads(meta_path.read_text())
        meta["openings_without_module"] = {"chunks": emb.stats.openings_without_module, "of": emb.stats.chunks}
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[circuitnet] answer opening without a module name: {emb.stats.openings_without_module} of "
              f"{emb.stats.chunks} chunks")
    return out


def _write_package(folder: Path, name: str, entry: dict, batch: list[dict], vecs: np.ndarray, owner: np.ndarray,
                   ntok: np.ndarray, normalize: bool) -> None:
    """Combine chunk vectors into design vectors and write one package + its manifest line (once).

    One vector per design, as in ``cli.py embed``: ``embeddings`` (token-weighted) and ``embeddings_mean``.
    """
    if normalize:
        vecs = unit_rows(vecs)
    mean, tokens = zip(*(combine_chunks(vecs[owner == d], ntok[owner == d]) for d in range(len(batch))))
    tmp = folder / (name + ".tmp")
    with open(tmp, "wb") as f:                                 # write fully, then rename: never a broken package
        np.savez(f, ids=np.array(entry["ids"]),
                 embeddings=np.stack(tokens).astype(np.float32),
                 embeddings_mean=np.stack(mean).astype(np.float32),
                 labels=np.array([s["labels"] for s in batch], dtype=np.float64),
                 label_names=np.array(LABELS))
    os.replace(tmp, folder / name)
    manifest = folder / "manifest.jsonl"
    listed = manifest.read_text().splitlines() if manifest.exists() else []
    if not any(json.loads(l)["package"] == name for l in listed):   # a redone package is listed once
        with open(manifest, "a") as f:
            f.write(json.dumps(entry) + "\n")


def load_packages(folder: str, key: str = "embeddings"):
    """All packages of a folder concatenated, in manifest order.

    Args:
        folder: an output folder of ``embed_circuitnet``.
        key: "embeddings" (token-weighted) or "embeddings_mean".

    Returns:
        ``(X [n, D], y [n, 6], ids [n], label_names [6])``.
    """
    folder = Path(folder)
    parts = [np.load(folder / json.loads(l)["package"]) for l in (folder / "manifest.jsonl").read_text().splitlines()]
    return (np.concatenate([p[key] for p in parts]), np.concatenate([p["labels"] for p in parts]),
            [str(i) for p in parts for i in p["ids"]], [str(n) for n in parts[0]["label_names"]])
