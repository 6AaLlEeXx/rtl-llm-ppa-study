"""Embedding whole multi-file RTL designs (the logic behind ``cli.py embed``).

Per design: all ``.v`` files (sorted, ``// file:`` separators) -> module-aware
chunks (chunking.py) -> one embedding per chunk (embedder.py) -> design vectors
aggregated three ways:

    mean    plain average of chunk vectors
    tokens  weighted by each chunk's number of code tokens
    yosys   weighted by the synthesised logic each chunk describes (yosys.py;
            falls back to "tokens" if Yosys fails)

Outputs in ``embeddings/<run_name>/<config name>/`` unless ``out`` is given:
    design_embeddings.npz   names, mean, tokens, yosys, yosys_ok
    chunk_embeddings.npz    every chunk vector + design index, tokens, lines, Yosys weight
    meta.json               config and per-design details (files, top, chunks, Yosys status)
    yosys/<design>.json     raw Yosys statistics (also cached in <cache_dir>/yosys)
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mlops.loading.weights import embed_checkpoint as resolve_checkpoint  # noqa: F401 - kept importable from here
from mlops.loading.weights import pretrained_run_name, weights_stamp, weights_summary  # noqa: F401

from ..core.embedder import Embedder
from ..rtl.chunking import chunk_design, load_design
from ..rtl.yosys import chunk_weights, find_yosys, module_contributions, run_yosys


def settings_fingerprint(cfg: dict, checkpoint) -> dict:
    """Everything that changes the vectors: model, weights (folder and ``weights_stamp``), prompt style,
    the whole ``embedding`` section, chunking and seed. Results made with other values must not be reused."""
    return {"model": cfg["model"]["name"], "checkpoint": str(checkpoint) if checkpoint else None,
            "prompt_style": cfg["prompt_style"], "embedding": cfg["embedding"],
            "chunk_tokens": cfg["rtl"]["chunk_tokens"], "min_overlap_tokens": cfg["rtl"]["min_overlap_tokens"],
            "normalize_chunks": cfg["rtl"]["normalize_chunks"], "seed": cfg["seed"],
            "weights": weights_stamp(checkpoint), "merge_lora": cfg["model"].get("merge_lora", True)}


# The removed settings' defaults, as every fingerprint before their removal recorded them
# (``cache_fingerprint`` puts them back so caches keyed on those fingerprints keep their keys).
REMOVED_EMBEDDING_DEFAULTS = {
    "mode": "direct",
    "reasoning": {
        "instruction": "Before giving your prediction, analyse the design in exactly 8 short numbered points:\n1. Function: what the design computes or controls.\n2. Interfaces: ports, bus widths, clocks and resets.\n3. Architecture: main blocks, pipeline stages and state machines.\n4. Storage: registers, memories and FIFOs, with their sizes.\n5. Datapath: arithmetic and logic operators and their bit widths.\n6. Timing: the most likely critical path and its logic depth.\n7. Area and power: the dominant contributors and the expected switching activity.\n8. Congestion: wide buses, high fan-out nets, large multiplexers or crossbars.\nThen state your final prediction on a new line starting with \"Answer:\".",
        "start": "1. Function:",
        "answer_prefix": "\nAnswer:",
        "gen_length": 192,
        "block_length": 32,
        "block_per_point": True,
        "denoising_steps": 192,
        "confidence_threshold": 0.9,
        "temperature": 0.0,
        "suppress_eos": True,
        "steps_accumulation": {
            "enabled": False,
            "eps": 0.001
        },
        "snapshots": 0
    },
    "comments": {
        "enabled": False,
        "hint": "function_ppa",
        "anchors": [
            "module",
            "always",
            "assign",
            "instance",
            "case",
            "function",
            "generate"
        ],
        "prob_per_anchor": 1.0,
        "comment_length": 16,
        "max_new_tokens": 256,
        "denoising_steps": 8,
        "confidence_threshold": 1.0,
        "temperature": 0.0,
        "keep": True,
        "strip_existing": False
    }
}


def cache_fingerprint(cfg: dict, checkpoint) -> dict:
    """``settings_fingerprint`` in the form it had before ``raw_code`` was added and reasoning / comments
    were removed: the removed sections with their old defaults (unless the config still has them) and
    no ``raw_code`` while it is off. For caches keyed on a hash of the fingerprint (``ppa_kernel``), so a
    cache made before stays valid; any other setting, ``raw_code = true`` included, gives a new key."""
    fp = settings_fingerprint(cfg, checkpoint)
    e = copy.deepcopy(fp["embedding"])
    if not e.get("raw_code"):
        e.pop("raw_code", None)
    for k, v in REMOVED_EMBEDDING_DEFAULTS.items():
        e.setdefault(k, copy.deepcopy(v))
    return {**fp, "embedding": e}


def comparable_embedding(e):
    """The ``embedding`` section in the form fingerprints are compared in, so results made before a
    setting was added or removed are still recognised as made with the same settings:

    * removed settings (``mode``, ``reasoning``, ``comments``) are dropped where they changed nothing
      (``mode = "direct"``, comments off; ``reasoning`` was only read in reason mode), and kept - so the
      comparison fails - where they did;
    * added settings are dropped while they are off (``raw_code = false``).
    """
    if not isinstance(e, dict):
        return e
    e = copy.deepcopy(e)
    mode, comments = e.pop("mode", "direct"), e.pop("comments", None)
    e.pop("reasoning", None)
    if mode != "direct":
        e["mode (removed)"] = mode
    if isinstance(comments, dict) and (comments.get("enabled") or comments.get("strip_existing")):
        e["comments (removed)"] = comments
    if not e.get("raw_code"):
        e.pop("raw_code", None)
    return e


def changed_settings(stored: dict, current: dict) -> list[str]:
    """Keys of a stored fingerprint whose value differs now (keys a stored fingerprint lacks - it was
    written before they were recorded - are not compared; ``embedding`` via ``comparable_embedding``)."""
    current = json.loads(json.dumps(current))              # the same JSON form as the stored one
    same = lambda k: (comparable_embedding(stored[k]) == comparable_embedding(current[k]) if k == "embedding"
                      else stored[k] == current[k])
    return [k for k in stored if k in current and not same(k)]


def designs_root(cfg: dict, cli_dir: str | None) -> Path:
    """Folder that contains one sub-folder per design.

    Args:
        cfg: resolved config (``rtl.designs_dir``, ``rtl.repo_url``, ``data.cache_dir``).
        cli_dir: ``--designs`` from the command line (wins if given).

    Returns:
        The folder. Without an explicit one, RTL-Dataset is cloned once into
        ``<cache_dir>/RTL-Dataset`` and its ``designs/`` folder is returned.
    """
    rcfg = cfg["rtl"]
    if cli_dir or rcfg["designs_dir"]:
        return Path(cli_dir or rcfg["designs_dir"])
    repo = Path(cfg["data"]["cache_dir"]) / "RTL-Dataset"
    if not repo.exists():
        print(f"[rtl] cloning {rcfg['repo_url']} -> {repo}")
        subprocess.run(["git", "clone", "--depth", "1", rcfg["repo_url"], str(repo)], check=True)
    return repo / "designs"


def select_designs(cfg: dict, root: Path, only: list[str] | None = None, quiet: bool = False) -> list:
    """The designs to embed: every sub-folder of ``root`` with Verilog / SystemVerilog sources, or the
    ``--only`` ones. An ``--only`` name that is not there, or a folder without sources, is reported instead
    of being skipped silently."""
    rcfg = cfg["rtl"]
    names = sorted(p.name for p in Path(root).iterdir() if p.is_dir())
    if only:
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise SystemExit(f"--only: no design folder(s) {', '.join(unknown)} in {root}")
        names = [n for n in names if n in set(only)]
    designs = [load_design(Path(root) / n, rcfg["exclude_files"], rcfg["dedupe_identical_files"]) for n in names]
    empty = [d.name for d in designs if not d.files]
    if empty and not quiet:
        print(f"[rtl] skipped (no .v / .sv files): {', '.join(empty)}")
    designs = [d for d in designs if d.files]
    if not designs:
        raise SystemExit(f"No designs with Verilog files found in {root}" + (f" matching --only {','.join(only)}" if only else ""))
    return designs


def check_context(embedder, chunk_tokens: int) -> None:
    """The whole input (chunk + prompt + answer opening + answer slots) must fit the model's context.

    A longer input does not fail: the model just reads positions it was never trained on and the vectors
    quietly degrade. So this stops (it used to only print a warning).
    """
    ctx = getattr(embedder.model.config, "max_sequence_length", None) or \
        getattr(embedder.model.config, "max_position_embeddings", None)
    need = chunk_tokens + embedder.overhead_tokens()
    if ctx and need > ctx:
        raise SystemExit(f"[rtl] rtl.chunk_tokens {chunk_tokens} + up to {embedder.overhead_tokens()} added tokens = "
                         f"{need} > model context {ctx}; lower rtl.chunk_tokens")


def designs_commit(cfg: dict, root: Path) -> str | None:
    """Git commit of the cloned RTL-Dataset (None for any other designs folder).

    The clone is made once per machine from the repository's newest commit, so two machines can hold
    different versions of "RTL-Dataset"; the commit is recorded with the vectors (and in the experiments'
    fingerprint) so results are only compared or reused for the same version.
    """
    repo = Path(cfg["data"]["cache_dir"]) / "RTL-Dataset"
    if Path(root).resolve() != (repo / "designs").resolve():
        return None
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or None


def rtl_settings(cfg: dict) -> dict:
    """The ``rtl`` settings that change design vectors (file selection, chunking, Yosys weights); not paths."""
    return {k: v for k, v in cfg["rtl"].items() if k not in ("designs_dir", "out_dir", "repo_url")}


def _unit(v: np.ndarray) -> np.ndarray:
    """L2-normalise a vector (safe for zero vectors)."""
    return v / max(np.linalg.norm(v), 1e-12)


def unit_rows(vecs: np.ndarray) -> np.ndarray:
    """L2-normalise every row (``rtl.normalize_chunks``: every chunk counts with the same scale)."""
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)


def combine_chunks(v: np.ndarray, n_tokens: np.ndarray, weights: np.ndarray | None = None):
    """One design's vector from its chunk vectors ``v`` [n, D] - the same for every pipeline.

    Returns:
        ``(mean, tokens)``: the plain mean and the mean weighted by the chunks' token counts, each
        L2-normalised; with ``weights`` (e.g. Yosys logic per chunk) also that weighted mean.
    """
    out = (_unit(v.mean(0)), _unit((v * (n_tokens / n_tokens.sum())[:, None]).sum(0)))
    return out if weights is None else out + (_unit((v * weights[:, None]).sum(0)),)


def _save_output(out: Path, vecs: np.ndarray, designs, info: dict, chunk_meta: dict, normalize: bool,
                 meta_extra: dict) -> None:
    """Aggregate chunk vectors per design and write the three output files into ``out``.

    Args:
        out: folder to write (created if needed).
        vecs: [n_chunks, D] chunk vectors of one output.
        designs: the embedded ``Design`` objects, in output order.
        info: per-design details (``yosys_ok`` decides the Yosys fallback).
        chunk_meta: ``design_index``, ``n_tokens``, ``yosys_weight``, ``line_start``,
            ``line_end`` arrays, one entry per chunk.
        normalize: L2-normalise chunk vectors before aggregating (``rtl.normalize_chunks``).
        meta_extra: written into ``meta.json`` together with ``designs`` = ``info``.

    Writes ``design_embeddings.npz`` (names, mean, tokens, yosys, yosys_ok),
    ``chunk_embeddings.npz`` and ``meta.json``.
    """
    out.mkdir(parents=True, exist_ok=True)
    if normalize:
        vecs = unit_rows(vecs)
    didx, ntok, ywts = chunk_meta["design_index"], chunk_meta["n_tokens"], chunk_meta["yosys_weight"]
    agg = {"mean": [], "tokens": [], "yosys": []}
    for di, d in enumerate(designs):
        sel = didx == di
        t = ntok[sel]
        w = ywts[sel] if info[d.name]["yosys_ok"] else t / t.sum()     # Yosys failed: token weights
        for key, vec in zip(("mean", "tokens", "yosys"), combine_chunks(vecs[sel], t, w)):
            agg[key].append(vec)
    names = [d.name for d in designs]
    np.savez(out / "design_embeddings.npz", names=np.array(names),
             yosys_ok=np.array([info[n]["yosys_ok"] for n in names]),
             **{k: np.stack(v).astype(np.float32) for k, v in agg.items()})
    np.savez(out / "chunk_embeddings.npz", embeddings=vecs, names=np.array(names), **chunk_meta)
    (out / "meta.json").write_text(json.dumps({**meta_extra, "designs": info}, indent=2))


def embed_designs(cfg: dict, designs_dir: str | None = None, checkpoint: str | None = None,
                  out: str | None = None, only: list[str] | None = None, loaded=None,
                  output_dirs: dict[str, str] | None = None, weights: dict | None = None) -> Path:
    """Embed every design and write design- and chunk-level vectors (``cli.py embed``).

    Per design: read the ``.v`` files, synthesise with Yosys (cached, in
    parallel), chunk module-aware, embed all chunks of all designs in
    token-budget batches, then aggregate the chunk vectors three ways -
    ``mean``, ``tokens`` (token-count weighted) and ``yosys`` (synthesised-logic
    weighted, falling back to ``tokens`` if Yosys failed).

    Args:
        cfg: resolved config (``embedding`` and ``rtl`` sections).
        designs_dir: folder of designs (default: cloned RTL-Dataset, 62 designs).
        checkpoint: weights folder (see ``resolve_checkpoint``); ignored if ``loaded``.
        out: output folder (default ``embeddings/<run_name>/<config name>``).
        only: restrict to these design names.
        loaded: an already loaded model (``mlops.loading.Loaded``) to reuse.
        output_dirs: where to write each embedder output (``Embedder.output_names``).
            By default ``"main"`` goes to ``out`` and every other output to ``out/<name>``.
        weights: the ``weights_summary`` of the loaded model's weights, recorded in ``meta.json`` (default:
            computed from the weights resolved here; with ``loaded`` and no ``weights`` nothing is recorded).

    Returns:
        The output folder, containing ``design_embeddings.npz`` (names, mean,
        tokens, yosys, yosys_ok), ``chunk_embeddings.npz``, ``meta.json`` and
        ``yosys/<design>.json``; extra outputs in their own folders with the
        same three files. ``meta.json`` also records how many chunks got an answer opening
        without a module name (``deeprtl_boiler``, chunks without a ``module`` header).
    """
    rcfg, ycfg = cfg["rtl"], cfg["rtl"]["yosys"]
    out = Path(out or (Path(cfg["embeddings_dir"]) / cfg["run_name"] / cfg["_config_name"]
                       if rcfg["out_dir"] == "auto" else rcfg["out_dir"]))
    (out / "yosys").mkdir(parents=True, exist_ok=True)

    # ---- designs
    root = designs_root(cfg, designs_dir)
    designs = select_designs(cfg, root, only)
    print(f"[rtl] {len(designs)} designs from {root}")

    # ---- Yosys statistics (independent of the model; parallel threads)
    yosys_bin = find_yosys(ycfg["binary"]) if ycfg["enabled"] else None
    if ycfg["enabled"] and yosys_bin is None:
        print("[yosys] no yosys found (install yosys, or `pip install yowasp-yosys`); "
              "'yosys' vectors fall back to token weights")

    ycache = Path(cfg["data"]["cache_dir"]) / "yosys"     # model-independent, shared by all runs
    ycache.mkdir(parents=True, exist_ok=True)

    def synth(d):
        """Yosys statistics of one design (from cache if available) -> ``(contributions, None)`` or ``(None, error)``.
        """
        h = hashlib.md5(str(d.top).encode())                    # content key: edited files are re-synthesised
        for f in d.files:
            h.update(f.read_bytes())
        cached = ycache / f"{d.name}__{h.hexdigest()[:12]}.json"
        try:
            stats = json.loads(cached.read_text()) if cached.exists() else \
                run_yosys(d.rtl_dir, d.files, d.top, yosys_bin, ycfg["timeout_s"])
            cached.write_text(json.dumps(stats))
            (out / "yosys" / f"{d.name}.json").write_text(json.dumps(stats))
            return module_contributions(stats, ycfg["metric"]), None
        except Exception as e:  # noqa: BLE001 - report and fall back
            return None, str(e)[:300]

    contribs = {}
    if yosys_bin:
        with ThreadPoolExecutor(max_workers=ycfg["workers"]) as pool:
            for d, res in zip(designs, pool.map(synth, designs)):
                contribs[d.name] = res
                print(f"[yosys] {d.name}: {'ok' if res[0] else 'FAILED - ' + res[1]}")

    # ---- chunks + weights
    ckpt = None if loaded is not None else resolve_checkpoint(cfg, checkpoint)
    embedder = Embedder(cfg, loaded=loaded) if loaded is not None else Embedder(cfg, checkpoint=ckpt)
    check_context(embedder, rcfg["chunk_tokens"])
    all_chunks, info = [], {}
    for di, d in enumerate(designs):
        chunks = chunk_design(d.text, embedder.tok, rcfg["chunk_tokens"], rcfg["min_overlap_tokens"])
        n_tok = np.array([len(c.ids) for c in chunks], dtype=float)
        contrib, err = contribs.get(d.name, (None, "yosys disabled or not found"))
        yw = None
        if contrib is not None:
            try:
                yw = chunk_weights(d.text, [(c.line_start, c.line_end) for c in chunks], contrib,
                                   ycfg["transform"], ycfg["smoothing"])
            except RuntimeError as e:
                err = str(e)
        info[d.name] = {"top": d.top, "files": [str(f.relative_to(d.rtl_dir)) for f in d.files],
                        "n_chunks": len(chunks), "n_split_chunks": sum(bool(c.meta.get("split")) for c in chunks),
                        "n_tokens": int(n_tok.sum()), "yosys_ok": yw is not None,
                        "yosys_error": None if yw is not None else err, "module_contributions": contrib}
        for ci, c in enumerate(chunks):
            all_chunks.append((di, c, n_tok[ci], np.nan if yw is None else yw[ci]))
    print(f"[rtl] {len(all_chunks)} chunks, {sum(i['n_tokens'] for i in info.values()):,} code tokens")

    # ---- embed all chunks (batched across designs); one or more outputs per chunk
    outputs = embedder.embed_code_ids_multi([c.ids for _, c, _, _ in all_chunks], progress=True)
    chunk_meta = {"design_index": np.array([di for di, _, _, _ in all_chunks]),
                  "n_tokens": np.array([t for _, _, t, _ in all_chunks]),
                  "yosys_weight": np.array([w for _, _, _, w in all_chunks]),
                  "line_start": np.array([c.line_start for _, c, _, _ in all_chunks]),
                  "line_end": np.array([c.line_end for _, c, _, _ in all_chunks])}
    meta_extra = {"config": cfg, "designs_source": {"folder": str(root), "commit": designs_commit(cfg, root)},
                  "prompt_style_resolved": embedder.style}
    if weights is not None or loaded is None:  # which weights made these vectors (the experiments add a fingerprint)
        meta_extra["weights"] = weights or weights_summary(cfg, ckpt)
    if embedder.layout.opening is not None:      # "{module}" opening: how many chunks had no module name
        meta_extra["openings_without_module"] = {"chunks": embedder.stats.openings_without_module,
                                                 "of": embedder.stats.chunks}
    dirs = {name: Path(out) if name == "main" else Path(out) / name for name in outputs}
    dirs.update({k: Path(v) for k, v in (output_dirs or {}).items()})

    # ---- aggregate per design (mean / token-weighted / Yosys-weighted) and write every output
    for name, vecs in outputs.items():
        _save_output(dirs[name], vecs, designs, info, chunk_meta, rcfg["normalize_chunks"],
                     {**meta_extra, "output": name})
    print(f"[rtl] wrote {dirs['main']}/design_embeddings.npz ({len(designs)} designs x "
          f"{outputs['main'].shape[1]} dims)" + (f" + {len(outputs) - 1} more outputs" if len(outputs) > 1 else ""))
    return out
