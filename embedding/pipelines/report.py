"""What an experiment writes besides the vectors: ``README.md`` / ``experiment.json`` (one row per result)
and ``all_designs.npz`` (the design vectors of every finished result side by side)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _weights_line(w: dict | None) -> str:
    """`` (final, step 3000, epoch 0.77, nll_bound 0.888; commit 1a2b3c4)`` for the README (empty if unknown)."""
    if not w:
        return ""
    run = w.get("run") or {}
    parts = [w["weights"]] + [f"{k} {v}" for k, v in (("step", run.get("step")), ("epoch", run.get("epoch"))) if v is not None]
    parts += [f"{k} {v:.4g}" for k, v in (run.get("val") or {}).items() if isinstance(v, (int, float))]
    commit = (w.get("code") or {}).get("git_commit")
    return f" ({', '.join(parts)}" + (f"; commit {commit[:7]}" if commit else "") + ")"


def write_index(root: Path, info: dict) -> None:
    """Write ``experiment.json`` and a human-readable ``README.md`` table of all results so far."""
    (root / "experiment.json").write_text(json.dumps(info, indent=2))
    lines = [f"# {info['experiment']} embedding experiment: {info['run_name']}", "",
             f"- model: `{info['model']}` ({info['family']})",
             f"- weights: `{info['checkpoint']}`" + _weights_line(info.get("weights")),
             f"- designs: {info['n_designs']} from `{info['designs']}`", "",
             ("Each result folder holds CircuitNet packages (`package_*.npz`: ids, embeddings, embeddings_mean, "
              "labels), `manifest.jsonl` and `meta.json`. `all_designs.npz` holds `ids`, `labels`, `label_names` "
              "and `<result>__<tokens|mean>` (rows sorted by id; `/` in names replaced by `.`)."
              if info.get("circuitnet") else
              "Each result folder holds `design_embeddings.npz` (names, mean, tokens, yosys), "
              "`chunk_embeddings.npz` and `meta.json`. `all_designs.npz` collects the design vectors of "
              "all finished results as `<result>__<mean|tokens|yosys>` (with `/` in names replaced by `.`)."), "",
             "| result | dims | status | job minutes | description | settings |",
             "|---|---|---|---|---|---|"]
    for r in info["results"]:
        lines.append(f"| `{r['name']}` | {r.get('dims', '')} | {r['status']} | {r.get('minutes', '')} | "
                     f"{r['description']} | `{json.dumps(r['overrides'])}` |")
    (root / "README.md").write_text("\n".join(lines) + "\n")


def collect(root: Path, info: dict) -> None:
    """Gather the design vectors of all finished results into ``all_designs.npz``.

    Keys: ``names`` plus ``<result>__<mean|tokens|yosys>`` for every result whose
    status is "done" ("/" in result names becomes "."), and ``<result>__yosys_ok``: False where Yosys
    failed and the ``yosys`` vector is the token-weighted one. Asserts that the design order is identical
    across results.
    """
    arrays, names = {}, None
    for r in info["results"]:
        f = root / r["name"] / "design_embeddings.npz"
        if r["status"] != "done" or not f.exists():
            continue
        d = np.load(f)
        names = d["names"] if names is None else names
        assert list(d["names"]) == list(names), "design order differs between results"
        for agg in ("mean", "tokens", "yosys", "yosys_ok"):
            arrays[f"{r['name'].replace('/', '.')}__{agg}"] = d[agg]
    if names is not None:
        np.savez(root / "all_designs.npz", names=names, **arrays)


def collect_circuitnet(root: Path, info: dict) -> None:
    """``all_designs.npz`` of a CircuitNet experiment: ``ids``, ``labels``, ``label_names`` and
    ``<result>__<tokens|mean>`` of every finished result, rows sorted by id (the same designs in every result)."""
    from .circuitnet import load_packages
    arrays, ids, labels, label_names = {}, None, None, None
    for r in info["results"]:
        if r["status"] != "done" or not (root / r["name"] / "manifest.jsonl").exists():
            continue
        for key, agg in (("embeddings", "tokens"), ("embeddings_mean", "mean")):
            X, y, rid, label_names = load_packages(root / r["name"], key)
            order = np.argsort(rid)
            if ids is None:
                ids, labels = [rid[i] for i in order], y[order]
            if [rid[i] for i in order] != ids:
                print(f"[experiment] {r['name']}: other designs than the first result - left out of all_designs.npz")
                break
            arrays[f"{r['name'].replace('/', '.')}__{agg}"] = X[order]
    if ids is not None:
        np.savez(root / "all_designs.npz", ids=np.array(ids), labels=labels, label_names=np.array(label_names), **arrays)
