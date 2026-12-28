"""Shared helpers and fixtures of the ppa_kernel tests (imported by every ``test_ppa_*.py``).

* ``write_leakage``: a fake ``tools/leakage.py --dedup`` output for the toy CircuitNet, with switches for every
  way a real one can disagree with a run (other groups, thresholds, sources, data config, missing designs).
* ``toy_targets``: two registered custom targets with spread-out values (the toy CircuitNet's PPA labels are
  too uniform for a probe to learn anything).
* ``kernel_config`` / ``kc``: a small kernel config on the toy data and the trained toy run.
* ``raw_grad``: a ``RawGrad`` on the trained toy model with three designs and a probe.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from embedding.pipelines.circuitnet import build_index, dedup_index

FIX = Path(__file__).resolve().parents[1] / "fixtures"
GOLDEN = Path(__file__).resolve().parents[1] / "golden"
CN = FIX / "circuitnet"
TEXTS = ("dataset_augment/RTL/102.fifo.clk.v", "dataset/RTL/103.uart_tx.clk.v", "dataset_augment/RTL/104.mac.clk.v")


def toy_text(i: int) -> str:
    return (CN / TEXTS[i]).read_text()


def _groups(cache):
    return dedup_index(build_index(CN, cache), CN, cache, 0.8, "structure")


def write_leakage(folder, cache, leaked=("101_counter",), threshold=0.8, sources=None, regroup=False,
                  other_kept=False, drop=None, match=0.8, config="toy"):
    """A leakage-tool output folder for the toy CircuitNet (groups as ours unless told otherwise)."""
    folder.mkdir(parents=True, exist_ok=True)
    groups = [g["group"] for g in _groups(cache)]
    if regroup:                                     # a different partition: every design on its own
        groups = [[m] for g in groups for m in g]
    rows = []
    for gi, members in enumerate(groups):
        for j, m in enumerate(members):
            if drop and m in drop:
                continue
            kept = (j == len(members) - 1) if other_kept else (j == 0)
            rows.append({"id": m, "group": gi, "group_size": len(members), "kept": int(kept),
                         "group_leaked": int(any(x in leaked for x in members)), "group_max_similarity": 0.5})
    with open(folder / "dedup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"sources": sources or [str(FIX / "data.jsonl")], "threshold": match, "config": config,
               "dedup": {"threshold": threshold, "groups": len(groups)}}
    (folder / "report.json").write_text(json.dumps({"summary": summary, "designs": {}}))
    return folder


def _value(design_id: str, salt: str) -> float:
    return 1.0 + int(hashlib.md5((salt + design_id).encode()).hexdigest()[:6], 16) / 2 ** 24 * 9


@pytest.fixture(scope="module", autouse=True)
def toy_targets():
    from ppa_kernel.inputs.targets import TARGETS, register_target
    register_target("toy_a")(lambda entries, data: np.array([_value(e["id"], "a") for e in entries]))
    register_target("toy_b")(lambda entries, data: np.array([_value(e["id"], "b") for e in entries]))
    yield
    TARGETS.pop("toy_a", None)
    TARGETS.pop("toy_b", None)


def kernel_config(tmp, base_path, leakage, **sections):
    """Write a kernel config for the toy data (2 folds, rank-2 LoRA, CPU, small tiles); returns its path."""
    cfg = {"base": {"config": base_path},
           "dataset": {"data_dir": str(CN), "leakage_dir": str(leakage)},
           "targets": {"kind": "custom", "names": ["toy_a", "toy_b"],
                       "transforms": {"toy_a": "log10", "toy_b": "none"}},
           "validation": {"folds": 2}, "ntk": {"lora_r": 2, "shard_designs": 2, "keep": 0.3},
           "kernel": {"device": "cpu", "tile_columns": 64}, "out_dir": str(tmp / "pk")}
    for k, v in sections.items():
        cfg[k] = {**cfg.get(k, {}), **v}
    path = tmp / "kernel.json"
    path.write_text(json.dumps(cfg))
    return str(path)


@pytest.fixture
def kc(trained_run, tmp_path):
    """``(kernel config path, tmp folder)`` on the trained toy run with a matching leakage folder."""
    path, run = trained_run
    leak = write_leakage(tmp_path / "leak", run.parents[1] / "cache")
    return kernel_config(tmp_path, path, leak), tmp_path


def loaded(setup):
    """The setup's model with its weights."""
    from mlops.loading import load_model
    return load_model(setup.cfg, training=False, checkpoint_dir=str(setup.checkpoint) if setup.checkpoint else None)


def cache_dirs(root, stage):
    """Names of a stage's cache folders."""
    return sorted(p.name for p in (root / "cache" / stage).glob("*")) if (root / "cache" / stage).exists() else []


@pytest.fixture
def raw_grad(kc):
    """``(RawGrad, texts, embeddings before the LoRA, probe, lm)``: layer 0.5 (blocks 0, 1), no checkpointing."""
    from ppa_kernel.gradients.diff_embed import DiffEmbedder
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    path, _ = kc
    setup = load_kernel_config(path, ['embedding.layers=[0.5]', "ntk.gradient_checkpointing=false"])
    lm = loaded(setup)
    texts = [toy_text(i) for i in range(3)]
    before = DiffEmbedder(setup.cfg, lm)
    embs = [before.embed(t) for t in texts]
    rg = RawGrad(setup.kcfg, setup.cfg, lm)
    rg.set_seed(0)
    probe = fit_probe(np.stack([e[0] for e in embs]), np.random.default_rng(0).standard_normal((3, 2)), 0.1)
    return rg, texts, embs, probe, lm
