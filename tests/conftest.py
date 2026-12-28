"""Shared test setup: tiny offline models and data (tests/fixtures/), CPU only, nothing downloaded.

``toy_cfg`` writes a config whose every path points into a temporary folder, so tests never touch
``runs/`` or ``embeddings/``. ``cli`` runs a ``cli.py`` command in-process. ``--update-golden``
rewrites the golden files instead of comparing against them (only when a change is *meant* to change
the vectors or prompts; see tests/README.md).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""               # CPU: the same numbers on every machine
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures"
GOLDEN = Path(__file__).resolve().parent / "golden"
sys.path.insert(0, str(ROOT))

DIFFUSION = str(FIX / "toy" / "diffusion")
CAUSAL = str(FIX / "toy" / "causal")


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true", help="rewrite tests/golden/* instead of comparing")


@pytest.fixture(scope="session")
def update_golden(request) -> bool:
    return request.config.getoption("--update-golden")


def base_config(tmp: Path) -> dict:
    """A complete toy config (only the keys that differ from mlops/configs/default.json)."""
    return {
        # the settings before the arena changes (row split, full loss, token matching, ...): the golden
        # vectors come from runs trained with them; tests of the new defaults override them
        "extends": "legacy_extended.json",
        "run_name": "toy",
        "output_dir": str(tmp / "runs"), "embeddings_dir": str(tmp / "emb"),
        # toy models: random weights cannot pass the model checks (cli.py doctor --model); test_models.py tests them
        "model": {"name": DIFFUSION, "family": "diffusion", "dtype": "float32", "require_contract": False,
                  "prediction_shift": 0},
        "baseline": {"model": CAUSAL},
        "data": {"sources": [{"path": str(FIX / "data.jsonl"), "prompt": "{instruction}\n\n{input}", "response": "{output}"}],
                 "num_proc": 1, "cache_dir": str(tmp / "cache"), "max_length": 512, "val_fraction": 0.15,
                 },
        "training": {"micro_batch_size": 2, "grad_accum_steps": 2, "max_steps": 4, "warmup_steps": 1, "log_every": 1,
                     "eval_every": 2, "save_every": 2, "eval_max_batches": 2, "eval_mc_samples": 1,
                     "final_eval_mc_samples": 1, "match_estimate_batches": 4, "num_workers": 0, "lr": 3e-3,
                     "eval_at_start": False},
        "embedding": {"max_tokens_per_batch": 1500},
        "rtl": {"designs_dir": str(FIX / "designs"), "chunk_tokens": 192, "min_overlap_tokens": 16,
                "yosys": {"enabled": False}},
        "simple_features": {"out_dir": str(tmp / "features")},
    }


@pytest.fixture
def toy_cfg(tmp_path):
    """Write the toy config into a fresh temporary folder; returns ``(path, folder)``."""
    path = tmp_path / "toy.json"
    path.write_text(json.dumps(base_config(tmp_path), indent=2))
    return str(path), tmp_path


@pytest.fixture(scope="session")
def session_cfg(tmp_path_factory):
    """One toy config shared by a whole test session (for runs that are expensive to repeat)."""
    tmp = tmp_path_factory.mktemp("session")
    path = tmp / "toy.json"
    path.write_text(json.dumps(base_config(tmp), indent=2))
    return str(path), tmp


@pytest.fixture(scope="session")
def toy_coder(tmp_path_factory):
    """Register ``toy-coder``: an inference-only causal model (like RTLCoder), a copy of the toy causal LM
    (its own folder, so the plain causal path does not resolve to this registry entry)."""
    import shutil
    from mlops.loading.registry import MODEL_REGISTRY
    folder = tmp_path_factory.mktemp("models") / "coder"
    shutil.copytree(CAUSAL, folder)
    MODEL_REGISTRY["toy-coder"] = {"hf_id": str(folder), "family": "autoregressive", "instruct": False,
                                   "inference_only": True, "prompt_style": "plain"}
    yield "toy-coder"
    MODEL_REGISTRY.pop("toy-coder", None)


def run_cli(*argv: str) -> None:
    """Run ``python cli.py <argv>`` in this process."""
    import cli
    cli.main([str(a) for a in argv])


@pytest.fixture(scope="session")
def cli():
    return run_cli


@pytest.fixture(scope="session")
def trained_run(session_cfg):
    """A LoRA run of the toy LLaDA stand-in, trained once per session: ``(config path, run folder)``."""
    path, tmp = session_cfg
    run_cli("train", path)
    return path, tmp / "runs" / "toy"
