"""The command line keeps its interface: commands, old names, options and their errors."""
from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import ROOT


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "cli.py"), *args], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("args", [["--help"], ["experiments", "no_reasoning", "--help"],
                                  ["experiments", "--simple", "--help"], ["features", "--help"], ["smoke", "--help"]])
def test_help(args):
    p = run(*args)
    assert p.returncode == 0, p.stderr[-1000:]


@pytest.mark.parametrize("name", ["experiments", "experiment", "inhouse_exps"])
def test_experiment_command_names(name):
    p = run(name, "no_reasoning", "--list")
    assert p.returncode == 0 and "01_answer_ppa" in p.stdout and "16_answer_code_mean" in p.stdout


def test_experiment_lists():
    out = run("experiments", "no_reasoning", "--list").stdout
    for name in ("17_raw_code_mean", "21_raw_robust_code_mean", "22_deeprtl_no_boiler_answer", "29_deeprtl_boiler_robust_masked_mean",
                 "30_raw_code_last_token", "31_answer_poem", "32_code_mean_poem"):
        assert name in out
    some = run("experiments", "no_reasoning", "--list", "--variants", "02,17-19").stdout
    assert "02_answer_function_prompt" in some and "19_raw_code_mean_mid_layer" in some
    assert "01_answer_ppa" not in some and "20_raw" not in some


@pytest.mark.parametrize("args, message", [
    (["experiments", "nonsense"], "usage: cli.py experiments"),
    (["experiments", "reasoning"], "experiment was removed"),
    (["experiments", "comments", "--list"], "experiment was removed"),
    (["embed", "llada_instruct.json", "--dedup"], "only apply to --circuitnet"),
    (["embed", "llada_instruct.json", "--circuitnet", "/x", "--only", "a"], "do not apply to --circuitnet"),
    (["experiments", "no_reasoning", "--simple", "--dataset", "circuitnet"], "RTL-Dataset only"),
    (["train", "llada_instruct.json", "traning.lr=1"], "did you mean training"),
    (["train", "rtlcoder.json"], "inference-only"),
])
def test_errors(args, message):
    p = run(*args)
    assert p.returncode != 0 and message in p.stdout + p.stderr, (p.stdout + p.stderr)[-1500:]


def test_cuda_allocator_default():
    """cli.py sets expandable segments before torch is imported (an explicit setting wins)."""
    import os
    import cli  # noqa: F401
    assert "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") or \
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
