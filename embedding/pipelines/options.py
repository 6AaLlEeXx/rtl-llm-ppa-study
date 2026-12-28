"""Command-line options that several commands share, defined once (same names, defaults and meaning).

Used by ``cli.py embed``, ``cli.py experiments`` (embedding/pipelines/experiment.py) and
``tools/leakage.py``. ``scope`` only prefixes the help text, e.g. "[embed --circuitnet]".
"""
from __future__ import annotations

import argparse


def add_dedup_options(ap: argparse.ArgumentParser, scope: str, dedup_help: str, keep_note: str = "") -> None:
    """``--dedup``, ``--dedup-threshold`` (default 0.8) and ``--dedup-keep`` (default: the best-written copy)."""
    ap.add_argument("--dedup", action="store_true", help=f"{scope} {dedup_help}")
    ap.add_argument("--dedup-threshold", type=float, default=0.8,
                    help=f"{scope} code similarity of duplicates (default 0.8)")
    ap.add_argument("--dedup-keep", choices=["structure", "lowest_id"], default="structure",
                    help=f"{scope} which duplicate of a group is kept: the best-written copy (comments, indentation; "
                         f"default) or the lowest id{keep_note}")


def add_circuitnet_options(ap: argparse.ArgumentParser, scope: str) -> None:
    """``--limit``, ``--package-size`` (default 64) and the dedup options of a CircuitNet run."""
    ap.add_argument("--limit", type=int, help=f"{scope} number of designs in total (default: all)")
    ap.add_argument("--package-size", type=int, default=64, help=f"{scope} designs per package file")
    add_dedup_options(ap, scope, "keep one design per group of near-duplicates, with the group's mean labels")


def add_weights_options(ap: argparse.ArgumentParser, scope: str, results: str) -> None:
    """``--checkpoint`` and ``--pretrained`` (``mlops/loading/weights.py`` decides what they mean)."""
    ap.add_argument("--checkpoint", help=f"{scope} trained weights folder instead of the automatic choice "
                                         "(none = the pre-trained model, as --pretrained)")
    ap.add_argument("--pretrained", action="store_true",
                    help=f"{scope} the pre-trained model (LLaDA, or LLaMA with --model llama), no fine-tuning; "
                         f"results go to {results}")
