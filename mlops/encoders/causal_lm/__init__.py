"""Causal language models (the LLaMA-3 baseline, inference-only RTLCoder) - everything specific to them.

    objective.py   next-token loss and exact likelihood evaluation, on the same target tokens as LLaDA
    readout.py     where the embedding answer sits (last token)

Run it with ``python cli.py train|embed|experiment ... --model llama`` (same config as for LLaDA).

Same interface as ``mlops/encoders/diffusion_rtl/``; see README.md in this folder.
"""
from . import objective, readout  # noqa: F401
