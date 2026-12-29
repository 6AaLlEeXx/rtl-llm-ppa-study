"""LLaDA (masked diffusion) - everything specific to diffusion language models.

    objective.py   training loss (masked-diffusion ELBO) and likelihood-bound evaluation
    readout.py     where the embedding answer sits ([MASK] answer slots)

``mlops/encoders/causal_lm/`` implements the same interface for the autoregressive baseline.
"""
from . import objective, readout  # noqa: F401
