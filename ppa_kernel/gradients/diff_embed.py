"""Differentiable embeddings: the vectors of ``embedding/core/Embedder``, with the autograd graph kept.

The parts are the Embedder's own (``Layout.build`` and ``pad``, the ``Reader``'s layer pooling,
``Outputs.norm``), run one chunk at a time. The read is ``Reader.vector`` with the undecorated
``capture_hidden`` (the original is wrapped in ``torch.no_grad``), so under ``torch.enable_grad()`` the
vector is a differentiable function of the model's trainable parameters. A design's vector combines
its chunk vectors exactly as ``cli.py embed --circuitnet`` does: each chunk L2-normalised
(``rtl.normalize_chunks``), averaged with weights proportional to its token count, normalised.

Only strategies whose vector is one deterministic forward pass of fixed text are supported:

    supported   poolings answer, code_mean, code_max, all_mean, last_token; every prompt preset; raw_code; answer
                fields; layers, layer_aggregation, token_norm, normalize
    rejected    robust.enabled and masked_mean (a random multi-view average)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from embedding.core.embedder import Embedder
from embedding.core.reading.hidden import capture_hidden
from embedding.core.input.roles import PAD
from embedding.pipelines.designs import check_context
from embedding.rtl.chunking import chunk_design

SUPPORTED_POOLINGS = {"answer", "code_mean", "code_max", "all_mean", "last_token"}
_capture = capture_hidden.__wrapped__                 # the same function without its no_grad decorator


def check_supported(cfg: dict) -> None:
    """Stop if the embedding strategy is not differentiable (see the module docstring).

    Raises:
        ValueError: listing every unsupported setting and what is supported.
    """
    e = cfg["embedding"]
    bad = []
    if e["robust"]["enabled"]:
        bad.append("embedding.robust.enabled (an average over random masked views)")
    bad += [f"embedding.pooling {p!r}" for p in e["pooling"] if p not in SUPPORTED_POOLINGS]
    if bad:
        raise ValueError("ppa_kernel needs a differentiable embedding; not supported:\n  " + "\n  ".join(bad) +
                         f"\nSupported: poolings {sorted(SUPPORTED_POOLINGS)}, every prompt preset, raw_code, "
                         "answer fields, layers / layer_aggregation / token_norm / normalize.")


def combine(chunk_vecs: torch.Tensor, n_tokens: torch.Tensor, normalize_chunks: bool) -> torch.Tensor:
    """A design's vector from its chunk vectors [n, D] (``designs.combine_chunks``, token-weighted)."""
    v = F.normalize(chunk_vecs, dim=-1, eps=1e-12) if normalize_chunks else chunk_vecs
    w = n_tokens.to(v.dtype) / n_tokens.sum()
    return F.normalize((v * w[:, None]).sum(0), dim=0, eps=1e-12)


class DiffEmbedder:
    """Chunk and design vectors of one (already loaded) model with the config's embedding strategy.

    Build a new one after the model object changes (e.g. ``NtkLora`` wrapped it in PEFT).
    """

    def __init__(self, cfg: dict, lm):
        check_supported(cfg)
        self.cfg, self.rcfg = cfg, cfg["rtl"]
        self.emb = Embedder(cfg, loaded=lm)
        self.tok, self.layers = self.emb.tok, self.emb.layers
        check_context(self.emb, self.rcfg["chunk_tokens"])

    def chunks(self, text: str) -> list[list[int]]:
        """Token ids of the design's chunks (module-aware, as ``cli.py embed``)."""
        return [c.ids for c in chunk_design(text, self.tok, self.rcfg["chunk_tokens"], self.rcfg["min_overlap_tokens"])]

    def chunk_vector(self, code_ids: list[int]) -> torch.Tensor:
        """[D'] float32 vector of one chunk; differentiable when gradients are enabled."""
        ids, roles = self.emb.pad([self.emb.build(code_ids)])
        reader = self.emb.reader                      # Reader.vector, with gradients when enabled
        hidden = _capture(reader.model, ids, (roles != PAD).long(), reader.layers)
        return self.emb.outputs.norm(reader.layers_vector(hidden, roles))[0].float()

    def design_vector(self, chunk_vecs: torch.Tensor, n_tokens) -> torch.Tensor:
        """Combine chunk vectors [n, D'] into the design vector [D']."""
        return combine(chunk_vecs, torch.as_tensor(n_tokens, device=chunk_vecs.device), self.rcfg["normalize_chunks"])

    @torch.no_grad()
    def embed(self, text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(design vector [D'], chunk vectors [n, D'], chunk token counts [n])`` without gradients."""
        chunks = self.chunks(text)
        if not chunks:
            raise ValueError("the design has no code to embed (no chunk)")
        vecs = torch.stack([self.chunk_vector(c) for c in chunks])
        ntok = np.array([len(c) for c in chunks], dtype=np.float32)
        return self.design_vector(vecs, ntok).cpu().numpy(), vecs.cpu().numpy(), ntok
