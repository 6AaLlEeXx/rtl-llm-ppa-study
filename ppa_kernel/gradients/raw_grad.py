"""Raw gradient (eNTK) features: gradients of the probe's outputs with respect to the new LoRA's B.

The model is f(x) = probe(e(x)): a linear probe on a differentiable embedding (``diff_embed.py``), with the
new LoRA (``ntk_lora.py``) inside the LLM. ``RawGrad.design_grads`` returns, for one design and one or several
probes (one per fold), the gradient of every output with respect to every B matrix ("piece").

A design can have several chunks, and its vector combines the chunk vectors v_c. The gradient is computed in
two steps, so the LLM runs once per chunk however many outputs there are:

1. ``_output_vjps``: dF/dv_c for every (probe, output) from the stored chunk vectors (cheap: no LLM);
2. every chunk is run once with a graph, and dF/dv_c is backpropagated through it (vector-Jacobian
   products); the gradients are summed over chunks before any transform. The (probe, output) vectors are
   backpropagated together, ``ntk.backward_batch`` at a time (``torch.autograd.grad(is_grads_batched=True)``):
   with activation checkpointing every backward pass recomputes the forward, so one pass for all vectors
   instead of one each saves most of the time. Results are the same (bit-identical on CPU).

Before a chunk's gradient is used, its recomputed vector is compared with the stored one (another model
state would give gradients of another model). The probe pieces are analytic (``kernels/probe.py``).
"""
from __future__ import annotations

import numpy as np
import torch

from embedding.core.reading.hidden import resolve_layers
from mlops.loading import find_blocks
from mlops.loading.model import enable_activation_checkpointing

from ..features.layout import PieceLayout
from ..features.transforms import get_transform, probe_features
from .diff_embed import DiffEmbedder
from .ntk_lora import ADAPTER, NtkLora, ntk_target_regex  # noqa: F401  (old import path)

RECOMPUTE_TOLERANCE = 1e-3          # max |recomputed - stored| / max(1, max |stored|) of a chunk vector


class RawGrad:
    """Gradient features of a model + probe with respect to the new LoRA's B.

    Typical use::

        rg = RawGrad(kcfg, cfg, lm)           # attaches the new LoRA (lm.model may become a PEFT wrapper)
        rg.set_seed(0)
        feats = rg.design_features(chunks, chunk_vecs, ntok, [probe])   # [probe][output] -> transformed pieces

    Raises:
        ValueError: ``embedding.layers`` reads only layer 0 (no block to attach a LoRA to).
    """

    def __init__(self, kcfg: dict, cfg: dict, lm):
        n = kcfg["ntk"]
        self.kind, self.keep = n["transform"], n["keep"]
        self.transform = get_transform(self.kind)
        n_blocks = max(resolve_layers(cfg["embedding"]["layers"], len(find_blocks(lm.model)[1])))
        if n_blocks == 0:
            raise ValueError("embedding.layers reads only layer 0 (the token embeddings): no block to attach a LoRA to")
        self.lora = NtkLora(lm, n_blocks, n["lora_r"], n["lora_alpha"])
        if n["gradient_checkpointing"] and not getattr(lm.model, "_ppa_checkpointing", False):
            enable_activation_checkpointing(lm.model)
            lm.model._ppa_checkpointing = True
        self.diff = DiffEmbedder(cfg, lm)               # built after the LoRA: it must see the wrapped model
        self.layout = PieceLayout([nm for nm, _ in self.lora.pieces], [p.numel() for _, p in self.lora.pieces],
                                  self.lora.blocks, self.transform.ternary)
        self.params = [p for _, p in self.lora.pieces]
        self.backward_batch = n.get("backward_batch")          # vectors per backward pass; None = all

    def set_seed(self, seed: int) -> None:
        """Draw the new LoRA's A for ``seed`` (B = 0)."""
        self.lora.set_seed(seed)

    # ------------------------------------------------------------------ gradients
    def design_grads(self, chunks: list[list[int]], chunk_vecs: np.ndarray, ntok: np.ndarray,
                     probes: list) -> list[list[list[torch.Tensor]]]:
        """Raw gradients ``[probe][output][piece]`` of one design.

        Args:
            chunks: the design's chunk token ids (``DiffEmbedder.chunks``).
            chunk_vecs: the stored chunk vectors [n, D'] (no-grad embeddings of the same model).
            ntok: token count of every chunk.
            probes: ``LinearProbe`` objects (one per fold); moved to the model's device.

        Raises:
            RuntimeError: B is not zero, a recomputed chunk vector differs from the stored one, a piece gets
                no gradient, or a gradient is not finite.
        """
        self.lora.check_zero()
        dev = self.params[0].device
        probes = [p.to(dev) for p in probes]                  # nn.Module.to moves the probe itself
        V = torch.tensor(chunk_vecs, dtype=torch.float32, device=dev, requires_grad=True)
        e = self.diff.design_vector(V, ntok)
        outs = [p(e) for p in probes]
        d = outs[0].shape[0]
        pairs = [(i, k) for i in range(len(probes)) for k in range(d)]
        dV = self._output_vjps(outs, pairs, V)
        grads = [[torch.zeros_like(p) for p in self.params] for _ in pairs]
        for c, ids in enumerate(chunks):
            v = self._recompute_chunk(ids, V[c].detach())
            self._add_chunk_grads(v, [u[c] for u in dV], grads)
        self._check_finite(grads)
        return [[grads[i * d + k] for k in range(d)] for i in range(len(probes))]

    @staticmethod
    def _output_vjps(outs: list[torch.Tensor], pairs: list[tuple[int, int]], V: torch.Tensor) -> list[torch.Tensor]:
        """dF/dV [n, D'] for every (probe, output) pair, through the probe and the chunk combination only."""
        return [torch.autograd.grad(outs[i][k], V, retain_graph=True)[0].detach() for i, k in pairs]

    def _recompute_chunk(self, ids: list[int], stored: torch.Tensor) -> torch.Tensor:
        """The chunk's vector with its autograd graph; stops if it differs from the stored vector."""
        with torch.enable_grad():
            v = self.diff.chunk_vector(ids)
        gap = (v.detach() - stored).abs().max().item() / max(1.0, stored.abs().max().item())
        if gap > RECOMPUTE_TOLERANCE:
            raise RuntimeError(f"a recomputed chunk vector differs from the stored embedding by {gap:.2e}; "
                               "the cached embeddings were made with another model state")
        return v

    def _add_chunk_grads(self, v: torch.Tensor, upstream: list[torch.Tensor], grads: list[list[torch.Tensor]]) -> None:
        """grads[pair][piece] += (dF/dv)^T dv/dB for one chunk, ``ntk.backward_batch`` pairs per backward pass.

        Raises:
            RuntimeError: a piece gets no gradient, or the GPU runs out of memory (with the setting to lower).
        """
        n = len(upstream)
        step = self.backward_batch or n
        for s in range(0, n, step):
            U = upstream[s:s + step]
            keep = s + step < n                                   # the graph is needed again for the next group
            try:
                if len(U) == 1:
                    gs = [g if g is None else g[None]
                          for g in torch.autograd.grad(v, self.params, grad_outputs=U[0], retain_graph=keep, allow_unused=True)]
                else:
                    gs = torch.autograd.grad(v, self.params, grad_outputs=torch.stack(U), retain_graph=keep,
                                             allow_unused=True, is_grads_batched=True)
            except torch.cuda.OutOfMemoryError as err:
                raise RuntimeError(f"out of GPU memory in a backward pass over {len(U)} gradient vectors; set "
                                   "ntk.backward_batch to a smaller number (1 = one vector at a time)") from err
            for m, g in enumerate(gs):
                if g is None:
                    raise RuntimeError(f"LoRA piece {self.layout.names[m]} gets no gradient (above the read layer?)")
                for j in range(len(U)):
                    grads[s + j][m] += g[j]

    def _check_finite(self, grads: list[list[torch.Tensor]]) -> None:
        """Stop on NaN / inf gradients (an overflow in a low-precision model dtype)."""
        bad = [self.layout.names[m] for per in grads for m, g in enumerate(per) if not bool(torch.isfinite(g).all())]
        if bad:
            raise RuntimeError(f"non-finite gradients in {bad[:3]} (overflow in model.dtype?); try model.dtype=float32")

    # ------------------------------------------------------------------ features
    def design_features(self, chunks, chunk_vecs, ntok, probes) -> list[list[list[torch.Tensor]]]:
        """Transformed pieces ``[probe][output][piece]`` (``ntk.transform``, ``ntk.keep``)."""
        raw = self.design_grads(chunks, chunk_vecs, ntok, probes)
        return [[[self.transform.piece(g.detach().reshape(-1), self.keep) for g in out] for out in per] for per in raw]

    def pair_kernel(self, text_a: str, text_b: str, probe) -> np.ndarray:
        """The [d, d] eNTK block of one pair of designs (LoRA part + probe part), computed directly.

        For inspection and tests: the pipeline computes the same numbers from stored features. z is standardised
        in float64 exactly as the pipeline does (``run/stages.FoldProbe.z``), so ties in |z| break the same way.
        """
        feats, zs = [], []
        mu, sigma = probe.mu.double().cpu().numpy(), probe.sigma.double().cpu().numpy()
        for t in (text_a, text_b):
            e, vecs, ntok = self.diff.embed(t)
            feats.append(self.design_features(self.diff.chunks(t), vecs, ntok, [probe])[0])
            zs.append((e.astype(np.float64) - mu) / sigma)
        d = len(feats[0])
        K = np.array([[sum(float((a.float() * b.float()).sum()) for a, b in zip(feats[0][k], feats[1][l]))
                       for l in range(d)] for k in range(d)])
        pa, pb = (probe_features(z, self.kind, self.keep) for z in zs)
        return K + np.eye(d) * (float(pa @ pb) + 1.0)
