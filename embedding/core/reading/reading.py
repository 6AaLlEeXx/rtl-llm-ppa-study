"""Steps 3-4 of an embedding: read the (fully written) input into one vector per item.

``Reader`` does one forward pass, stopped after the deepest chosen layer, pools every chosen layer
(pooling.py), L2-normalises each layer and averages or concatenates them. ``RobustReader`` reads
``num_views`` randomly masked copies of the input and averages them (``embedding.robust``).
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

from .hidden import capture_hidden
from .pooling import pool
from ..input.roles import CODE, PAD, PROMPT


class Reader:
    """One read of the input: hidden states of ``layers`` -> pooled, layer-combined vectors.

    Attributes:
        needs: family capabilities this reader requires (none).
    """
    needs: dict[str, str] = {}

    def __init__(self, model, layers: list[int], ecfg: dict, n_fields: int, shift: int = 0):
        """
        Args:
            model: the loaded network.
            layers: block indices to read (``hidden.resolve_layers``).
            ecfg: ``cfg["embedding"]`` (pooling, token_norm, layer_aggregation, answer_fields).
            n_fields: number of property fields (0 = off).
            shift: 1 if the model predicts token i at position i - 1 (pooling.py ``read_at``).
        """
        self.model, self.layers, self.ecfg, self.n_fields, self.shift = model, layers, ecfg, n_fields, shift

    def layers_vector(self, hidden: dict, roles, extra=None, masked=None) -> torch.Tensor:
        """Pooled, per-layer normalised, layer-combined vectors from captured hidden states.

        Args:
            hidden: layer -> [B, T, D] hidden states (``capture_hidden``).
            roles: [B, T] token roles.
            extra: optional [B, T] bool of masked positions pooled with the answer
                (robust vectors, ``pool_over="masked_and_answer"``).
            masked: optional [B, T] bool of the positions this robust view masked (``masked_mean``).

        Returns:
            [B, D'] vectors: every strategy in ``embedding.pooling`` concatenated,
            each layer L2-normalised, then averaged or concatenated over layers
            (``layer_aggregation``). Not yet normalised as a whole.
        """
        mode = self.ecfg["answer_fields"]["pooling"]
        per_layer = []
        for layer in self.layers:
            h = hidden[layer]
            if self.ecfg.get("token_norm") == "layernorm":
                h = F.layer_norm(h.float(), h.shape[-1:])
            v = torch.cat([pool(h, roles, how, self.n_fields, mode, extra if how == "answer" else None, masked, self.shift)
                           for how in self.ecfg["pooling"]], -1)
            per_layer.append(F.normalize(v, dim=-1))      # equal scale for every layer
        return torch.stack(per_layer).mean(0) if self.ecfg["layer_aggregation"] == "mean" else torch.cat(per_layer, -1)

    def vector(self, ids, roles, extra=None, masked=None) -> torch.Tensor:
        """One forward pass (stopped after the deepest layer) -> ``layers_vector``."""
        hidden = capture_hidden(self.model, ids, (roles != PAD).long(), self.layers)
        return self.layers_vector(hidden, roles, extra, masked)

    def read(self, ids, roles) -> torch.Tensor:
        """The embedding of the fully written input: [B, D'] (not yet normalised as a whole)."""
        return self.vector(ids, roles)


class RobustReader(Reader):
    """Robust vectors (``embedding.robust``): the average over ``num_views`` randomly masked copies.

    Each view replaces a random fraction ``mask_temperature`` of the ``maskable`` part by [MASK] and
    pools the answer positions (or, with ``pool_over="masked_and_answer"``, also the masked ones;
    the pooling ``masked_mean`` pools only the masked ones). The
    masks of every item are seeded by its own tokens, so an item gets the same vector whatever else is
    in the batch or the run (e.g. with --only).
    """
    needs = {"masking": "robust vectors"}

    def __init__(self, model, layers: list[int], ecfg: dict, n_fields: int, mask_id: int, seed: int, shift: int = 0):
        super().__init__(model, layers, ecfg, n_fields, shift)
        self.rcfg, self.mask_id, self.seed = ecfg["robust"], mask_id, seed

    def maskable(self, roles) -> torch.Tensor:
        """Positions that may be replaced by [MASK] (``embedding.robust.maskable``).

        Args:
            roles: [B, T] token roles.

        Returns:
            [B, T] bool: "prefix" = instruction text before the code, "code" = the
            code, "full" = both plus the text after the code. Never BOS / the first
            token, the answer slots or padding.
        """
        code = roles == CODE
        before_code = (roles == PROMPT) & (code.long().cumsum(1) == 0)
        part = {"prefix": before_code, "code": code, "full": (roles == PROMPT) | code}[self.rcfg["maskable"]]
        part[:, 0] = False                                   # keep BOS / the template's first token
        return part

    def read(self, ids, roles) -> torch.Tensor:
        """The average of ``num_views`` masked views of the input."""
        maskable = self.maskable(roles)
        draws = []
        for b in range(ids.shape[0]):
            pos = (roles[b] != PAD).nonzero().squeeze(1).cpu()          # real tokens, padding-independent
            real = ids[b][pos].tolist()
            seed = int(hashlib.md5(repr((self.seed, real)).encode()).hexdigest()[:15], 16)
            g = torch.Generator(device="cpu").manual_seed(seed)
            d = torch.ones((self.rcfg["num_views"], ids.shape[1]))      # padding: never masked
            d[:, pos] = torch.rand((self.rcfg["num_views"], len(pos)), generator=g)
            draws.append(d)
        draws = torch.stack(draws, 1).to(ids.device)          # [views, B, T]
        views = []
        for v in range(self.rcfg["num_views"]):
            masked = maskable & (draws[v] < self.rcfg["mask_temperature"])
            view_ids = torch.where(masked, torch.full_like(ids, self.mask_id), ids)
            extra = masked if self.rcfg["pool_over"] == "masked_and_answer" else None
            views.append(self.vector(view_ids, roles, extra, masked))
        return torch.stack(views).mean(0)
