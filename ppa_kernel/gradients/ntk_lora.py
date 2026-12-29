"""The new LoRA ("ntk") whose B matrices carry the gradient features.

It is attached on top of whatever the model already has: a trained adapter stays a separate, frozen
adapter (both are active); a full fine-tune's weights stay as they are. The new LoRA

* sits on every linear layer of the blocks up to the deepest read layer (blocks above it would get no
  gradient; MoE routers are left out);
* has B = 0, so the model is unchanged and grad_A f = 0: only B carries features;
* has A drawn from U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (PEFT's default scale) with a CPU generator seeded
  by the LoRA seed, so a seed gives the same A on every device;
* has no dropout; the model is in eval mode; only B requires gradients, in float32.
"""
from __future__ import annotations

import math
import re

import torch
from torch import nn

from mlops.loading import find_blocks

ADAPTER = "ntk"


def _base(model):
    """The plain model under a PEFT wrapper (or the model itself)."""
    from peft import PeftModel
    return model.get_base_model() if isinstance(model, PeftModel) else model


def ntk_target_regex(model: nn.Module, n_blocks: int) -> str:
    """PEFT ``target_modules`` regex: every linear layer inside blocks 0 .. n_blocks-1 (MoE routers excluded).

    Works on a plain model and on one that already carries LoRA adapters (their inner A/B layers and the
    wrapped ``base_layer`` are not targets; the wrapped linear layer is).

    Raises:
        RuntimeError: there is no linear layer in those blocks.
    """
    base = _base(model)
    prefix, _ = find_blocks(base)
    leaves = set()
    for name, m in base.named_modules():
        hit = re.match(rf"{re.escape(prefix)}\.(\d+)\.", name)
        if not hit or int(hit.group(1)) >= n_blocks:
            continue
        parts = name.split(".")
        if any(p.startswith("lora_") or p == "base_layer" for p in parts):
            continue
        if hasattr(m, "base_layer") or isinstance(m, nn.Linear):
            if parts[-1] not in {"gate", "router"}:
                leaves.add(parts[-1])
    if not leaves:
        raise RuntimeError(f"no linear layers inside blocks 0..{n_blocks - 1}")
    blocks = "|".join(str(i) for i in range(n_blocks))
    return rf"{re.escape(prefix)}\.(?:{blocks})\.(?:.*\.)?(?:{'|'.join(sorted(leaves))})"


class NtkLora:
    """The new LoRA on a loaded model (``mlops.loading.Loaded``; ``lm.model`` may be replaced by a PEFT wrapper).

    Attributes:
        pieces: ``[(name, B parameter)]`` in model order (= block order).
        blocks: block index of every piece.

    Raises:
        RuntimeError: the model already has an adapter named "ntk", or the new LoRA got no B matrix.
    """

    def __init__(self, lm, n_blocks: int, r: int, alpha: float):
        from peft import LoraConfig, PeftModel, get_peft_model
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                            target_modules=ntk_target_regex(lm.model, n_blocks))
        if isinstance(lm.model, PeftModel):                        # trained adapter: add ours, keep both active
            if ADAPTER in lm.model.peft_config:
                raise RuntimeError(f"the model already has an adapter named {ADAPTER!r}")
            active = list(lm.model.base_model.active_adapters)
            lm.model.add_adapter(ADAPTER, config)
            lm.model.base_model.set_adapter(active + [ADAPTER])
        else:
            lm.model = get_peft_model(lm.model, config, adapter_name=ADAPTER)
        lm.model.eval()
        self.lm = lm
        prefix, _ = find_blocks(lm.model)
        self.pieces, self.blocks, self._a = [], [], []
        for name, p in lm.model.named_parameters():
            mine = f".{ADAPTER}." in name
            p.requires_grad = mine and ".lora_B." in name           # everything else frozen, A too
            if mine:
                p.data = p.data.float()
                if ".lora_B." in name:
                    self.pieces.append((name, p))
                    self.blocks.append(int(re.match(rf"{re.escape(prefix)}\.(\d+)\.", name).group(1)))
                else:
                    self._a.append(p)
        if not self.pieces:
            raise RuntimeError("the new LoRA has no B matrices")

    def set_seed(self, seed: int) -> None:
        """A from U(-1/sqrt(fan_in), 1/sqrt(fan_in)) with a CPU generator seeded by ``seed``; B = 0."""
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for a in self._a:
                bound = 1.0 / math.sqrt(a.shape[1])
                a.copy_((torch.rand(a.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound)
            for _, b in self.pieces:
                b.zero_()

    def check_zero(self) -> None:
        """The new LoRA must not change the model: every B exactly 0.

        Raises:
            RuntimeError: some B is not zero.
        """
        if any(bool(b.detach().abs().max() != 0) for _, b in self.pieces):
            raise RuntimeError("the new LoRA's B is not zero, so the model is not the one the probe was fitted on")
