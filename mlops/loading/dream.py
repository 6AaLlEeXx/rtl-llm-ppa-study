"""Dream-family diffusion models (DiffuCoder, Dream-Coder, Dream): make them behave like LLaDA for every caller.

Dream models are converted autoregressive models (Qwen2.5) and keep two habits that LLaDA does not have
(checked against the official Dream SFT trainer, github.com/DreamLM/Dream, src/trainer/fsdp_sft_trainer.py,
and DiffuCoder's generation code):

1. **Shifted predictions.** The logits at position i predict token i + 1, as in the AR model they started
   from; their trainer scores token i with ``torch.cat([logits[:, :1], logits[:, :-1]], 1)``. The forward
   hook below applies exactly that shift to ``output.logits``, so the masked-diffusion loss, the evaluation
   and every check see "the logits at i are about token i", as for LLaDA. Position 0 cannot be predicted (its
   logits are a copy of position 0's own) and must never be a target (``objective`` drops it).
   Hidden states are *not* shifted: the embedding readout reads answer slot i at state i - 1 instead
   (``embedding/core/reading/pooling.py``, ``PoolContext.shift``).

2. **The attention mask.** The ``modeling_dream.py`` on Hugging Face hands ``attention_mask`` straight to
   ``scaled_dot_product_attention`` (``is_causal=False``); the usual ``[B, T]`` 0/1 mask has the wrong shape
   there. Their trainer builds the pairwise ``[B, 1, T, T]`` *bool* mask itself and passes positions counted
   over the real tokens. Other copies of the code differ: the one in the dllm project converts a 2D mask
   itself but casts any 4D mask with ``.to(torch.bool)``, which would *invert* an additive float mask
   (0 = visible becomes False = hidden). The one form both handle correctly is the bool pairwise mask on the
   SDPA path, so the pre-hook builds exactly that from any ``[B, T]`` mask: True where both positions are
   real, plus every position seeing itself (a padding row is never all hidden, which would give NaN), and
   ``position_ids`` = index among the real tokens (left padding does not move the rotary positions). A batch
   without padding is passed as Dream's own code does (no mask, default positions).

Dream's decoder layer always builds its SDPA attention (``self.self_attn = DreamSdpaAttention(...)``, hard-coded
in the code on Hugging Face and in dllm's copy), whatever ``attn_implementation`` says. Its manual formula, which
*adds* the mask to the scores (a bool mask would hide nothing there), runs only when attention weights are
requested; the pre-hook therefore stops on ``output_attentions`` with a padded batch. ``prepare`` still
requires ``attn_implementation = "sdpa"`` so that the run config states what actually runs. The padding check
at every load (``check_attention_mask``) and ``cli.py doctor --model`` verify the result on the real code.

KV cache: Dream-Coder's config says ``use_cache: true``. Their code already turns the cache off under gradient
checkpointing in training; ``load_model`` turns it off too and ``prepare`` refuses a model with it on (a
recomputed layer must never see its own keys twice). Details and sources: docs/Ru/7_dream_diffucoder.md.
``prepare`` is applied once by ``load_model``; PEFT wrapping and LoRA merging keep the hooks (they act on
this module instance). ``raw_outputs`` turns the logit shift off temporarily (the doctor measures the
model's own convention with it).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

SHIFT_ATTR = "_drtl_shift_logits"


def is_dream(model) -> bool:
    """True for a model whose config says it is a Dream model (``model_type`` "Dream")."""
    return str(getattr(getattr(model, "config", None), "model_type", "")).lower() == "dream"


def pairwise_mask(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``([B, 1, T, T] bool mask, [B, T] position ids)`` from a ``[B, T]`` 0/1 mask (True = may attend)."""
    real = attention_mask.bool()
    pair = real[:, None, :, None] & real[:, None, None, :]
    pair = pair | torch.eye(real.shape[1], dtype=torch.bool, device=real.device)   # never an all-hidden row
    pos = (real.long().cumsum(-1) - 1).clamp(min=0)
    return pair, pos


def _pre_hook(module, args, kwargs):
    """Turn a ``[B, T]`` attention mask into Dream's form (see the module docstring)."""
    mask = kwargs.get("attention_mask")
    if mask is None and len(args) > 1:
        raise RuntimeError("Dream model called with a positional attention mask; pass attention_mask=...")
    if not torch.is_tensor(mask) or mask.dim() != 2:
        return args, kwargs
    if bool(mask.bool().all()):
        kwargs["attention_mask"] = None                        # no padding: Dream's own "full" attention
        return args, kwargs
    wants = kwargs.get("output_attentions")
    if wants or (wants is None and getattr(module.config, "output_attentions", False)):
        # Asking for attention weights sends Dream's SDPA layer to its manual formula, which *adds* the mask to
        # the scores: a bool mask becomes 0 / 1 there and hides no padding.
        raise RuntimeError("Dream model asked for attention weights (output_attentions) on a padded batch: its "
                           "manual attention path would not hide the padding. Use unpadded inputs (batch size 1) "
                           "to read attention weights")
    pair, pos = pairwise_mask(mask)
    kwargs["attention_mask"] = pair
    if kwargs.get("position_ids") is None:
        kwargs["position_ids"] = pos
    return args, kwargs


def _post_hook(module, args, kwargs, output):
    """Shift the logits so that position i is about token i (Dream predicts token i at position i - 1)."""
    if not getattr(module, SHIFT_ATTR, True):
        return output
    logits = output.logits if hasattr(output, "logits") else (output[0] if isinstance(output, tuple) else None)
    if logits is None or logits.dim() != 3:
        return output
    shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    if hasattr(output, "logits"):
        output.logits = shifted
        return output
    return (shifted,) + tuple(output[1:])


def prepare(model) -> None:
    """Install the mask / position pre-hook and the logit-shift hook on a Dream model (once)."""
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "sdpa":
        raise RuntimeError(f"Dream model loaded with attention implementation {impl!r}; its code always runs its "
                           "SDPA layer, so the setting would misstate what runs (mlops/loading/dream.py). Load it with "
                           "attn_implementation='sdpa' (the default when PyTorch has SDPA)")
    if getattr(model.config, "use_cache", False):
        # Dream-Coder's config.json says use_cache: true. With a cache, every forward pass appends its keys and
        # values; were a layer recomputed in the backward pass with the cache on, it would attend to its own keys
        # twice (their code also turns the cache off under gradient checkpointing). load_model turns it off
        # before this point; anything else is a bug.
        raise RuntimeError("Dream model with config.use_cache = True: set it to False before preparing the model")
    if getattr(model, "_drtl_dream_hooks", False):
        return
    model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    model.register_forward_hook(_post_hook, with_kwargs=True)
    setattr(model, SHIFT_ATTR, True)
    model._drtl_dream_hooks = True


def dream_module(model):
    """The Dream module carrying the hooks inside a (possibly PEFT-wrapped) model, or None."""
    for m in model.modules():
        if getattr(m, "_drtl_dream_hooks", False):
            return m
    return None


@contextmanager
def raw_outputs(model):
    """Within the block the logits come out as the network computes them (no shift); masks are still built."""
    m = dream_module(model)
    if m is None:
        yield
        return
    setattr(m, SHIFT_ATTR, False)
    try:
        yield
    finally:
        setattr(m, SHIFT_ATTR, True)
