"""Model registry: short names -> Hugging Face ids, model family, and the code package per family."""
from __future__ import annotations

import importlib
import os

# Short names for supported checkpoints. Any other string is treated as a
# Hugging Face id or a local directory (family is then guessed, see resolve_model).
#   family        -> "diffusion" (masked diffusion, LLaDA) or "autoregressive" (causal LM)
#   instruct      -> chat-tuned; prompt style "auto" then uses the chat template
#   mask_token_id -> [MASK] id for diffusion models (None = read from the tokenizer)
#   baseline      -> the autoregressive model used by the mlops/encoders/causal_lm/ baseline for this model
#   inference_only-> pre-trained only: embedding / experiments use its weights as is, training refuses,
#                    and a configured checkpoint (e.g. a LLaDA run's LoRA adapter) is ignored
#   prompt_style  -> the prompt style "auto" means for this model (default: chat template or Alpaca)
MODEL_REGISTRY = {
    "llada-8b-base":     {"hf_id": "GSAI-ML/LLaDA-8B-Base",     "family": "diffusion", "instruct": False,
                          "mask_token_id": 126336, "baseline": "llama-3-8b"},
    "llada-8b-instruct": {"hf_id": os.getenv("LLADA_INSTRUCT_PATH", "GSAI-ML/LLaDA-8B-Instruct"), "family": "diffusion", "instruct": True,
                          "mask_token_id": 126336, "baseline": "llama-3-8b-instruct"},
    "llada-1.5":         {"hf_id": "GSAI-ML/LLaDA-1.5",         "family": "diffusion", "instruct": True,
                          "mask_token_id": 126336, "baseline": "llama-3-8b-instruct"},
    "llada-moe-7b-a1b-base":     {"hf_id": "inclusionAI/LLaDA-MoE-7B-A1B-Base",     "family": "diffusion",
                                  "instruct": False, "mask_token_id": None, "baseline": "llama-3-8b"},
    "llada-moe-7b-a1b-instruct": {"hf_id": "inclusionAI/LLaDA-MoE-7B-A1B-Instruct", "family": "diffusion",
                                  "instruct": True, "mask_token_id": None, "baseline": "llama-3-8b-instruct"},
    # Autoregressive baselines. LLaMA-3 (not 3.1) because 3.1's rope scaling needs
    # transformers >= 4.43, while LLaDA's remote code is pinned to 4.38.2.
    "llama-3-8b":          {"hf_id": "meta-llama/Meta-Llama-3-8B",          "family": "autoregressive", "instruct": False},
    "llama-3-8b-instruct": {
    "hf_id": os.getenv("LLAMA3_INSTRUCT_PATH", "meta-llama/Meta-Llama-3-8B-Instruct"),
    "family": "autoregressive",
    "instruct": True,
    },
    # RTLCoder (Liu et al., github.com/hkust-zhiyao/RTL-Coder): causal LMs fine-tuned for Verilog generation,
    # used for embeddings only. Trained on plain instruction -> code text, hence the "plain" prompt style.
    # "rtlcoder" = the stronger DeepSeek-Coder-6.7B version (best VerilogEval / RTLLM results in their README).
    "rtlcoder-deepseek": {
        "hf_id": os.getenv("RTLCODER_DEEPSEEK_PATH", "ishorn5/RTLCoder-Deepseek-v1.1"),
        "family": "autoregressive",
        "instruct": False,
        "inference_only": True,
        "prompt_style": "plain"
    },
    "rtlcoder-mistral":  {"hf_id": "ishorn5/RTLCoder-v1.1", "family": "autoregressive", "instruct": False,
                          "inference_only": True, "prompt_style": "plain"},
}
MODEL_REGISTRY["rtlcoder"] = MODEL_REGISTRY["rtlcoder-deepseek"]


def resolve_model(name: str) -> dict:
    """Look up a model by short name, or describe an arbitrary HF id / local path.

    Args:
        name: a ``MODEL_REGISTRY`` key (e.g. ``"llada-8b-instruct"``) or any
            Hugging Face id / local directory.

    Returns:
        Dict with ``hf_id``, ``family`` ("diffusion" | "autoregressive"),
        ``instruct`` (bool), ``mask_token_id`` (int or None), ``inference_only`` (bool),
        ``prompt_style`` ("auto" unless the model needs another) and ``baseline``
        (registry name of the autoregressive partner; None for causal LMs, which
        are their own baseline). A full HF id of a registry model returns that
        entry. For unknown names the family and instruct flag are guessed from
        the name ("llada" / "dream" -> diffusion; "instruct" / "chat" -> instruct)
        and the partner is LLaMA-3-8B(-Instruct) of the same kind; ``model.family``
        in the config can override the guess.

    Used by: ``load_model``, ``baseline_config``, the experiment runner.
    """
    defaults = {"mask_token_id": None, "baseline": None, "inference_only": False, "prompt_style": "auto"}
    if name in MODEL_REGISTRY:
        return {**defaults, **MODEL_REGISTRY[name]}
    for spec in MODEL_REGISTRY.values():               # a registry model given by its full HF id
        if spec["hf_id"].lower() == name.lower():
            return {**defaults, **spec}
    low = name.lower()
    family = "diffusion" if ("llada" in low or "diffu" in low or "dream" in low) else "autoregressive"
    instruct = "instruct" in low or "chat" in low
    # partner of an unknown diffusion model: the LLaMA-3 of the same kind; a causal LM is its own baseline
    baseline = ("llama-3-8b-instruct" if instruct else "llama-3-8b") if family == "diffusion" else None
    return {**defaults, "hf_id": name, "family": family, "instruct": instruct, "baseline": baseline}


# Family-specific code lives in its own top-level package; both expose the same
# interface: ``objective`` (loss + evaluation) and ``readout`` (embedding input + reasoning).
FAMILY_PACKAGES = {"diffusion": "mlops.encoders.diffusion_rtl", "autoregressive": "mlops.encoders.causal_lm"}


def family_package(family: str):
    """Import the package with the family-specific code.

    Args:
        family: "diffusion" or "autoregressive".

    Returns:
        The ``diffusion_rtl`` or ``llama`` module. Both expose ``objective``
        (``compute_loss``, ``evaluate``, ``PRIMARY_METRIC``) and ``readout``
        (answer positions and reasoning for embeddings). Imported lazily so the
        shared packages never import a family package at module load time.

    Used by: ``mlops/training/trainer.py``, ``embedding/core/embedder.py``, the experiment runner.
    """
    return importlib.import_module(FAMILY_PACKAGES[family])
