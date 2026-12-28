"""Model registry: short names -> Hugging Face ids, model family, and the code package per family."""
from __future__ import annotations

import importlib

# Short names for supported checkpoints. Any other string is treated as a
# Hugging Face id or a local directory (family is then guessed, see resolve_model).
#   family        -> "diffusion" (masked diffusion, LLaDA) or "autoregressive" (causal LM)
#   instruct      -> chat-tuned; prompt style "auto" then uses the chat template
#   mask_token_id -> [MASK] id for diffusion models (None = read from the tokenizer)
#   baseline      -> the autoregressive model used by the mlops/encoders/causal_lm/ baseline for this model
#   inference_only-> pre-trained only: embedding / experiments use its weights as is, training refuses,
#                    and a configured checkpoint (e.g. a LLaDA run's LoRA adapter) is ignored
#   prompt_style  -> the prompt style "auto" means for this model (default: chat template or Alpaca)
#   shift         -> diffusion models: where the prediction of token i sits. 0 = at position i (LLaDA);
#                    1 = at position i - 1 (Dream family: converted AR models, see mlops/loading/dream.py).
#                    Measured on the real weights by ``cli.py doctor --model`` (mlops/loading/contract.py).
#   bos           -> False: never prepend the tokenizer's BOS token (Dream family: the tokenizer names
#                    <|beginoftext|> but the models were trained without it; see load_tokenizer)
#   end_token     -> the token the model was trained to put right after a response, when it is not the
#                    tokenizer's EOS (chat prompt style only). DiffuCoder-Instruct: <|im_end|> (Qwen chat
#                    template; checked against the chat template when the tokenizer loads, see load_tokenizer)
#   fill_token    -> the token that filled the rest of the sequence in the model's SFT, used for padding
#                    with ``objective.pad_policy = "eos"`` (DiffuCoder-Instruct: <|dlm_pad|>); default EOS
#   context       -> the longest sequence the model was trained on; longer inputs stop with an error
#                    (sources: LLaDA paper 4096; Dream README 2048; DiffuCoder paper 4096; Dream-Coder SFT 4000)
#   transformers  -> the transformers versions the model's code is known to work with (requirements*.txt):
#                    LLaDA's remote code is written for 4.38.2, Dream's needs >= 4.46 (DiffuCoder: 4.53.0)
LLADA_TF, NEW_TF = ("4.38.2",), ("4.53.0",)
MODEL_REGISTRY = {
    "llada-8b-base":     {"hf_id": "GSAI-ML/LLaDA-8B-Base",     "family": "diffusion", "instruct": False,
                          "mask_token_id": 126336, "baseline": "llama-3-8b", "shift": 0, "transformers": LLADA_TF,
                          "context": 4096},
    "llada-8b-instruct": {"hf_id": "GSAI-ML/LLaDA-8B-Instruct", "family": "diffusion", "instruct": True,
                          "mask_token_id": 126336, "baseline": "llama-3-8b-instruct", "shift": 0, "transformers": LLADA_TF,
                          "context": 4096},
    "llada-1.5":         {"hf_id": "GSAI-ML/LLaDA-1.5",         "family": "diffusion", "instruct": True,
                          "mask_token_id": 126336, "baseline": "llama-3-8b-instruct", "shift": 0, "transformers": LLADA_TF,
                          "context": 4096},
    "llada-moe-7b-a1b-base":     {"hf_id": "inclusionAI/LLaDA-MoE-7B-A1B-Base",     "family": "diffusion",
                                  "instruct": False, "mask_token_id": None, "baseline": "llama-3-8b", "shift": 0},
    "llada-moe-7b-a1b-instruct": {"hf_id": "inclusionAI/LLaDA-MoE-7B-A1B-Instruct", "family": "diffusion",
                                  "instruct": True, "mask_token_id": None, "baseline": "llama-3-8b-instruct", "shift": 0},
    # Dream-family coder models: Qwen2.5-Coder-7B (base) turned into a masked-diffusion model. Their exact
    # autoregressive counterpart is Qwen2.5-Coder-7B (base); the Instruct versions were instruction-tuned on
    # different data than Qwen2.5-Coder-7B-Instruct (DiffuCoder: OpenCoder SFT; Qwen: Alibaba's SFT + RL), so
    # the Base pair is the cleanest diffusion-vs-autoregressive comparison. Mask ids come from the tokenizer
    # and are checked against the model config. DiffuCoder: Apple research licence; Dream-Coder: Apache 2.0.
    "diffucoder-7b-instruct":  {"hf_id": "apple/DiffuCoder-7B-Instruct", "family": "diffusion", "instruct": True,
                                "baseline": "qwen2.5-coder-7b-instruct", "shift": 1, "bos": False, "transformers": NEW_TF,
                                "end_token": "<|im_end|>", "fill_token": "<|dlm_pad|>", "context": 4096},
    "diffucoder-7b-base":      {"hf_id": "apple/DiffuCoder-7B-Base", "family": "diffusion", "instruct": False,
                                "baseline": "qwen2.5-coder-7b", "shift": 1, "bos": False, "transformers": NEW_TF,
                                "context": 4096},
    "dream-coder-7b-instruct": {"hf_id": "Dream-org/Dream-Coder-v0-Instruct-7B", "family": "diffusion",
                                "instruct": True, "baseline": "qwen2.5-coder-7b-instruct", "shift": 1, "bos": False,
                                "transformers": NEW_TF, "context": 4000},
    "dream-coder-7b-base":     {"hf_id": "Dream-org/Dream-Coder-v0-Base-7B", "family": "diffusion",
                                "instruct": False, "baseline": "qwen2.5-coder-7b", "shift": 1, "bos": False, "transformers": NEW_TF},
    "qwen2.5-coder-7b":          {"hf_id": "Qwen/Qwen2.5-Coder-7B", "family": "autoregressive", "instruct": False,
                                  "transformers": NEW_TF},
    # General-model control: Dream-7B, Qwen2.5-7B turned into a diffusion model (580B tokens; Apache 2.0), with
    # that Qwen2.5-7B as its partner - the pair of the DiffEmbed study (arXiv 2505.15045)
    "dream-7b-base":             {"hf_id": "Dream-org/Dream-v0-Base-7B", "family": "diffusion", "instruct": False,
                                  "baseline": "qwen2.5-7b", "shift": 1, "bos": False, "transformers": NEW_TF,
                                  "context": 2048},
    "qwen2.5-7b":                {"hf_id": "Qwen/Qwen2.5-7B", "family": "autoregressive", "instruct": False,
                                  "transformers": NEW_TF},
    "qwen2.5-coder-7b-instruct": {"hf_id": "Qwen/Qwen2.5-Coder-7B-Instruct", "family": "autoregressive",
                                  "instruct": True, "transformers": NEW_TF},
    # Autoregressive baselines. LLaMA-3 (not 3.1) because 3.1's rope scaling needs
    # transformers >= 4.43, while LLaDA's remote code is pinned to 4.38.2.
    "llama-3-8b":          {"hf_id": "meta-llama/Meta-Llama-3-8B",          "family": "autoregressive", "instruct": False,
                            "transformers": LLADA_TF + NEW_TF},
    "llama-3-8b-instruct": {"hf_id": "meta-llama/Meta-Llama-3-8B-Instruct", "family": "autoregressive", "instruct": True,
                            "transformers": LLADA_TF + NEW_TF},
    # RTLCoder (Liu et al., github.com/hkust-zhiyao/RTL-Coder): causal LMs fine-tuned for Verilog generation,
    # used for embeddings only. Trained on plain instruction -> code text, hence the "plain" prompt style.
    # "rtlcoder" = the stronger DeepSeek-Coder-6.7B version (best VerilogEval / RTLLM results in their README).
    "rtlcoder-deepseek": {"hf_id": "ishorn5/RTLCoder-Deepseek-v1.1", "family": "autoregressive", "instruct": False,
                          "inference_only": True, "prompt_style": "plain"},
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
        ``shift`` (diffusion: 0 / 1, None = unknown), ``transformers`` (tested versions or None),
        ``prompt_style`` ("auto" unless the model needs another) and ``baseline``
        (registry name of the autoregressive partner; None for causal LMs, which
        are their own baseline). A full HF id of a registry model returns that
        entry. For unknown names the family and instruct flag are guessed from
        the name ("llada" / "dream" -> diffusion; "instruct" / "chat" -> instruct)
        and the partner is LLaMA-3-8B(-Instruct) of the same kind; ``model.family``
        in the config can override the guess.

    Used by: ``load_model``, ``baseline_config``, the experiment runner.
    """
    defaults = {"mask_token_id": None, "baseline": None, "inference_only": False, "prompt_style": "auto",
                "shift": None, "transformers": None, "bos": None, "end_token": None, "fill_token": None,
                "context": None}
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
