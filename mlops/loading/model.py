"""Loading: tokenizer, model, quantization, LoRA / full fine-tuning, checkpoints.

Works for both model families: LLaDA (masked diffusion, ``trust_remote_code``)
and standard causal LMs such as LLaMA-3 (the baseline).

``load_model(cfg)`` returns a ready-to-use ``Loaded`` bundle:

* the base LLaDA checkpoint in bf16, or 4-/8-bit via bitsandbytes (QLoRA);
* wrapped with LoRA / DoRA adapters, or partially / fully unfrozen ("full");
* optionally restored from one of our checkpoints (adapter or trainable weights);
* with per-block activation checkpointing when training.

LLaDA ships its own modeling code (``trust_remote_code``), and different
releases use different module names (``q_proj/attn_out/ff_proj/ff_out`` vs.
``q_proj/o_proj/gate_proj/down_proj``). Nothing below hard-codes them: the
transformer blocks are found structurally (``find_blocks``) and LoRA targets
every linear layer inside them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .registry import resolve_model

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass
class Loaded:
    """Everything ``load_model`` returns, bundled.

    Attributes:
        model: the ``nn.Module`` (possibly wrapped by PEFT, possibly quantized).
        tokenizer: the matching Hugging Face tokenizer (pad token always set).
        mask_id: id of the [MASK] token for diffusion models, None otherwise.
        instruct: whether the model is chat-tuned (decides the "auto" prompt style).
        family: "diffusion" or "autoregressive".
        device: the torch device the model lives on.
        prompt_style: the model's own meaning of prompt style "auto" (e.g. "plain" for RTLCoder).
        shift: diffusion models: 1 if the network predicts token i at position i-1 (Dream family; its logits
            are re-aligned by mlops/loading/dream.py, its hidden states are not), else 0.
        weights_dir: local folder of the base weights (for the model-check stamp), or None.
    """
    model: nn.Module
    tokenizer: object
    mask_id: int | None        # [MASK] id (diffusion models only)
    instruct: bool
    family: str                # "diffusion" | "autoregressive"
    device: torch.device
    prompt_style: str = "auto"     # what prompt_style "auto" means for this model (registry ``prompt_style``)
    shift: int = 0                 # 1: token i is predicted at position i-1 (Dream family)
    weights_dir: str | None = None


# structure helpers

def find_blocks(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the list of transformer blocks without relying on module names.

    It is the *shallowest* ``nn.ModuleList`` with more than one element (MoE
    expert lists are deeper, so they are not picked up by mistake). Works for
    LLaDA's remote code, LLaMA, and PEFT-wrapped versions of either.

    Args:
        model: any transformer language model.

    Returns:
        ``(dotted_name, module_list)``, e.g. ``("model.transformer.blocks", ModuleList(32))``.

    Raises:
        RuntimeError: if no such list exists.

    Used by: LoRA targeting, activation checkpointing, layer selection and
    hidden-state capture for embeddings.
    """
    candidates = [(name, m) for name, m in model.named_modules()
                  if isinstance(m, nn.ModuleList) and len(m) > 1]
    if not candidates:
        raise RuntimeError("Could not find the transformer block list in the model.")
    name, blocks = min(candidates, key=lambda nm: (nm[0].count("."), -len(nm[1])))
    return name, blocks


def lora_target_regex(model: nn.Module) -> str:
    """Regex matching every linear layer inside a transformer block (except MoE routers).

    Covering all linear layers is the QLoRA-paper recommendation. Matching by
    block path keeps the LM head out even when it shares a leaf name with a
    block layer (LLaDA calls both the MLP output and the LM head ``ff_out``).

    Args:
        model: the (not yet PEFT-wrapped) model.

    Returns:
        A regex for ``peft.LoraConfig(target_modules=...)`` matching
        "<block list>.<index>.<...>.<leaf>" for every linear leaf name found in the
        blocks (e.g. q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).

    Used by: ``load_model`` when ``finetune.lora.target_modules`` is "auto".
    """
    prefix, _ = find_blocks(model)
    leaves = set()
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and re.match(rf"{re.escape(prefix)}\.\d+\.", name):
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in {"gate", "router"}:  # MoE routing layers stay frozen
                leaves.add(leaf)
    if not leaves:
        raise RuntimeError("No linear layers found inside the transformer blocks.")
    return rf"{re.escape(prefix)}\.\d+\.(?:.*\.)?(?:{'|'.join(sorted(leaves))})"


def enable_activation_checkpointing(model: nn.Module) -> None:
    """Recompute each block's activations in the backward pass instead of storing them.

    Wraps every block's ``forward`` with non-reentrant ``torch.utils.checkpoint``
    (only while gradients are enabled). This works for any block implementation
    and does not depend on the remote modeling code supporting HF gradient
    checkpointing. Trades ~30 % extra compute for a large activation-memory saving.

    Args:
        model: the model to modify in place.

    Used by: ``load_model(training=True)`` when ``model.gradient_checkpointing`` is true.
    """
    _, blocks = find_blocks(model)
    for block in blocks:
        original = block.forward

        def forward(*args, _f=original, **kwargs):
            """Checkpointed forward of one block (plain forward when gradients are off)."""
            if torch.is_grad_enabled():
                return checkpoint(_f, *args, use_reentrant=False, **kwargs)
            return _f(*args, **kwargs)

        block.forward = forward


def forward_logits(model, input_ids, attention_mask) -> torch.Tensor:
    """Run the model and return its logits.

    Args:
        model: a language model (HF output object or plain tuple).
        input_ids: [B, T] token ids.
        attention_mask: [B, T] 1 for real tokens / 0 for padding, or None.

    Returns:
        [B, T, vocab] logits.

    Used by: both objectives and the diffusion sampler.
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.logits if hasattr(out, "logits") else out[0]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count parameters of a model.

    Args:
        model: any ``nn.Module``.

    Returns:
        ``(trainable, total)`` numbers of parameters (elements, not tensors).

    Used by: the training log line at start-up.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# tokenizer / mask id

def load_tokenizer(hf_id: str, spec: dict | None = None):
    """Load the tokenizer of a model and make sure it has a pad token.

    Args:
        hf_id: Hugging Face id or local path.
        spec: the model's registry entry (``resolve_model``). ``"bos": False`` removes the tokenizer's BOS
            token, so no input starts with it: Dream-family tokenizers name ``<|beginoftext|>`` as BOS but
            set ``add_bos_token: false``, and Dream's SFT and DiffuCoder's examples never prepend it, so the
            models never saw it at position 0 (and their Qwen2.5 partners have no BOS at all). Without this
            every training row and embedding input would start with an unfamiliar token.

    Returns:
        The tokenizer; if it has no pad token, EOS is used for padding (padding
        is always excluded via the attention mask).
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if spec is not None and spec.get("bos") is False:
        remove_bos(tok)
    if spec is not None:
        set_response_tokens(tok, spec)
    return tok


def _single_token_id(tok, token: str, what: str) -> int:
    """The id of ``token``, which must be one token the tokenizer knows (else a typo'd registry entry)."""
    ids = tok(token, add_special_tokens=False)["input_ids"]
    tid = tok.convert_tokens_to_ids(token)
    if len(ids) != 1 or tid is None or tid != ids[0] or (tok.unk_token_id is not None and tid == tok.unk_token_id):
        raise ValueError(f"{tok.name_or_path}: the registry's {what} {token!r} is not a single token of this tokenizer "
                         f"(encodes as {ids}); fix the registry entry (mlops/loading/registry.py)")
    return tid


def set_response_tokens(tok, spec: dict) -> None:
    """The registry's ``end_token`` / ``fill_token``: what the model was trained to put after a response and in
    the rest of the sequence, when that is not EOS. Stored as ``tok.response_end_id`` / ``tok.response_fill_id``
    (``mlops/data/pipeline.py`` and ``mlops/data/batching.py`` use them; unset = EOS, as before).

    The end token must be what the model's chat template puts after an assistant message: it is the evidence
    for it (DiffuCoder-Instruct was tuned with Qwen's ChatML template, whose turns end with <|im_end|>), so a
    template that says otherwise means the entry is wrong for these weights. Stops with an error then.
    """
    if spec.get("end_token"):
        from mlops.data.prompts import template_turn_end
        tok.response_end_id = _single_token_id(tok, spec["end_token"], "end_token")
        turn_end = template_turn_end(tok)
        if turn_end != spec["end_token"]:
            raise ValueError(f"{tok.name_or_path}: the registry says responses end with {spec['end_token']!r}, but the "
                             f"model's chat template ends an assistant turn with {turn_end!r}; check which convention "
                             "these weights were trained with and fix end_token (mlops/loading/registry.py)")
    if spec.get("fill_token"):
        tok.response_fill_id = _single_token_id(tok, spec["fill_token"], "fill_token")


def local_weights(cfg: dict, name: str) -> str | None:
    """The local folder configured for model ``name`` in ``cfg``: ``model.path`` for ``model.name``,
    ``baseline.path`` for its partner (as ``config.baseline_config`` resolves it), else None (Hugging Face).

    Used wherever a second model's tokenizer is loaded by name (``data.length_filter_models``, the doctor's
    ``pair`` check), so a setup with only local copies never reaches for the network.
    """
    if name == cfg["model"]["name"]:
        return cfg["model"].get("path")
    from config import baseline_config
    try:
        partner = baseline_config(cfg)["model"]
    except (ValueError, KeyError):
        return None
    return partner.get("path") if partner["name"] == name else None


def tokenizer_of(cfg: dict, name: str):
    """The tokenizer of model ``name`` (registry conventions applied), from its local folder if configured."""
    spec = resolve_model(name)
    source = local_weights(cfg, name) or spec["hf_id"]
    if local_weights(cfg, name) and not Path(source).expanduser().is_dir():
        raise FileNotFoundError(f"the local folder {source} configured for {name} does not exist")
    return load_tokenizer(str(Path(source).expanduser()) if local_weights(cfg, name) else source, spec)


def remove_bos(tok) -> None:
    """Stop using the tokenizer's BOS token; its id stays in ``tok.unused_bos_id`` (``doctor`` tests it)."""
    if tok.bos_token is None:
        return
    tok.unused_bos_id = tok.bos_token_id
    tok.bos_token = None
    if tok.bos_token_id is not None:
        raise RuntimeError(f"{tok.name_or_path}: could not remove the tokenizer's BOS token")


def checkpoint_base(ckpt: Path) -> list[str]:
    """What a checkpoint says it was trained on: the run's ``config.json`` model name (the run folder is
    the checkpoint's parent, or grandparent for ``checkpoints/step_*``) and a PEFT adapter's
    ``base_model_name_or_path``. Empty if neither is there (e.g. a full checkpoint copied elsewhere)."""
    found = []
    for run_cfg in (ckpt.parent / "config.json", ckpt.parent.parent / "config.json"):
        try:
            found.append(json.loads(run_cfg.read_text())["model"]["name"])
            break
        except (OSError, KeyError, TypeError, ValueError):    # missing, or not a run config
            pass
    adapter = ckpt / "adapter_config.json"
    if adapter.is_file():
        base = json.loads(adapter.read_text()).get("base_model_name_or_path")
        if base:
            found.append(base)
    return found


def check_checkpoint_base(ckpt: Path, mcfg: dict, spec: dict) -> None:
    """Stop if a checkpoint was trained on another base model than the one being loaded.

    A LoRA adapter or partial fine-tune of one model loads without complaint onto another model of the
    same shape (e.g. LLaDA-8B-Base vs -Instruct) and silently gives wrong vectors. A recorded base matches
    if it resolves to the same Hugging Face id, or is the same local folder / folder name as
    ``model.path`` or the id. ``model.check_checkpoint_base=false`` turns the check off.
    """
    if not mcfg.get("check_checkpoint_base", True):
        return
    current = spec["hf_id"]
    local = str(Path(mcfg["path"]).expanduser().resolve()) if mcfg.get("path") else None
    names = {Path(current).name.lower()} | ({Path(local).name.lower()} if local else set())
    for recorded in checkpoint_base(ckpt):
        rec_id = resolve_model(recorded)["hf_id"]
        rec_path = str(Path(recorded).expanduser().resolve()) if Path(recorded).expanduser().exists() else None
        if rec_id == current or (local and rec_path == local) or Path(rec_id).name.lower() in names:
            continue
        raise ValueError(f"checkpoint {ckpt} was trained on {recorded}, but the model being loaded is "
                         f"{mcfg['name']} ({local or current}). Use the config of that run (or --model / "
                         "model.name of its base), or set model.check_checkpoint_base=false if this is intended.")


@torch.no_grad()
def check_attention_mask(model, tokenizer, device) -> None:
    """Stop if the model attends to padding although the attention mask says not to.

    Every batch is padded (embedding, reasoning, evaluation, training with ``pad_policy =
    "attention_mask"``), so a model that ignores ``attention_mask`` gives vectors that depend on what
    else is in the batch. LLaDA's ``modeling_llada.py`` did exactly that until October 2025 (it passed
    ``attn_mask=None``; GitHub ML-GSAI/LLaDA issue #89), and a local copy or an old Hugging Face cache
    may still have that file. The probe: one short input padded with two different filler tokens, both
    hidden by the mask; the logits of the real tokens must not change.
    """
    ids = tokenizer("module counter (input clk, output reg q); endmodule", add_special_tokens=False)["input_ids"][:12]
    fillers = [tokenizer.pad_token_id, ids[1]]
    x = torch.tensor([ids + [f] * 4 for f in fillers], device=device)
    mask = torch.tensor([[1] * len(ids) + [0] * 4] * 2, device=device)
    was_training = model.training
    model.eval()
    logits = forward_logits(model, x, mask)[:, :len(ids)].float()
    model.train(was_training)
    change = (logits[0] - logits[1]).abs().max().item()
    if change > 1e-2 * logits[0].abs().max().item():
        raise RuntimeError(
            "The model attends to padded positions although the attention mask hides them, so vectors would depend "
            "on the batch. For a Dream-family model the mask handling of its code differs from what "
            "mlops/loading/dream.py expects (run `python cli.py doctor --model ...`). "
            "For LLaDA this is the model code from before October 2025: download the current "
            "modeling_llada.py of the model (e.g. huggingface-cli download GSAI-ML/LLaDA-8B-Instruct modeling_llada.py) "
            "into the model folder / Hugging Face cache, then rerun.")


def check_mask_id_against_config(model, mask_id: int | None) -> None:
    """Stop if the model's own config names another [MASK] id than the one we use (Dream configs carry it)."""
    if mask_id is None:
        return
    for where, value in (("config", getattr(model.config, "mask_token_id", None)),
                         ("generation_config", getattr(getattr(model, "generation_config", None), "mask_token_id", None))):
        if value is not None and int(value) != int(mask_id):
            raise ValueError(f"[MASK] id {mask_id} (registry / tokenizer / model.mask_token_id) differs from the model's "
                             f"{where}.mask_token_id = {value}; fix model.mask_token_id or the tokenizer")


def resolve_shift(mcfg: dict, spec: dict, model) -> int:
    """Where the model predicts token i: 0 = at position i (LLaDA), 1 = at i-1 (Dream family).

    Registry ``shift`` (measured with ``cli.py doctor --model``) > the model's architecture (Dream -> 1, LLaDA
    -> 0) > ``model.prediction_shift``. A configured value that contradicts the registry or the architecture
    stops; an unknown diffusion architecture without a configured value stops too (``cli.py doctor --model``
    measures it).
    """
    from .dream import is_dream
    if spec["family"] != "diffusion":
        return 0
    configured = mcfg.get("prediction_shift", "auto")
    mtype = str(getattr(model.config, "model_type", "")).lower()
    known = spec.get("shift")
    if known is None:
        known = 1 if is_dream(model) else (0 if "llada" in mtype else None)
    if configured not in ("auto", None):
        if configured not in (0, 1):
            raise ValueError(f"model.prediction_shift = {configured!r}: 0, 1 or \"auto\"")
        if known is not None and configured != known:
            raise ValueError(f"model.prediction_shift = {configured}, but {mcfg['name']} predicts at shift {known} "
                             "(registry / architecture); remove the setting")
        known = configured
    if known is None:
        raise ValueError(f"{mcfg['name']}: unknown diffusion architecture {mtype!r}, so it is not known whether it "
                         "predicts token i at position i (LLaDA) or i-1 (converted AR models). Measure it with "
                         f"`python cli.py doctor --model {mcfg['name']}` and set model.prediction_shift")
    if known == 1 and not is_dream(model):
        raise ValueError(f"{mcfg['name']}: shift-1 diffusion models are supported for the Dream architecture only "
                         "(mlops/loading/dream.py builds their attention masks)")
    if known == 0 and is_dream(model):
        raise ValueError(f"{mcfg['name']} is a Dream model, which predicts at shift 1, but shift 0 was given")
    return known


def resolve_mask_id(configured, spec: dict, tokenizer) -> int | None:
    """Find the id of the [MASK] token of a diffusion model.

    Order: explicit integer in the config > registry entry > ``tokenizer.mask_token``
    > the ``<|mdm_mask|>`` token. An id found automatically must be a token whose text
    contains "mask" (an explicit integer is trusted).

    Args:
        configured: ``model.mask_token_id`` from the config (int or "auto").
        spec: the ``resolve_model`` entry (its ``family`` and ``mask_token_id``).
        tokenizer: the model's tokenizer.

    Returns:
        The id, or None for autoregressive models.

    Raises:
        ValueError: if a diffusion model's mask id cannot be determined, or the one found
            automatically is not a mask token.
    """
    if spec["family"] != "diffusion":
        return None
    if isinstance(configured, int):
        return configured                                   # explicit: trusted as given
    if spec.get("mask_token_id") is not None:
        tid = spec["mask_token_id"]
    elif getattr(tokenizer, "mask_token_id", None) is not None:
        tid = tokenizer.mask_token_id
    else:
        tid = tokenizer.convert_tokens_to_ids("<|mdm_mask|>")
        if tid is None or tid == tokenizer.unk_token_id:
            raise ValueError("Cannot determine the [MASK] token id; set model.mask_token_id in the config.")
    # a wrong id would not crash: the model would just see an ordinary token where [MASK] belongs
    token = tokenizer.convert_ids_to_tokens(tid) if 0 <= tid < len(tokenizer) else None
    if token is None or "mask" not in str(token).lower():
        raise ValueError(f"[MASK] id {tid} found automatically is the token {token!r}, not a mask token; "
                         "set model.mask_token_id to the right id in the config.")
    return tid


# model

def _auto_class(hf_id: str, choice: str):
    """Pick the ``transformers`` Auto class to load a checkpoint with.

    Args:
        hf_id: Hugging Face id or local path.
        choice: ``model.auto_class`` from the config; "auto" or a class name.

    Returns:
        ``AutoModel`` for checkpoints that register their LM under it (LLaDA's
        remote code does), otherwise ``AutoModelForCausalLM``.
    """
    import transformers
    if choice != "auto":
        return getattr(transformers, choice)
    # LLaDA registers its LM under AutoModel (see the LLaDA README); standard
    # architectures need AutoModelForCausalLM to get an LM head.
    cfg = transformers.AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
    auto_map = getattr(cfg, "auto_map", None) or {}
    if "AutoModel" in auto_map:
        return transformers.AutoModel
    return transformers.AutoModelForCausalLM


def _quantization_config(kind: str, dtype):
    """Build the bitsandbytes quantization config.

    Args:
        kind: ``finetune.quantization``: "none", "4bit" (NF4 + double
            quantization with ``dtype`` compute - the QLoRA recipe) or "8bit".
        dtype: compute dtype for 4-bit layers.

    Returns:
        A ``BitsAndBytesConfig`` or None for "none".

    Raises:
        ValueError: for an unknown kind.
    """
    if kind == "none":
        return None
    from transformers import BitsAndBytesConfig
    if kind == "4bit":  # QLoRA recipe: NF4 + double quantisation, bf16 compute
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if kind == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"Unknown quantization {kind!r} (use none | 4bit | 8bit)")


def _apply_full_finetune(model: nn.Module, full_cfg: dict) -> None:
    """Choose which weights are trained in ``finetune.method = "full"``.

    Args:
        model: the model to modify in place.
        full_cfg: ``finetune.full``. ``trainable_last_n_layers`` None unfreezes
            everything; an integer N unfreezes only the last N transformer blocks
            (plus the input embeddings if ``train_embeddings`` is true).
    """
    n = full_cfg.get("trainable_last_n_layers")
    if n is None:
        model.requires_grad_(True)
        return
    model.requires_grad_(False)
    _, blocks = find_blocks(model)
    for block in list(blocks)[-int(n):]:
        block.requires_grad_(True)
    if full_cfg.get("train_embeddings"):
        model.get_input_embeddings().requires_grad_(True)


def load_model(cfg: dict, training: bool = False, checkpoint_dir: str | None = None, verify: bool = True) -> Loaded:
    """Build the model described by ``cfg`` (both model families).

    Steps: tokenizer and mask id -> base weights (bf16, or 4/8-bit) -> restore
    our checkpoint if given -> attach LoRA/DoRA or unfreeze weights (training)
    -> merge LoRA into the weights (inference, unquantized) -> activation
    checkpointing (training).

    Args:
        cfg: resolved config; uses the ``model`` and ``finetune`` sections.
        training: True to make the model trainable (adapters / unfreezing,
            checkpointing, train mode); False for frozen eval-mode inference.
        checkpoint_dir: one of our checkpoint folders (``.../best``,
            ``.../final``, ``.../checkpoints/step_000500``) or None for the
            pre-trained model. Folders with ``adapter_config.json`` are LoRA
            adapters; folders with ``trainable.safetensors`` hold the tensors
            trained by full fine-tuning.
        verify: require a passing model check of these base weights in this environment
            (``mlops/loading/contract.py``; ``model.require_contract = false`` skips it). Only the model
            check itself loads with ``verify=False``.

    Returns:
        A ``Loaded`` bundle.

    Raises:
        ValueError: unknown method, or full fine-tuning of a quantized model.
        FileNotFoundError: ``checkpoint_dir`` holds neither kind of checkpoint.

    Used by: ``training.train``, ``embedding.Embedder``, the experiment runner.
    """
    mcfg, fcfg = cfg["model"], cfg["finetune"]
    spec = resolve_model(mcfg["name"])
    if mcfg.get("family", "auto") != "auto":
        spec["family"] = mcfg["family"]
    dtype = DTYPES[mcfg["dtype"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = _inference_only(spec, mcfg, training, checkpoint_dir)
    weights = _weights_source(mcfg, spec)
    tokenizer = load_tokenizer(weights, spec)
    mask_id = resolve_mask_id(mcfg.get("mask_token_id"), spec, tokenizer)

    _check_max_length(cfg, spec, training)
    model, quant = _load_base(weights, mcfg, fcfg, dtype, device, training)
    if spec.get("context"):
        limit_length(model, spec["context"], mcfg["name"])
    from . import dream
    if dream.is_dream(model):
        dream.prepare(model)                               # pairwise mask, positions, re-aligned logits
        if spec.get("bos") is None:                        # an unregistered Dream model: the registry's
            remove_bos(tokenizer)                          # convention for the family (load_tokenizer)
    shift = resolve_shift(mcfg, spec, model)
    check_mask_id_against_config(model, mask_id)
    weights_dir = _local_folder(weights)
    method = fcfg["method"]
    if method not in ("lora", "dora", "full"):
        raise ValueError(f"Unknown finetune.method {method!r} (use lora | dora | full)")
    if training and method == "full" and quant is not None:
        raise ValueError("Full fine-tuning of a quantized model is not supported; use LoRA (QLoRA).")
    if training and quant is not None:
        from peft import prepare_model_for_kbit_training
        # casts norms to fp32 and enables input grads; activation checkpointing is ours
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    model = _restore_checkpoint(model, Path(checkpoint_dir) if checkpoint_dir else None, mcfg, spec, training)
    model = _make_trainable(model, method, fcfg, training)
    model = _finish(model, mcfg, training, quant, dtype)
    return Loaded(model, tokenizer, mask_id, spec["instruct"], spec["family"], device, spec["prompt_style"],
                  shift, weights_dir)


# the steps of load_model

def _check_max_length(cfg: dict, spec: dict, training: bool) -> None:
    """Training: ``data.max_length`` must not exceed the length the model was trained on (registry ``context``)."""
    limit, max_length = spec.get("context"), (cfg.get("data") or {}).get("max_length")
    if training and limit and max_length and max_length > limit:
        raise ValueError(f"data.max_length = {max_length}, but {cfg['model']['name']} was trained on sequences of at "
                         f"most {limit} tokens (registry 'context'); set data.max_length <= {limit}")


def limit_length(model: nn.Module, limit: int, name: str) -> None:
    """Stop any forward pass longer than ``limit`` tokens (the model's training length, registry ``context``):
    positions beyond it were never trained, and the outputs there would be silently worse."""
    def pre_hook(module, args, kwargs):
        x = kwargs.get("input_ids", args[0] if args else None)
        if x is None:
            x = kwargs.get("inputs_embeds")
        if torch.is_tensor(x) and x.dim() >= 2 and x.shape[1] > limit:
            raise RuntimeError(f"{name}: an input of {x.shape[1]} tokens, but the model was trained on sequences of at "
                               f"most {limit} (registry 'context'); lower data.max_length / embedding.chunk_tokens")
    model.register_forward_pre_hook(pre_hook, with_kwargs=True)


def _inference_only(spec: dict, mcfg: dict, training: bool, checkpoint_dir):
    """An inference-only model (e.g. RTLCoder) is never trained and always uses its own weights."""
    if spec["inference_only"]:
        if training:
            raise ValueError(f"{mcfg['name']} is inference-only (embedding and experiments); it cannot be trained")
        if checkpoint_dir:
            print(f"[model] {mcfg['name']} is inference-only: ignoring checkpoint {checkpoint_dir}, "
                  "using its pre-trained weights")
            return None
    return checkpoint_dir


def _local_folder(weights: str) -> str | None:
    """The local folder of the base weights: ``model.path``, or the Hugging Face cache snapshot of the id."""
    if Path(weights).is_dir():
        return str(Path(weights).resolve())
    try:
        from transformers.utils import cached_file
        f = cached_file(weights, "config.json", _raise_exceptions_for_missing_entries=False)
        return str(Path(f).parent) if f else None
    except Exception:                                          # offline without a cache: no folder
        return None


def _weights_source(mcfg: dict, spec: dict) -> str:
    """Where the base weights come from: ``model.path`` (a local copy of ``model.name``'s weights) or the HF id."""
    weights = mcfg.get("path") or spec["hf_id"]
    if mcfg.get("path"):
        if not Path(weights).expanduser().is_dir():
            raise FileNotFoundError(f"model.path {weights} is not a folder (expected config.json, tokenizer and weights)")
        weights = str(Path(weights).expanduser())
        print(f"[model] {mcfg['name']}: weights from {weights}")
    return weights


def _load_base(weights: str, mcfg: dict, fcfg: dict, dtype, device, training: bool):
    """The pre-trained network in ``dtype`` (or 4/8-bit) on ``device``: ``(model, quantization config or None)``."""
    if training and fcfg["method"] == "full" and fcfg["quantization"] != "none":   # fail before loading 16 GB
        raise ValueError("Full fine-tuning of a quantized model is not supported; use LoRA (QLoRA).")
    quant = _quantization_config(fcfg["quantization"], dtype)
    model = _auto_class(weights, mcfg.get("auto_class", "auto")).from_pretrained(
        weights, trust_remote_code=True, torch_dtype=dtype, quantization_config=quant,
        device_map={"": device.index or 0} if (quant is not None and device.type == "cuda") else None,
    )
    if quant is None:
        model.to(device)
    model.config.use_cache = False  # LLaDA has no KV cache anyway
    return model, quant


def _restore_checkpoint(model: nn.Module, ckpt: Path | None, mcfg: dict, spec: dict, training: bool) -> nn.Module:
    """Put trained weights on the base model - the checkpoint's content decides how (PEFT adapter or the
    tensors of a full fine-tune) - after checking it was trained on this base model."""
    if ckpt is None:
        return model
    if not ckpt.is_dir():
        raise FileNotFoundError(f"checkpoint folder {ckpt} does not exist")
    check_checkpoint_base(ckpt, mcfg, spec)              # an adapter of another model loads silently otherwise
    if (ckpt / "adapter_config.json").exists():
        from peft import PeftModel
        return PeftModel.from_pretrained(model, str(ckpt), is_trainable=training)
    if (ckpt / "trainable.safetensors").exists():
        from safetensors.torch import load_file
        result = model.load_state_dict(load_file(str(ckpt / "trainable.safetensors")), strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys[:5]}")
        return model
    raise FileNotFoundError(f"{ckpt} has neither adapter_config.json nor trainable.safetensors")


def _make_trainable(model: nn.Module, method: str, fcfg: dict, training: bool) -> nn.Module:
    """Training: attach new LoRA / DoRA adapters (unless a restored adapter is trained on), or unfreeze
    weights for a full fine-tune. Inference: unchanged."""
    from peft import PeftModel
    if training and method in ("lora", "dora") and not isinstance(model, PeftModel):
        from peft import LoraConfig, get_peft_model
        lc = fcfg["lora"]
        targets = lc["target_modules"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            use_rslora=lc.get("use_rslora", False), use_dora=(method == "dora"), bias="none",
            target_modules=lora_target_regex(model) if targets == "auto" else targets,
        ))
    elif training and method == "full":
        _apply_full_finetune(model, fcfg["full"])
    return model


def _finish(model: nn.Module, mcfg: dict, training: bool, quant, dtype) -> nn.Module:
    """Inference: fold LoRA into the weights (unquantized, ``model.merge_lora``), freeze, eval mode. Training:
    train mode and activation checkpointing.

    Merging is faster, but the merged weights are stored in ``model.dtype`` (bf16), which rounds away part
    of small LoRA updates. ``model.merge_lora = false`` keeps the adapter as a separate float32 path, exactly
    as during training and evaluation (a little slower)."""
    from peft import PeftModel
    if not training and quant is None and isinstance(model, PeftModel) and mcfg.get("merge_lora", True):
        model = model.merge_and_unload()  # fold LoRA into the bf16 weights -> faster inference
        for prm in model.parameters():    # DoRA's merge can leave float32 weights behind; cast only
            if prm.is_floating_point() and prm.dtype != dtype:   # parameters (buffers such as the rotary
                prm.data = prm.data.to(dtype)                    # frequencies must keep float32)
    if training:
        model.train()
        if mcfg.get("gradient_checkpointing", True):
            enable_activation_checkpointing(model)
    else:
        model.eval().requires_grad_(False)
    return model


def save_trainable(model: nn.Module, out_dir: Path, method: str) -> None:
    """Save only what was trained, so checkpoints stay small.

    Args:
        model: the training model.
        out_dir: destination folder (created if needed).
        method: ``finetune.method``. "lora"/"dora" save the PEFT adapter
            (``adapter_config.json`` + weights); "full" saves every tensor with
            ``requires_grad`` to ``trainable.safetensors``. ``method.json``
            records which.

    Used by: the training loop (checkpoints, ``best/``, ``final/``); read back by ``load_model``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if method in ("lora", "dora"):
        model.save_pretrained(str(out_dir))
    else:
        from safetensors.torch import save_file
        state = {n: p.detach().contiguous().cpu() for n, p in model.named_parameters() if p.requires_grad}
        save_file(state, str(out_dir / "trainable.safetensors"))
    (out_dir / "method.json").write_text(json.dumps({"method": method}))
