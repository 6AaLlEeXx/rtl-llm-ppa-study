"""Direct PPA supervised fine-tuning (low-rank LoRA + regression head) on CircuitNet 3.0.

Trains an RTL embedding backbone (``dream-coder-7b-base`` diffusion or ``qwen2.5-coder-7b`` autoregressive)
end-to-end with low-rank LoRA and a LayerNorm + linear/MLP regression head on deduplicated CircuitNet
targets, using the repository's pooling convention (``ppa_kernel.gradients.diff_embed.DiffEmbedder``) and
leak-free train/val/test splits.

Example (do not launch while another training job holds the GPU)::

    python -m mlops.training.ppa_sft --model dream-coder-7b-base --pretrained \
        --data-dir data/circuitNetv3 \
        --leakage-dir embeddings/leakage/circuitNetv3__default
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import ROOT, baseline_config, load_config
from embedding.core.reading.hidden import resolve_layers
from embedding.pipelines.circuitnet import LABELS, build_index, dedup_index, find_root, id_order
from mlops.loading.model import count_parameters, enable_activation_checkpointing, find_blocks, load_model, save_trainable
from mlops.loading.registry import resolve_model
from mlops.training.optim import lr_factor
from ppa_kernel.gradients.diff_embed import DiffEmbedder
from ppa_kernel.gradients.ntk_lora import ntk_target_regex
from ppa_kernel.inputs.leakage import join_leakage, source_names
from ppa_kernel.inputs.targets import FORWARD as PPA_FORWARD, INVERSE as PPA_INVERSE
from ppa_kernel.regression.metrics import mae, mape, pcc, r2, spearman

DEFAULT_TARGETS = ("n_cells", "power_total", "max_at", "tns")
DEFAULT_TRANSFORMS = {
    "power_total": "log10",
    "wns": "none",
    "tns": "signed_log",
    "max_at": "none",
    "n_endpoints": "log10",
    "n_cells": "log10",
}

TRANSFORMS_FWD = {
    **PPA_FORWARD,
    "log1p": np.log1p,
    "signed_log1p": lambda y: np.sign(y) * np.log1p(np.abs(y)),
}
TRANSFORMS_INV = {
    **PPA_INVERSE,
    "log1p": np.expm1,
    "signed_log1p": lambda t: np.sign(t) * np.expm1(np.abs(t)),
}


# targets & metrics

@dataclass(frozen=True)
class TargetSpec:
    """Resolved target names, forward transforms, and train-split standardization stats."""
    names: list[str]
    kinds: list[str]
    mean: np.ndarray
    std: np.ndarray


def parse_csv_list(raw: str) -> list[str]:
    """Parse a non-empty comma-separated list of tokens."""
    items = [p.strip() for p in raw.split(",") if p.strip()]
    if not items:
        raise ValueError(f"Expected non-empty comma-separated list, got {raw!r}")
    if len(set(items)) != len(items):
        raise ValueError(f"Duplicate entries in {items}")
    return items


def parse_transforms_arg(raw: str | None, target_names: list[str]) -> list[str]:
    """Resolve transform per target from ``name=kind,...`` overrides over ``DEFAULT_TRANSFORMS``."""
    mapping = dict(DEFAULT_TRANSFORMS)
    if raw:
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            name, sep, kind = item.partition("=")
            if not sep:
                raise ValueError(f"Invalid --transforms entry {item!r}; expected target=kind")
            name, kind = name.strip(), kind.strip()
            if kind not in TRANSFORMS_FWD:
                raise ValueError(f"Unknown transform {kind!r}; choose from {sorted(TRANSFORMS_FWD)}")
            mapping[name] = kind
    missing = [n for n in target_names if n not in mapping]
    if missing:
        raise ValueError(f"No transform configured for targets {missing}; pass --transforms {missing[0]}=none")
    return [mapping[n] for n in target_names]


def forward_targets(Y: np.ndarray, kinds: list[str], ids: list[str], names: list[str]) -> np.ndarray:
    """Apply target forward transforms column-wise with domain checks."""
    out = np.empty_like(Y, dtype=np.float64)
    for j, kind in enumerate(kinds):
        col = Y[:, j].astype(np.float64)
        if kind == "log10" and (col <= 0).any():
            bad = [ids[i] for i in np.where(col <= 0)[0][:5]]
            raise ValueError(f"target {names[j]}: log10 of values <= 0 (e.g. {bad}); use log1p or signed_log")
        if kind == "log1p" and (col <= -1).any():
            bad = [ids[i] for i in np.where(col <= -1)[0][:5]]
            raise ValueError(f"target {names[j]}: log1p of values <= -1 (e.g. {bad}); use signed_log1p or none")
        out[:, j] = TRANSFORMS_FWD[kind](col)
    return out


def inverse_targets(Yt: np.ndarray, kinds: list[str]) -> np.ndarray:
    """Invert forward transforms back to the original PPA scale."""
    return np.stack([TRANSFORMS_INV[k](Yt[:, j]) for j, k in enumerate(kinds)], axis=1)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       y_true_t: np.ndarray, y_pred_t: np.ndarray,
                       y_true_norm: np.ndarray, y_pred_norm: np.ndarray,
                       target_names: list[str], mape_eps: float = 1e-9) -> dict:
    """Compute per-target and macro-averaged metrics on normalized, transformed, and original scales."""
    per_target = {}
    for j, name in enumerate(target_names):
        yt_raw, yp_raw = y_true[:, j], y_pred[:, j]
        yt_tr, yp_tr = y_true_t[:, j], y_pred_t[:, j]
        yt_n, yp_n = y_true_norm[:, j], y_pred_norm[:, j]
        per_target[name] = {
            "pcc": pcc(yt_raw, yp_raw),
            "spearman": spearman(yt_raw, yp_raw),
            "r2": r2(yt_raw, yp_raw),
            "mae": mae(yt_raw, yp_raw),
            "rmse": rmse(yt_raw, yp_raw),
            "mape": mape(yt_raw, yp_raw, mape_eps),
            "pcc_t": pcc(yt_tr, yp_tr),
            "spearman_t": spearman(yt_tr, yp_tr),
            "r2_t": r2(yt_tr, yp_tr),
            "mae_t": mae(yt_tr, yp_tr),
            "rmse_t": rmse(yt_tr, yp_tr),
            "mae_norm": mae(yt_n, yp_n),
            "rmse_norm": rmse(yt_n, yp_n),
            "r2_norm": r2(yt_n, yp_n),
            "pcc_norm": pcc(yt_n, yp_n),
            "spearman_norm": spearman(yt_n, yp_n),
            "n": int(len(yt_raw)),
        }
    keys = ("pcc", "spearman", "r2", "mae", "rmse", "mape", "pcc_t", "spearman_t", "r2_t", "mae_norm", "rmse_norm", "r2_norm")
    macro = {f"mean_{k}": float(np.nanmean([per_target[n][k] for n in target_names])) for k in keys}
    return {"per_target": per_target, "macro": macro}


# dataset & leak-free splits

@dataclass
class PreparedDataset:
    """Deduplicated CircuitNet designs, leakage flags, raw/transformed targets, and disjoint splits."""
    root: Path
    entries: list[dict]
    target_names: list[str]
    target_kinds: list[str]
    Y: np.ndarray
    Yt: np.ndarray
    dropped: list[str]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def load_circuitnet_entries(data_dir: str | Path, cache_dir: str | Path, leakage_dir: str | Path | None,
                            cfg: dict, target_names: list[str], target_kinds: list[str],
                            dedup: float = 0.8, dedup_keep: str = "structure", leakage_threshold: float = 0.8,
                            limit: int | None = None, seed: int = 0, allow_no_leakage: bool = False,
                            ignore_seen: bool = False) -> tuple[Path, list[dict], np.ndarray, np.ndarray, list[str]]:
    """Load deduplicated CircuitNet designs, attach ``seen`` flags, and drop rows with missing targets."""
    root = find_root(Path(data_dir).expanduser())
    if root is None:
        raise SystemExit(f"{data_dir}: not a CircuitNet 3.0 folder (expected dataset/Final)")
    root = root.resolve()
    cache = Path(cache_dir)
    groups = dedup_index(build_index(root, cache), root, cache, dedup, dedup_keep)

    if leakage_dir:
        lpath = Path(leakage_dir).expanduser().resolve()
        seen_map = join_leakage(groups, lpath, dedup, source_names(cfg["data"]["sources"]), leakage_threshold, cfg)
    else:
        if not (allow_no_leakage or ignore_seen):
            raise SystemExit("Pass --leakage-dir <dir> (or --ignore-seen / --allow-no-leakage explicitly).")
        mode_note = "--ignore-seen" if ignore_seen else "--allow-no-leakage"
        print(f"[ppa_sft] {mode_note} set without --leakage-dir; treating all CircuitNet groups as clean.")
        seen_map = {e["id"]: False for e in groups}

    entries = sorted(groups, key=lambda e: id_order(e["id"]))
    if limit is not None and limit < len(entries):
        pick = np.random.default_rng(seed).permutation(len(entries))[:limit]
        entries = [entries[i] for i in sorted(pick)]
    entries = [{**e, "seen": bool(seen_map[e["id"]])} for e in entries]

    cols = []
    for name in target_names:
        if name not in LABELS:
            raise ValueError(f"Unknown CircuitNet label {name!r}; choose from {LABELS}")
        cols.append([e["labels"][LABELS.index(name)] for e in entries])
    Y = np.asarray(cols, dtype=np.float64).T
    missing = np.isnan(Y).any(axis=1)
    dropped = [e["id"] for e, m in zip(entries, missing) if m]
    if dropped:
        entries = [e for e, m in zip(entries, missing) if not m]
        Y = Y[~missing]
    Yt = forward_targets(Y, target_kinds, [e["id"] for e in entries], target_names)
    return root, entries, Y, Yt, dropped


def make_leak_free_splits(entries: list[dict], n_folds: int = 5, test_fold: int = 0,
                          val_fold: int | None = None, seed: int = 0,
                          clean_train_only: bool = False,
                          ignore_seen: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition deduplicated entries into leak-free ``(train, val, test)`` indices.

    By default (``ignore_seen=False``), only clean groups (``not e["seen"]``) are partitioned into
    ``n_folds`` parts using the same permutation convention as ``CircuitNetData.folds(n_folds, seed)``:
    ``test_fold`` is held out as ``test``, ``val_fold`` (default ``(test_fold + 1) % n_folds``) is
    ``val``, and the remaining clean folds (plus ``seen`` groups unless ``clean_train_only=True``) form
    ``train``.

    When ``ignore_seen=True`` (mutually exclusive with ``clean_train_only=True``), ``e["seen"]`` is ignored
    and all deduplicated entries are partitioned evenly across all ``n_folds`` folds into ``test``,
    ``val``, and ``train`` (~249-250 test, ~249-250 val, ~747-749 train for 1,247 designs).
    """
    if ignore_seen and clean_train_only:
        raise ValueError("--ignore-seen and --clean-train-only are mutually exclusive")
    if n_folds < 3:
        raise ValueError(f"n_folds must be >= 3 to form disjoint train/val/test folds, got {n_folds}")
    if val_fold is None:
        val_fold = (test_fold + 1) % n_folds
    if not (0 <= test_fold < n_folds and 0 <= val_fold < n_folds) or test_fold == val_fold:
        raise ValueError(f"Invalid fold selection: n_folds={n_folds}, test_fold={test_fold}, val_fold={val_fold}")

    pool = (np.arange(len(entries), dtype=np.int64) if ignore_seen
            else np.array([i for i, e in enumerate(entries) if not e["seen"]], dtype=np.int64))
    if len(pool) < n_folds:
        kind = "total" if ignore_seen else "clean"
        raise SystemExit(f"{len(pool)} {kind} designs cannot be split into {n_folds} folds")
    parts = np.array_split(pool[np.random.default_rng(seed).permutation(len(pool))], n_folds)

    test_idx = np.sort(parts[test_fold]).astype(np.int64)
    val_idx = np.sort(parts[val_fold]).astype(np.int64)
    train_parts = [np.sort(parts[k]) for k in range(n_folds) if k not in (test_fold, val_fold)]
    if not ignore_seen and not clean_train_only:
        seen = np.array([i for i, e in enumerate(entries) if e["seen"]], dtype=np.int64)
        if seen.size:
            train_parts.append(seen)
    train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)

    _verify_splits(entries, train_idx, val_idx, test_idx, ignore_seen=ignore_seen)
    return train_idx, val_idx, test_idx


def _verify_splits(entries: list[dict], train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray,
                   ignore_seen: bool = False) -> None:
    """Enforce zero design/group overlap across splits (and zero seen designs in val/test unless ``ignore_seen``)."""
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    if not (s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)):
        raise RuntimeError("Train/val/test splits overlap")
    if not ignore_seen:
        if any(entries[i]["seen"] for i in val_idx):
            raise RuntimeError("A seen (DeepRTL-overlapping) design ended up in validation")
        if any(entries[i]["seen"] for i in test_idx):
            raise RuntimeError("A seen (DeepRTL-overlapping) design ended up in test")
    grp = lambda idx: {m for i in idx for m in entries[i].get("group", [entries[i]["id"]])}
    g_tr, g_va, g_te = grp(train_idx), grp(val_idx), grp(test_idx)
    if not (g_tr.isdisjoint(g_va) and g_tr.isdisjoint(g_te) and g_va.isdisjoint(g_te)):
        raise RuntimeError("Near-duplicate group members overlap across train/val/test splits")


def build_prepared_dataset(cfg: dict, args: argparse.Namespace) -> PreparedDataset:
    """Load CircuitNet, targets, and train/val/test splits from CLI args."""
    t_names = parse_csv_list(args.targets)
    t_kinds = parse_transforms_arg(args.transforms, t_names)
    root, entries, Y, Yt, dropped = load_circuitnet_entries(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir or cfg["data"]["cache_dir"],
        leakage_dir=args.leakage_dir,
        cfg=cfg,
        target_names=t_names,
        target_kinds=t_kinds,
        dedup=args.dedup,
        dedup_keep=args.dedup_keep,
        leakage_threshold=args.leakage_threshold,
        limit=args.limit,
        seed=args.split_seed,
        allow_no_leakage=args.allow_no_leakage,
        ignore_seen=args.ignore_seen,
    )
    train_idx, val_idx, test_idx = make_leak_free_splits(
        entries,
        n_folds=args.folds,
        test_fold=args.fold,
        val_fold=args.val_fold,
        seed=args.split_seed,
        clean_train_only=args.clean_train_only,
        ignore_seen=args.ignore_seen,
    )
    return PreparedDataset(root, entries, t_names, t_kinds, Y, Yt, dropped, train_idx, val_idx, test_idx)


# model, LoRA & regression head

class PPARegressionHead(nn.Module):
    """LayerNorm + optional bottleneck MLP regression head on pooled RTL embeddings."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.norm = nn.LayerNorm(self.in_dim)
        if self.hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Dropout(self.dropout_p),
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout_p),
                nn.Linear(self.hidden_dim, self.out_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Dropout(self.dropout_p),
                nn.Linear(self.in_dim, self.out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., in_dim]`` pooled embeddings -> ``[..., out_dim]`` float32 normalized target predictions."""
        return self.net(self.norm(x.float()))

    def meta(self) -> dict:
        return {"in_dim": self.in_dim, "out_dim": self.out_dim, "hidden_dim": self.hidden_dim, "dropout": self.dropout_p}


def resolve_ppa_config(base_config: str, model: str = "llada", overrides: list[str] = (),
                       pooling: str | None = None, layers: str | None = None,
                       raw_code: bool = False) -> dict:
    """Resolve base config + model choice + embedding settings for PPA fine-tuning."""
    cfg = load_config(base_config, list(overrides))
    if model == "llama":
        cfg = baseline_config(cfg)
    elif model != "llada":
        spec = resolve_model(model)
        cfg["model"]["name"] = model
        cfg["model"]["family"] = spec["family"]
        cfg["model"]["mask_token_id"] = "auto"

    if pooling:
        cfg["embedding"]["pooling"] = parse_csv_list(pooling)
    if layers:
        cfg["embedding"]["layers"] = [float(x.strip()) if "." in x else int(x.strip()) for x in layers.split(",") if x.strip()]
    if raw_code:
        cfg["embedding"]["raw_code"] = True
    return cfg


def attach_ppa_lora(lm, cfg: dict, lora_r: int, lora_alpha: float, lora_dropout: float,
                    use_rslora: bool = False, checkpoint_is_peft_unmerged: bool = False,
                    gradient_checkpointing: bool = True):
    """Attach a low-rank regression LoRA (``r=4|8``) onto blocks up to the deepest read layer.

    When starting from a curriculum LoRA checkpoint loaded unquantized with ``merge_lora=True``,
    ``load_model(..., training=False)`` has already folded the curriculum adapter into the base weights,
    so a fresh low-rank ``get_peft_model`` attaches cleanly. If a quantized adapter could not be merged,
    the curriculum adapter stays frozen and a separate ``"ppa"`` adapter is stacked and activated alongside it.
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    n_blocks = max(resolve_layers(cfg["embedding"]["layers"], len(find_blocks(lm.model)[1])))
    if n_blocks == 0:
        raise ValueError("embedding.layers reads only layer 0 (embeddings); cannot attach block LoRA")
    targets = ntk_target_regex(lm.model, n_blocks)
    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        use_rslora=bool(use_rslora),
        bias="none",
        target_modules=targets,
    )

    # Freeze all existing backbone parameters first.
    lm.model.requires_grad_(False)
    adapter_name = "default"
    if isinstance(lm.model, PeftModel) or checkpoint_is_peft_unmerged:
        adapter_name = "ppa"
        if adapter_name in lm.model.peft_config:
            raise RuntimeError(f"Model already carries adapter named {adapter_name!r}")
        active = list(lm.model.base_model.active_adapters)
        lm.model.add_adapter(adapter_name, lora_cfg)
        lm.model.base_model.set_adapter(active + [adapter_name])
        for n, p in lm.model.named_parameters():
            p.requires_grad = (f".{adapter_name}." in n) and (".lora_" in n)
    else:
        lm.model = get_peft_model(lm.model, lora_cfg)

    if gradient_checkpointing and not getattr(lm.model, "_ppa_sft_ckpt", False):
        enable_activation_checkpointing(lm.model)
        lm.model._ppa_sft_ckpt = True
    lm.model.train()
    return adapter_name


def load_ppa_backbone(cfg: dict, checkpoint: str | None, lora_r: int, lora_alpha: float,
                      lora_dropout: float, use_rslora: bool = False, gradient_checkpointing: bool = True):
    """Load base (or merged curriculum checkpoint) model + tokenizer and attach regression LoRA."""
    work_cfg = json.loads(json.dumps(cfg))
    quant_kind = work_cfg["finetune"].get("quantization", "none")
    work_cfg["model"]["merge_lora"] = (quant_kind == "none")
    lm = load_model(work_cfg, training=False, checkpoint_dir=checkpoint)
    from peft import PeftModel
    unmerged = isinstance(lm.model, PeftModel)
    adapter_name = attach_ppa_lora(
        lm, work_cfg, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        use_rslora=use_rslora, checkpoint_is_peft_unmerged=unmerged,
        gradient_checkpointing=gradient_checkpointing,
    )
    diff = DiffEmbedder(work_cfg, lm)
    return lm, diff, adapter_name


# loss, step & eval

def make_loss_fn(kind: str, huber_beta: float = 1.0):
    """Normalized regression loss over ``[d]`` predictions and standardized targets."""
    if kind == "huber":
        return nn.SmoothL1Loss(beta=float(huber_beta))
    if kind == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unknown regression loss {kind!r}; choose from ('huber', 'mse')")


def _save_rng_state():
    state = [torch.get_rng_state()]
    if torch.cuda.is_available():
        state.append(torch.cuda.get_rng_state())
    return tuple(state)


def _restore_rng_state(state) -> None:
    torch.set_rng_state(state[0])
    if len(state) > 1 and torch.cuda.is_available():
        torch.cuda.set_rng_state(state[1])


def forward_backward_design(diff: DiffEmbedder, head: PPARegressionHead, chunk_ids: list[list[int]],
                            y_norm: torch.Tensor, loss_fn, loss_scale: float = 1.0) -> tuple[float, np.ndarray]:
    """Compute loss and accumulate exact gradients for one design, using O(1)-chunk peak VRAM.

    For single-chunk designs, runs one forward and backward pass directly. For multi-chunk designs
    (CircuitNet has up to 29 chunks), runs Pass 1 under ``torch.no_grad`` to get dL/dv_c per chunk
    through the regression head and token-weighted chunk pooling, then runs Pass 2 chunk-by-chunk with
    identical saved RNG state so dropout masks match bit-for-bit across both passes.
    """
    ntok = [len(c) for c in chunk_ids]
    if len(chunk_ids) == 1:
        with torch.enable_grad():
            vec = diff.chunk_vector(chunk_ids[0])
            emb = diff.design_vector(vec.unsqueeze(0), ntok)
            pred = head(emb)
            loss = loss_fn(pred, y_norm)
            (loss * loss_scale).backward()
        return float(loss.detach().item()), pred.detach().float().cpu().numpy()

    rng_states = []
    vecs_list = []
    with torch.no_grad():
        for c_ids in chunk_ids:
            rng_states.append(_save_rng_state())
            vecs_list.append(diff.chunk_vector(c_ids))
    vecs_leaf = torch.stack(vecs_list).detach().requires_grad_(True)
    with torch.enable_grad():
        emb = diff.design_vector(vecs_leaf, ntok)
        pred = head(emb)
        loss = loss_fn(pred, y_norm)
        (loss * loss_scale).backward()
    grad_vecs = vecs_leaf.grad.detach()

    for c_ids, g_c, rstate in zip(chunk_ids, grad_vecs, rng_states):
        _restore_rng_state(rstate)
        with torch.enable_grad():
            v_c = diff.chunk_vector(c_ids)
            (v_c * g_c).sum().backward()
    return float(loss.detach().item()), pred.detach().float().cpu().numpy()


@torch.no_grad()
def evaluate_split(diff: DiffEmbedder, head: PPARegressionHead, indices: np.ndarray,
                   chunks_by_design: list[list[list[int]]], Y_raw: np.ndarray, Y_t: np.ndarray,
                   target_spec: TargetSpec, loss_fn, mape_eps: float = 1e-9) -> dict:
    """Evaluate backbone + regression head on a split; restores previous train/eval modes."""
    was_lm_train, was_head_train = diff.emb.model.training, head.training
    diff.emb.model.eval()
    head.eval()

    preds_norm, losses = [], []
    y_mean_t = torch.as_tensor(target_spec.mean, dtype=torch.float32)
    y_std_t = torch.as_tensor(target_spec.std, dtype=torch.float32)
    try:
        for idx in indices:
            c_ids = chunks_by_design[int(idx)]
            ntok = [len(c) for c in c_ids]
            vecs = torch.stack([diff.chunk_vector(c) for c in c_ids])
            emb = diff.design_vector(vecs, ntok)
            pred = head(emb).cpu()
            y_n = (torch.as_tensor(Y_t[idx], dtype=torch.float32) - y_mean_t) / y_std_t
            losses.append(float(loss_fn(pred, y_n).item()))
            preds_norm.append(pred.numpy())
    finally:
        diff.emb.model.train(was_lm_train)
        head.train(was_head_train)

    y_pred_norm = np.stack(preds_norm).astype(np.float64)
    y_true_t = Y_t[indices]
    y_true_raw = Y_raw[indices]
    y_true_norm = (y_true_t - target_spec.mean) / target_spec.std
    y_pred_t = y_pred_norm * target_spec.std + target_spec.mean
    y_pred_raw = inverse_targets(y_pred_t, target_spec.kinds)
    summary = regression_metrics(
        y_true_raw, y_pred_raw, y_true_t, y_pred_t, y_true_norm, y_pred_norm, target_spec.names, mape_eps=mape_eps,
    )
    return {
        "loss": float(np.mean(losses)),
        "macro": summary["macro"],
        "per_target": summary["per_target"],
        "y_true": y_true_raw,
        "y_pred": y_pred_raw,
        "y_true_t": y_true_t,
        "y_pred_t": y_pred_t,
        "y_pred_norm": y_pred_norm,
    }


def build_ppa_optimizer(lm_model: nn.Module, head: PPARegressionHead, lr: float, head_lr: float | None,
                        weight_decay: float, betas: tuple[float, float] = (0.9, 0.999)) -> torch.optim.Optimizer:
    """AdamW over LoRA + regression head parameters, excluding 1D norms/biases from weight decay."""
    h_lr = float(head_lr) if head_lr is not None else float(lr)
    lora_2d, lora_1d, head_2d, head_1d = [], [], [], []
    for p in lm_model.parameters():
        if p.requires_grad:
            (lora_2d if p.ndim >= 2 else lora_1d).append(p)
    for p in head.parameters():
        if p.requires_grad:
            (head_2d if p.ndim >= 2 else head_1d).append(p)
    groups = []
    if lora_2d:
        groups.append({"params": lora_2d, "lr": float(lr), "weight_decay": float(weight_decay)})
    if lora_1d:
        groups.append({"params": lora_1d, "lr": float(lr), "weight_decay": 0.0})
    if head_2d:
        groups.append({"params": head_2d, "lr": h_lr, "weight_decay": float(weight_decay)})
    if head_1d:
        groups.append({"params": head_1d, "lr": h_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=betas, fused=torch.cuda.is_available())


def save_ppa_checkpoint(out_dir: Path, lm_model: nn.Module, head: PPARegressionHead,
                        target_spec: TargetSpec, adapter_name: str, extra_meta: dict | None = None) -> None:
    """Save trainable LoRA weights, regression head state, and target standardization metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if adapter_name == "default":
        save_trainable(lm_model, out_dir, "lora")
    else:
        lm_model.save_pretrained(str(out_dir), selected_adapters=[adapter_name])
        (out_dir / "method.json").write_text(json.dumps({"method": "lora", "adapter": adapter_name}))
    torch.save({
        "head_state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "head_meta": head.meta(),
        "target_names": target_spec.names,
        "target_kinds": target_spec.kinds,
        "target_mean": target_spec.mean.tolist(),
        "target_std": target_spec.std.tolist(),
        "extra": extra_meta or {},
    }, out_dir / "ppa_head.pt")


def _snapshot_trainable_state(lm_model: nn.Module, head: PPARegressionHead) -> tuple[dict, dict]:
    """Lightweight CPU state snapshot of trainable parameters for best-val restoration."""
    lora_state = {n: p.detach().cpu().clone() for n, p in lm_model.named_parameters() if p.requires_grad}
    head_state = {n: v.detach().cpu().clone() for n, v in head.state_dict().items()}
    return lora_state, head_state


def _restore_trainable_state(lm_model: nn.Module, head: PPARegressionHead, snapshot: tuple[dict, dict]) -> None:
    lora_state, head_state = snapshot
    with torch.no_grad():
        for n, p in lm_model.named_parameters():
            if n in lora_state:
                p.copy_(lora_state[n].to(device=p.device, dtype=p.dtype))
    head.load_state_dict(head_state)


def _write_predictions_csv(path: Path, dataset: PreparedDataset, split_name: str, indices: np.ndarray, eval_out: dict) -> None:
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["split", "id", "seen", "target", "y_true", "y_pred", "y_true_t", "y_pred_t", "y_pred_norm"])
        for row_i, ds_idx in enumerate(indices):
            entry = dataset.entries[int(ds_idx)]
            for col_j, t_name in enumerate(dataset.target_names):
                w.writerow([
                    split_name,
                    entry["id"],
                    int(entry["seen"]),
                    t_name,
                    f"{eval_out['y_true'][row_i, col_j]:.8g}",
                    f"{eval_out['y_pred'][row_i, col_j]:.8g}",
                    f"{eval_out['y_true_t'][row_i, col_j]:.8g}",
                    f"{eval_out['y_pred_t'][row_i, col_j]:.8g}",
                    f"{eval_out['y_pred_norm'][row_i, col_j]:.8g}",
                ])


def _write_results_csv(path: Path, rows: list[dict]) -> None:
    cols = ["checkpoint", "split", "target", "loss", "pcc", "spearman", "r2", "mae", "rmse", "mape",
            "pcc_t", "spearman_t", "r2_t", "mae_norm", "rmse_norm", "r2_norm", "n"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def train_ppa_sft(args: argparse.Namespace) -> Path:
    """Run full PPA supervised fine-tuning prototype (callable from CLI or CPU tests)."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = resolve_ppa_config(
        args.base_config, model=args.model, overrides=args.base_overrides,
        pooling=args.pooling, layers=args.layers, raw_code=args.raw_code,
    )
    dataset = build_prepared_dataset(cfg, args)

    ckpt = None if (args.pretrained or (args.checkpoint or "").lower() in ("", "none", "base")) else args.checkpoint
    mode_tag = "_ignore_seen" if args.ignore_seen else ("_clean_only" if args.clean_train_only else "")
    run_name = args.run_name or re.sub(r"[^\w.-]+", "_", f"ppa_sft_{cfg['model']['name']}{mode_tag}_r{args.lora_r}_fold{args.fold}")
    run_dir = Path(args.output_dir) / run_name
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)

    lm, diff, adapter_name = load_ppa_backbone(
        cfg, ckpt, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        use_rslora=args.use_rslora, gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    trainable_lora, total_backbone = count_parameters(lm.model)

    chunks_by_design = []
    for e in dataset.entries:
        c_ids = diff.chunks((dataset.root / e["rtl"]).read_text(errors="ignore"))
        if not c_ids:
            raise ValueError(f"Design {e['id']} produced 0 token chunks")
        chunks_by_design.append(c_ids)

    with torch.no_grad():
        was_t = lm.model.training
        lm.model.eval()
        probe_vec = diff.chunk_vector(chunks_by_design[int(dataset.train_idx[0])][0][:64])
        in_dim = int(probe_vec.shape[-1])
        lm.model.train(was_t)

    head = PPARegressionHead(in_dim, len(dataset.target_names), hidden_dim=args.head_hidden, dropout=args.head_dropout)
    head.to(device=lm.device, dtype=torch.float32)
    head_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    y_tr = dataset.Yt[dataset.train_idx]
    mean = y_tr.mean(axis=0)
    std = np.where(y_tr.std(axis=0) > 1e-8, y_tr.std(axis=0), 1.0)
    target_spec = TargetSpec(dataset.target_names, dataset.target_kinds, mean, std)
    y_mean_t = torch.as_tensor(target_spec.mean, device=lm.device, dtype=torch.float32)
    y_std_t = torch.as_tensor(target_spec.std, device=lm.device, dtype=torch.float32)

    accum = max(1, int(args.grad_accum_steps))
    n_train = len(dataset.train_idx)
    steps_per_epoch = math.ceil(n_train / accum)
    total_steps = min(args.max_steps, args.epochs * steps_per_epoch) if args.max_steps else args.epochs * steps_per_epoch
    sched_cfg = {
        "warmup_steps": min(args.warmup_steps, max(1, total_steps // 10)),
        "schedule": args.schedule,
        "decay_fraction": args.decay_fraction,
        "min_lr_ratio": args.min_lr_ratio,
    }
    opt = build_ppa_optimizer(lm.model, head, lr=args.lr, head_lr=args.head_lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, sched_cfg))
    loss_fn = make_loss_fn(args.loss, args.huber_beta)
    all_trainable = [p for p in lm.model.parameters() if p.requires_grad] + [p for p in head.parameters() if p.requires_grad]

    print(
        f"[ppa_sft] {cfg['model']['name']} ({lm.family}) | adapter={ckpt or 'base'} | "
        f"LoRA r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} ({trainable_lora:,} params) | "
        f"head={in_dim}->{args.head_hidden or 'linear'}->{len(dataset.target_names)} ({head_params:,} params) | "
        f"backbone_total={total_backbone:,}"
    )
    print(
        f"[ppa_sft] splits (fold={args.fold}/{args.folds}, ignore_seen={args.ignore_seen}, clean_train_only={args.clean_train_only}): "
        f"train={n_train} (clean={sum(not dataset.entries[i]['seen'] for i in dataset.train_idx)}, "
        f"seen={sum(dataset.entries[i]['seen'] for i in dataset.train_idx)}), "
        f"val={len(dataset.val_idx)}, test={len(dataset.test_idx)} | targets={dataset.target_names} | "
        f"steps={total_steps} (epochs={args.epochs}, accum={accum})"
    )

    (run_dir / "config.json").write_text(json.dumps({
        "args": vars(args), "resolved_cfg": cfg, "target_names": dataset.target_names,
        "target_kinds": dataset.target_kinds, "adapter_name": adapter_name,
    }, indent=2, default=str))
    (run_dir / "splits.json").write_text(json.dumps({
        "dropped": dataset.dropped,
        "train": [dataset.entries[i]["id"] for i in dataset.train_idx],
        "val": [dataset.entries[i]["id"] for i in dataset.val_idx],
        "test": [dataset.entries[i]["id"] for i in dataset.test_idx],
        "seen_train": [dataset.entries[i]["id"] for i in dataset.train_idx if dataset.entries[i]["seen"]],
    }, indent=2))

    train_csv = open(run_dir / "metrics" / "train.csv", "w", newline="")
    train_w = csv.writer(train_csv)
    train_w.writerow(["step", "epoch", "loss", "lr", "grad_norm", "elapsed_s"])
    eval_csv = open(run_dir / "metrics" / "eval.csv", "w", newline="")
    eval_w = csv.writer(eval_csv)
    eval_w.writerow(["step", "epoch", "split", "loss", "mean_pcc_t", "mean_r2_t", "mean_spearman", "mean_mae_norm"])

    best_val_loss = float("inf")
    best_step = 0
    best_snapshot = _snapshot_trainable_state(lm.model, head)
    t0 = time.time()
    step = 0

    try:
        for epoch in range(1, args.epochs + 1):
            perm = dataset.train_idx.copy()
            np.random.default_rng(args.seed + epoch).shuffle(perm)
            for start in range(0, len(perm), accum):
                if step >= total_steps:
                    break
                win = perm[start:start + accum]
                opt.zero_grad(set_to_none=True)
                step_losses = []
                scale = 1.0 / len(win)
                for idx in win:
                    y_n = (torch.as_tensor(dataset.Yt[int(idx)], device=lm.device, dtype=torch.float32) - y_mean_t) / y_std_t
                    l_val, _ = forward_backward_design(diff, head, chunks_by_design[int(idx)], y_n, loss_fn, loss_scale=scale)
                    step_losses.append(l_val)
                gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, args.max_grad_norm).item())
                opt.step()
                sched.step()
                step += 1

                tr_loss = float(np.mean(step_losses))
                cur_lr = float(opt.param_groups[0]["lr"])
                elapsed = time.time() - t0
                train_w.writerow([step, epoch, f"{tr_loss:.6f}", f"{cur_lr:.6e}", f"{gnorm:.4f}", f"{elapsed:.1f}"])
                train_csv.flush()
                if step % max(1, args.log_every) == 0 or step == total_steps:
                    print(f"[train] step {step}/{total_steps} ep {epoch} loss={tr_loss:.4f} lr={cur_lr:.2e} gnorm={gnorm:.2f} ({elapsed:.1f}s)")

                if step % max(1, args.eval_every) == 0 or step == total_steps:
                    val_out = evaluate_split(diff, head, dataset.val_idx, chunks_by_design, dataset.Y, dataset.Yt, target_spec, loss_fn)
                    m = val_out["macro"]
                    eval_w.writerow([step, epoch, "val", f"{val_out['loss']:.6f}", f"{m['mean_pcc_t']:.4f}",
                                     f"{m['mean_r2_t']:.4f}", f"{m['mean_spearman']:.4f}", f"{m['mean_mae_norm']:.4f}"])
                    eval_csv.flush()
                    print(f"[val] step {step}: loss={val_out['loss']:.4f} pcc_t={m['mean_pcc_t']:.4f} r2_t={m['mean_r2_t']:.4f} spearman={m['mean_spearman']:.4f}")
                    if val_out["loss"] < best_val_loss:
                        best_val_loss = val_out["loss"]
                        best_step = step
                        best_snapshot = _snapshot_trainable_state(lm.model, head)
                        save_ppa_checkpoint(run_dir / "best", lm.model, head, target_spec, adapter_name,
                                            {"step": step, "epoch": epoch, "val_loss": best_val_loss})
            if step >= total_steps:
                break

        # Evaluate final model on val & test, save final/
        final_snapshot = _snapshot_trainable_state(lm.model, head)
        save_ppa_checkpoint(run_dir / "final", lm.model, head, target_spec, adapter_name,
                            {"step": step, "best_step": best_step, "best_val_loss": best_val_loss})
        final_val = evaluate_split(diff, head, dataset.val_idx, chunks_by_design, dataset.Y, dataset.Yt, target_spec, loss_fn)
        final_test = evaluate_split(diff, head, dataset.test_idx, chunks_by_design, dataset.Y, dataset.Yt, target_spec, loss_fn)

        # Evaluate best-val checkpoint on val & test
        _restore_trainable_state(lm.model, head, best_snapshot)
        best_val = evaluate_split(diff, head, dataset.val_idx, chunks_by_design, dataset.Y, dataset.Yt, target_spec, loss_fn)
        best_test = evaluate_split(diff, head, dataset.test_idx, chunks_by_design, dataset.Y, dataset.Yt, target_spec, loss_fn)
        _restore_trainable_state(lm.model, head, final_snapshot)
    finally:
        train_csv.close()
        eval_csv.close()

    pred_path = run_dir / "predictions.csv"
    if pred_path.exists():
        pred_path.unlink()
    _write_predictions_csv(pred_path, dataset, "val_best", dataset.val_idx, best_val)
    _write_predictions_csv(pred_path, dataset, "test_best", dataset.test_idx, best_test)
    _write_predictions_csv(pred_path, dataset, "test_final", dataset.test_idx, final_test)

    csv_rows = []
    results_json = {"best_step": best_step, "best_val_loss": best_val_loss, "splits": {}, "targets": dataset.target_names,
                    "transforms": dict(zip(dataset.target_names, dataset.target_kinds)), "elapsed_s": time.time() - t0}
    for ckpt_tag, sp_tag, ev in [
        ("best", "val", best_val),
        ("best", "test", best_test),
        ("final", "val", final_val),
        ("final", "test", final_test),
    ]:
        results_json["splits"][f"{ckpt_tag}/{sp_tag}"] = {
            "loss": ev["loss"], "macro": ev["macro"], "per_target": ev["per_target"],
        }
        for t_name, t_metrics in ev["per_target"].items():
            csv_rows.append({"checkpoint": ckpt_tag, "split": sp_tag, "target": t_name, "loss": ev["loss"], **t_metrics})
        csv_rows.append({
            "checkpoint": ckpt_tag, "split": sp_tag, "target": "__macro__", "loss": ev["loss"],
            "pcc": ev["macro"]["mean_pcc"], "spearman": ev["macro"]["mean_spearman"],
            "r2": ev["macro"]["mean_r2"], "mae": ev["macro"]["mean_mae"],
            "rmse": ev["macro"]["mean_rmse"], "mape": ev["macro"]["mean_mape"],
            "pcc_t": ev["macro"]["mean_pcc_t"], "spearman_t": ev["macro"]["mean_spearman_t"],
            "r2_t": ev["macro"]["mean_r2_t"], "mae_norm": ev["macro"]["mean_mae_norm"],
            "rmse_norm": ev["macro"]["mean_rmse_norm"], "r2_norm": ev["macro"]["mean_r2_norm"],
            "n": len(ev["y_true"]),
        })
    (run_dir / "results.json").write_text(json.dumps(results_json, indent=2))
    _write_results_csv(run_dir / "results.csv", csv_rows)
    bm = best_test["macro"]
    print(
        f"[done] run_dir={run_dir} | best_step={best_step} | "
        f"test(best): loss={best_test['loss']:.4f} pcc_t={bm['mean_pcc_t']:.4f} "
        f"r2_t={bm['mean_r2_t']:.4f} spearman={bm['mean_spearman']:.4f}"
    )
    return run_dir


# CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m mlops.training.ppa_sft",
        description="Direct PPA supervised fine-tuning (low-rank LoRA + regression head) on CircuitNet 3.0.",
    )
    ap.add_argument("--base-config", default="mlops/configs/default.json", help="Base training/embedding config")
    ap.add_argument("--model", default="llada", help="llada (default base model), llama (AR partner), or registry model/path")
    ap.add_argument("--pretrained", action="store_true", help="Start from pretrained base model weights (default if no --checkpoint)")
    ap.add_argument("--checkpoint", default=None, help="Curriculum LoRA/full checkpoint folder to start from (merged before PPA LoRA)")
    ap.add_argument("base_overrides", nargs="*", help="Optional dotted overrides for the base config")

    ap.add_argument("--data-dir", default="data/circuitNetv3", help="CircuitNet 3.0 folder")
    ap.add_argument("--leakage-dir", default=None, help="Leakage check folder (tools/leakage.py --dedup output)")
    ap.add_argument("--allow-no-leakage", action="store_true", help="Allow running without --leakage-dir (synthetic/pilot only)")
    ap.add_argument("--cache-dir", default=None, help="Cache dir override (defaults to cfg['data']['cache_dir'])")
    ap.add_argument("--dedup", type=float, default=0.8, help="CircuitNet similarity deduplication threshold")
    ap.add_argument("--dedup-keep", choices=("structure", "lowest_id"), default="structure")
    ap.add_argument("--leakage-threshold", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=None, help="Optional design cap for pilot/smoke tests")

    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS), help="Comma-separated CircuitNet targets")
    ap.add_argument("--transforms", default=None, help="Comma-separated target=transform overrides (log10,log1p,signed_log,signed_log1p,none)")
    ap.add_argument("--folds", type=int, default=5, help="Number of clean partitions (>= 3)")
    ap.add_argument("--fold", type=int, default=0, help="Clean fold index held out as test split")
    ap.add_argument("--val-fold", type=int, default=None, help="Clean fold index used as val split (default: (fold + 1) %% folds)")
    ap.add_argument("--split-seed", type=int, default=0, help="Seed for clean fold partitioning")
    seen_group = ap.add_mutually_exclusive_group()
    seen_group.add_argument("--clean-train-only", action="store_true",
                            help="Exclude DeepRTL-seen CircuitNet designs even from training")
    seen_group.add_argument("--ignore-seen", action="store_true",
                            help="Ignore DeepRTL seen flags and split all deduplicated designs evenly across all folds")

    ap.add_argument("--pooling", default=None, help="Override embedding pooling (e.g. answer, code_mean, last_token)")
    ap.add_argument("--layers", default=None, help="Override embedding layers (e.g. 0.75 or 0.5,1.0)")
    ap.add_argument("--raw-code", action="store_true", help="Use bare RTL tokens without prompt wrapper")

    ap.add_argument("--lora-r", type=int, default=8, help="Low-rank LoRA rank (e.g. 4 or 8)")
    ap.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha scaling")
    ap.add_argument("--lora-dropout", type=float, default=0.1, help="LoRA dropout")
    ap.add_argument("--use-rslora", action="store_true", help="Enable rank-stabilized LoRA")
    ap.add_argument("--head-hidden", type=int, default=256, help="MLP hidden width (0 = linear head)")
    ap.add_argument("--head-dropout", type=float, default=0.1, help="Dropout inside regression head")
    ap.add_argument("--no-gradient-checkpointing", action="store_true", help="Disable block activation checkpointing")

    ap.add_argument("--loss", choices=("huber", "mse"), default="huber", help="Normalized target loss")
    ap.add_argument("--huber-beta", type=float, default=1.0, help="SmoothL1 beta threshold")
    ap.add_argument("--epochs", type=int, default=10, help="Number of passes over CircuitNet training split")
    ap.add_argument("--max-steps", type=int, default=None, help="Optional optimizer step cap (e.g. 2 for smoke test)")
    ap.add_argument("--grad-accum-steps", type=int, default=16, help="Designs accumulated per optimizer step (micro_batch_size=1)")
    ap.add_argument("--lr", type=float, default=5e-5, help="Learning rate for LoRA parameters")
    ap.add_argument("--head-lr", type=float, default=2e-4, help="Learning rate for regression head (default: 2e-4)")
    ap.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay on matrix weights")
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--schedule", choices=("wsd", "cosine", "constant"), default="cosine")
    ap.add_argument("--decay-fraction", type=float, default=0.1)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=str(ROOT / "runs"), help="Root directory for PPA SFT run artifacts")
    ap.add_argument("--run-name", default=None, help="Optional explicit run folder name")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    return train_ppa_sft(args)


if __name__ == "__main__":
    main()
