"""Extract pooled pre-head RTL embeddings from trained PPA SFT LoRA checkpoints.

Strictly isolated per fold: for each fold k run directory (e.g. ``runs/ppa_sft_qwen_3st_r16_fold0``),
reconstructs that fold's exact CircuitNet 3.0 dataset and ``IGNORE_SEEN=1`` train/val/test split,
verifies it against ``splits.json`` and ``ppa_head.pt``, loads the fold's backbone + LoRA weights
(including any curriculum base checkpoint merged prior to PPA SFT), extracts the pooled pre-head
``DiffEmbedder`` vectors for all designs, merges Yosys features by ``design_id``, and writes
``embeddings_sft/<tag>_<ckpt>/fold_<k>/embeddings.npz`` + ``meta.json``.

Does NOT modify ``mlops/training/ppa_sft.py`` and does NOT run TabPFN or downstream regression.

Example::

    python -m mlops.eval.extract_sft_embeddings \
        --runs runs/ppa_sft_qwen_3st_r16_fold0 \
        --ckpt best
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlops.loading.model import load_model  # noqa: E402
from mlops.training.ppa_sft import (  # noqa: E402
    DEFAULT_TARGETS,
    PPARegressionHead,
    load_circuitnet_entries,
    make_leak_free_splits,
    parse_csv_list,
    parse_transforms_arg,
)
from ppa_kernel.gradients.diff_embed import DiffEmbedder  # noqa: E402

DEFAULT_YOSYS_CSV = "data/yosys_features_2004.csv"
DEFAULT_OUT_DIR = "embeddings_sft"
YOSYS_FEATURE_COLS = [
    "clock_constraint",
    "num_wires",
    "num_wire_bits",
    "num_cells",
    "num_dff",
    "num_comb_cells",
    "abc_logic_depth",
]


def infer_tag(run_name: str) -> str:
    """Derive a clean experiment tag from a run folder name (e.g. ``ppa_sft_qwen_3st_r16_fold0`` -> ``qwen_3st_r16``)."""
    tag = re.sub(r"^ppa_sft_", "", run_name)
    tag = re.sub(r"_fold\d+$", "", tag)
    return tag


def load_yosys_merged(yosys_csv: Path, design_ids: list[str]) -> dict[str, np.ndarray]:
    """Load Yosys synthesis features and align strictly by ``design_id``."""
    if not yosys_csv.is_file():
        raise FileNotFoundError(f"Yosys features CSV not found: {yosys_csv}")
    df = pd.read_csv(yosys_csv)
    if "design_id" not in df.columns:
        raise ValueError(f"{yosys_csv}: missing 'design_id' column")
    if df["design_id"].astype(str).duplicated().any():
        raise ValueError(f"{yosys_csv}: duplicate 'design_id' rows found")

    sub = df.set_index(df["design_id"].astype(str)).reindex(design_ids)
    missing = [did for did, is_na in zip(design_ids, sub["status"].isna()) if is_na]
    if missing:
        raise RuntimeError(
            f"{yosys_csv}: {len(missing)} CircuitNet design_ids missing (first 5: {missing[:5]})"
        )

    missing_cols = [c for c in YOSYS_FEATURE_COLS if c not in sub.columns]
    if missing_cols:
        raise ValueError(f"{yosys_csv}: missing expected feature columns {missing_cols}")

    feats = sub[YOSYS_FEATURE_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(feats).all():
        raise ValueError(f"{yosys_csv}: non-finite values found in aligned Yosys features")

    status = np.asarray(sub["status"].astype(str).tolist(), dtype=str)
    ok = (status == "ok").astype(bool)
    top_mod = (
        np.asarray(sub["top_module"].fillna("").astype(str).tolist(), dtype=str)
        if "top_module" in sub.columns
        else np.full(len(design_ids), "", dtype="<U1")
    )
    return {
        "yosys_features": feats,
        "yosys_feature_names": np.asarray(YOSYS_FEATURE_COLS, dtype=str),
        "yosys_status": status,
        "yosys_ok": ok,
        "yosys_top_module": top_mod,
    }


def reconstruct_and_verify_fold(run_dir: Path, run_cfg: dict, *, allow_non_ignore_seen: bool = False) -> dict:
    """Reconstruct dataset, targets, and splits from ``run_dir/config.json`` and verify against ``splits.json``."""
    args_d = run_cfg["args"]
    resolved_cfg = run_cfg["resolved_cfg"]

    ignore_seen = bool(args_d.get("ignore_seen", False))
    if not ignore_seen and not allow_non_ignore_seen:
        raise RuntimeError(
            f"{run_dir}: expected ignore_seen=True, got ignore_seen={ignore_seen}. "
            "Pass --allow-non-ignore-seen to override."
        )

    t_names = parse_csv_list(args_d.get("targets") or ",".join(DEFAULT_TARGETS))
    t_kinds = parse_transforms_arg(args_d.get("transforms"), t_names)
    cache_dir = args_d.get("cache_dir") or resolved_cfg["data"]["cache_dir"]

    root, entries, Y, Yt, dropped = load_circuitnet_entries(
        data_dir=args_d["data_dir"],
        cache_dir=cache_dir,
        leakage_dir=args_d.get("leakage_dir"),
        cfg=resolved_cfg,
        target_names=t_names,
        target_kinds=t_kinds,
        dedup=float(args_d.get("dedup", 0.8)),
        dedup_keep=args_d.get("dedup_keep", "structure"),
        leakage_threshold=float(args_d.get("leakage_threshold", 0.8)),
        limit=args_d.get("limit"),
        seed=int(args_d.get("split_seed", 0)),
        allow_no_leakage=bool(args_d.get("allow_no_leakage", False)),
        ignore_seen=ignore_seen,
    )

    n_folds = int(args_d.get("folds", 5))
    fold = int(args_d["fold"])
    val_fold = args_d.get("val_fold")
    split_seed = int(args_d.get("split_seed", 0))
    clean_train_only = bool(args_d.get("clean_train_only", False))

    train_idx, val_idx, test_idx = make_leak_free_splits(
        entries,
        n_folds=n_folds,
        test_fold=fold,
        val_fold=val_fold,
        seed=split_seed,
        clean_train_only=clean_train_only,
        ignore_seen=ignore_seen,
    )

    splits_path = run_dir / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits.json in {run_dir}")
    saved_splits = json.loads(splits_path.read_text())

    design_ids = [e["id"] for e in entries]
    rec_train = [design_ids[i] for i in train_idx]
    rec_val = [design_ids[i] for i in val_idx]
    rec_test = [design_ids[i] for i in test_idx]

    if dropped != saved_splits.get("dropped", []):
        raise RuntimeError(f"{run_dir}: dropped mismatch vs splits.json")
    if rec_train != saved_splits["train"]:
        raise RuntimeError(f"{run_dir}: reconstructed train split does not match splits.json")
    if rec_val != saved_splits["val"]:
        raise RuntimeError(f"{run_dir}: reconstructed val split does not match splits.json")
    if rec_test != saved_splits["test"]:
        raise RuntimeError(f"{run_dir}: reconstructed test split does not match splits.json")

    split_labels = np.full(len(entries), "", dtype="<U8")
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "val"
    split_labels[test_idx] = "test"
    if (split_labels == "").any():
        raise RuntimeError(f"{run_dir}: some entries have no assigned train/val/test split")

    y_tr = Yt[train_idx]
    mean = y_tr.mean(axis=0)
    std = np.where(y_tr.std(axis=0) > 1e-8, y_tr.std(axis=0), 1.0)

    return {
        "root": root,
        "entries": entries,
        "design_ids": design_ids,
        "Y": Y,
        "Yt": Yt,
        "target_names": t_names,
        "target_kinds": t_kinds,
        "target_mean": mean,
        "target_std": std,
        "fold": fold,
        "n_folds": n_folds,
        "split_seed": split_seed,
        "ignore_seen": ignore_seen,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "split_labels": split_labels,
    }


def load_sft_backbone(run_cfg: dict, sft_ckpt_dir: Path) -> tuple[object, DiffEmbedder]:
    """Load base/curriculum model + fold SFT LoRA adapter in eval mode without touching regression head."""
    from peft import PeftModel

    args_d = run_cfg["args"]
    work_cfg = copy.deepcopy(run_cfg["resolved_cfg"])
    quant_kind = work_cfg["finetune"].get("quantization", "none")

    raw_ckpt = args_d.get("checkpoint")
    is_pretrained = bool(args_d.get("pretrained", False)) or (raw_ckpt or "").lower() in ("", "none", "base")
    base_ckpt = None if is_pretrained else raw_ckpt
    if base_ckpt is not None:
        base_path = Path(base_ckpt)
        if not base_path.is_absolute():
            base_path = ROOT / base_path
        if not base_path.is_dir():
            raise FileNotFoundError(f"Base curriculum checkpoint not found: {base_path}")
        base_ckpt = str(base_path)

    # Match ppa_sft.load_ppa_backbone: curriculum adapter (if any) is merged into base weights before PPA LoRA.
    work_cfg["model"]["merge_lora"] = (quant_kind == "none")
    lm = load_model(work_cfg, training=False, checkpoint_dir=base_ckpt)

    if not (sft_ckpt_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {sft_ckpt_dir}")

    if isinstance(lm.model, PeftModel):
        # Quantized curriculum fallback: curriculum adapter stayed unmerged and SFT adapter was stacked.
        adapter_name = run_cfg.get("adapter_name", "ppa")
        active = list(lm.model.base_model.active_adapters)
        lm.model.load_adapter(str(sft_ckpt_dir), adapter_name=adapter_name, is_trainable=False)
        lm.model.base_model.set_adapter(active + [adapter_name])
    else:
        # Standard unquantized path: keep PPA SFT LoRA unmerged (float32 adapter path) to match ppa_sft eval.
        lm.model = PeftModel.from_pretrained(lm.model, str(sft_ckpt_dir), is_trainable=False)

    lm.model.eval().requires_grad_(False)
    diff = DiffEmbedder(work_cfg, lm)
    return lm, diff


def verify_head_metadata_and_predictions(
    run_dir: Path,
    sft_ckpt_dir: Path,
    ckpt_tag: str,
    fold_data: dict,
    embeddings: np.ndarray | None = None,
    subset_indices: np.ndarray | None = None,
) -> dict:
    """Verify ``ppa_head.pt`` standardization stats and (if available) pre-head -> head output vs ``predictions.csv``."""
    head_path = sft_ckpt_dir / "ppa_head.pt"
    if not head_path.is_file():
        raise FileNotFoundError(f"Missing ppa_head.pt in {sft_ckpt_dir}")
    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)

    if list(ckpt["target_names"]) != fold_data["target_names"]:
        raise RuntimeError(f"{head_path}: target_names mismatch")
    if list(ckpt["target_kinds"]) != fold_data["target_kinds"]:
        raise RuntimeError(f"{head_path}: target_kinds mismatch")
    if not np.allclose(ckpt["target_mean"], fold_data["target_mean"], atol=1e-6, rtol=1e-6):
        raise RuntimeError(f"{head_path}: target_mean mismatch vs reconstructed train split")
    if not np.allclose(ckpt["target_std"], fold_data["target_std"], atol=1e-6, rtol=1e-6):
        raise RuntimeError(f"{head_path}: target_std mismatch vs reconstructed train split")

    info = {"head_meta": ckpt["head_meta"], "head_extra": ckpt.get("extra", {})}
    if embeddings is None:
        return info

    in_dim = int(ckpt["head_meta"]["in_dim"])
    if embeddings.shape[1] != in_dim:
        raise RuntimeError(f"Embedding dim {embeddings.shape[1]} != ppa_head in_dim {in_dim}")

    pred_csv = run_dir / "predictions.csv"
    split_tag = f"test_{ckpt_tag}"
    if not pred_csv.is_file():
        return info

    df_pred = pd.read_csv(pred_csv)
    sub_df = df_pred[df_pred["split"] == split_tag]
    if sub_df.empty and ckpt_tag == "best":
        split_tag = "val_best"
        sub_df = df_pred[df_pred["split"] == split_tag]
    if sub_df.empty:
        return info

    hm = ckpt["head_meta"]
    head = PPARegressionHead(hm["in_dim"], hm["out_dim"], hidden_dim=hm["hidden_dim"], dropout=hm["dropout"])
    head.load_state_dict(ckpt["head_state"])
    head.eval()

    # Map design_id -> row position in `embeddings`
    if subset_indices is None:
        id_to_row = {did: idx for idx, did in enumerate(fold_data["design_ids"])}
    else:
        id_to_row = {fold_data["design_ids"][int(ds_idx)]: row_i for row_i, ds_idx in enumerate(subset_indices)}

    target_names = fold_data["target_names"]
    piv = sub_df.pivot(index="id", columns="target", values="y_pred_norm")
    eval_ids = [did for did in piv.index if did in id_to_row]
    if not eval_ids:
        return info

    rows = [id_to_row[did] for did in eval_ids]
    with torch.no_grad():
        pred_norm = head(torch.from_numpy(embeddings[rows]).float()).numpy()
    expected = piv.loc[eval_ids, target_names].to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(pred_norm - expected)))
    info["head_check_split"] = split_tag
    info["head_check_n"] = len(eval_ids)
    info["head_check_max_abs_diff"] = max_abs_diff
    if max_abs_diff > 1e-3:
        raise RuntimeError(
            f"{run_dir}/{ckpt_tag}: head(extracted_embeddings) differed from predictions.csv ({split_tag}) "
            f"by max_abs_diff={max_abs_diff:.6f}"
        )
    return info


@torch.no_grad()
def extract_one_fold(
    run_dir: Path,
    ckpt_tag: str,
    out_dir: Path,
    *,
    tag: str | None = None,
    yosys_csv: Path | None = Path(DEFAULT_YOSYS_CSV),
    limit: int | None = None,
    verify_head: bool = True,
    overwrite: bool = False,
    dry_run: bool = False,
    log_every: int = 100,
    allow_non_ignore_seen: bool = False,
) -> dict:
    """Extract pooled pre-head embeddings for one fold checkpoint and save to disk."""
    run_dir = run_dir.resolve()
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    run_cfg = json.loads(cfg_path.read_text())

    sft_ckpt_dir = run_dir / ckpt_tag
    if not sft_ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint folder: {sft_ckpt_dir}")

    fold_data = reconstruct_and_verify_fold(run_dir, run_cfg, allow_non_ignore_seen=allow_non_ignore_seen)
    fold_k = fold_data["fold"]
    resolved_tag = tag or infer_tag(run_dir.name)
    dest_dir = out_dir / f"{resolved_tag}_{ckpt_tag}" / f"fold_{fold_k}"
    npz_path = dest_dir / "embeddings.npz"
    meta_path = dest_dir / "meta.json"

    if not dry_run and not overwrite and limit is None and npz_path.is_file() and meta_path.is_file():
        print(f"[skip] {npz_path} already exists (use --overwrite to recompute)")
        return json.loads(meta_path.read_text())

    verify_head_metadata_and_predictions(run_dir, sft_ckpt_dir, ckpt_tag, fold_data, embeddings=None)
    yosys_data = load_yosys_merged(yosys_csv, fold_data["design_ids"]) if yosys_csv is not None else {}

    # Choose indices to embed (all 1,247 by default; or balanced test/val/train subset if --limit is used).
    total_n = len(fold_data["entries"])
    if limit is not None and limit < total_n:
        pools = [fold_data["test_idx"], fold_data["val_idx"], fold_data["train_idx"]]
        chosen: list[int] = []
        cursors = [0, 0, 0]
        while len(chosen) < limit:
            progressed = False
            for p_i, pool in enumerate(pools):
                if cursors[p_i] < len(pool):
                    chosen.append(int(pool[cursors[p_i]]))
                    cursors[p_i] += 1
                    progressed = True
                    if len(chosen) >= limit:
                        break
            if not progressed:
                break
        sel_idx = np.sort(np.asarray(chosen, dtype=np.int64))
    else:
        sel_idx = np.arange(total_n, dtype=np.int64)

    t0 = time.time()
    lm, diff = load_sft_backbone(run_cfg, sft_ckpt_dir)
    load_s = time.time() - t0
    print(
        f"[extract] {run_dir.name}/{ckpt_tag} | model={run_cfg['resolved_cfg']['model']['name']} | "
        f"base={run_cfg['args'].get('checkpoint') or 'pretrained'} | fold={fold_k}/{fold_data['n_folds']} | "
        f"designs={len(sel_idx)}/{total_n} | model_load={load_s:.1f}s"
    )

    emb_t0 = time.time()
    vecs_out = []
    chunk_counts = []
    token_counts = []
    try:
        for step_i, ds_idx in enumerate(sel_idx, 1):
            entry = fold_data["entries"][int(ds_idx)]
            rtl_text = (fold_data["root"] / entry["rtl"]).read_text(errors="ignore")
            v, cv, ntok = diff.embed(rtl_text)
            vecs_out.append(v.astype(np.float32, copy=False))
            chunk_counts.append(len(cv))
            token_counts.append(int(ntok.sum()))
            if log_every > 0 and (step_i % log_every == 0 or step_i == len(sel_idx)):
                dt = time.time() - emb_t0
                rate = step_i / max(dt, 1e-6)
                eta = (len(sel_idx) - step_i) / max(rate, 1e-6)
                print(
                    f"  [{resolved_tag}_{ckpt_tag} fold={fold_k}] {step_i}/{len(sel_idx)} "
                    f"({dt:.1f}s, {rate:.2f} designs/s, eta {eta:.1f}s)"
                )
        E = np.stack(vecs_out, axis=0).astype(np.float32)
    finally:
        del diff, lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    embed_s = time.time() - emb_t0
    if not np.isfinite(E).all():
        raise ValueError(f"{run_dir}/{ckpt_tag}: extracted embeddings contain NaN/Inf")

    head_info = {}
    if verify_head:
        head_info = verify_head_metadata_and_predictions(
            run_dir, sft_ckpt_dir, ckpt_tag, fold_data, embeddings=E, subset_indices=sel_idx,
        )
        if "head_check_max_abs_diff" in head_info:
            print(
                f"  [verify_head] {head_info['head_check_split']} (n={head_info['head_check_n']}): "
                f"max_abs_diff={head_info['head_check_max_abs_diff']:.2e}"
            )

    sel_ids = np.asarray([fold_data["design_ids"][int(i)] for i in sel_idx], dtype=str)
    sel_splits = fold_data["split_labels"][sel_idx]
    sel_seen = np.asarray([bool(fold_data["entries"][int(i)]["seen"]) for i in sel_idx], dtype=bool)
    sel_groups = np.asarray(
        [",".join(fold_data["entries"][int(i)].get("group", [fold_data["design_ids"][int(i)]])) for i in sel_idx],
        dtype=str,
    )
    sel_Y = fold_data["Y"][sel_idx]
    sel_Yt = fold_data["Yt"][sel_idx]

    payload = {
        "embeddings": E,
        "design_id": sel_ids,
        "split": sel_splits,
        "fold": np.int64(fold_k),
        "seen": sel_seen,
        "dedup_group": sel_groups,
        "targets": sel_Y,
        "targets_transformed": sel_Yt,
        "target_names": np.asarray(fold_data["target_names"], dtype=str),
        "target_kinds": np.asarray(fold_data["target_kinds"], dtype=str),
        "target_mean": np.asarray(fold_data["target_mean"], dtype=np.float64),
        "target_std": np.asarray(fold_data["target_std"], dtype=np.float64),
        "n_chunks": np.asarray(chunk_counts, dtype=np.int32),
        "n_code_tokens": np.asarray(token_counts, dtype=np.int32),
    }
    for k, arr in yosys_data.items():
        payload[k] = arr[sel_idx] if arr.shape[0] == total_n else arr

    ecfg = run_cfg["resolved_cfg"]["embedding"]
    rcfg = run_cfg["resolved_cfg"]["rtl"]
    meta = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "tag": resolved_tag,
        "ckpt": ckpt_tag,
        "base_checkpoint": run_cfg["args"].get("checkpoint"),
        "model": run_cfg["resolved_cfg"]["model"]["name"],
        "family": run_cfg["resolved_cfg"]["model"]["family"],
        "fold": fold_k,
        "n_folds": fold_data["n_folds"],
        "split_seed": fold_data["split_seed"],
        "ignore_seen": fold_data["ignore_seen"],
        "n_designs": int(len(sel_idx)),
        "is_partial_limit": limit is not None and limit < total_n,
        "split_counts": {sp: int((sel_splits == sp).sum()) for sp in ("train", "val", "test")},
        "embedding_dim": int(E.shape[1]),
        "dtype": str(E.dtype),
        "pooling": ecfg["pooling"],
        "layers": ecfg["layers"],
        "layer_aggregation": ecfg["layer_aggregation"],
        "raw_code": bool(ecfg.get("raw_code", False)),
        "prompt_preset": ecfg["prompt"]["preset"],
        "normalize": bool(ecfg["normalize"]),
        "normalize_chunks": bool(rcfg["normalize_chunks"]),
        "chunk_tokens": int(rcfg["chunk_tokens"]),
        "min_overlap_tokens": int(rcfg["min_overlap_tokens"]),
        "total_chunks": int(sum(chunk_counts)),
        "yosys_csv": str(yosys_csv) if yosys_csv is not None else None,
        "yosys_ok_count": int(payload["yosys_ok"].sum()) if "yosys_ok" in payload else None,
        "head_check": head_info,
        "load_seconds": round(load_s, 2),
        "embed_seconds": round(embed_s, 2),
        "total_seconds": round(time.time() - t0, 2),
    }

    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp_npz = dest_dir / "embeddings.tmp.npz"
        np.savez(tmp_npz, **payload)
        tmp_npz.replace(npz_path)
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"  [saved] {npz_path} (shape={E.shape}, total={meta['total_seconds']:.1f}s)")
    else:
        print(f"  [dry-run] skipped saving {npz_path} (shape={E.shape}, total={meta['total_seconds']:.1f}s)")

    return meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m mlops.eval.extract_sft_embeddings",
        description="Extract pooled pre-head embeddings from trained PPA SFT LoRA checkpoints.",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="One or more SFT run directories (e.g. runs/ppa_sft_qwen_3st_r16_fold0 ...)",
    )
    ap.add_argument(
        "--ckpt",
        choices=("best", "final", "both"),
        default="best",
        help="Which fold checkpoint to extract from (default: best)",
    )
    ap.add_argument(
        "--tag",
        default=None,
        help="Optional output tag override (default: inferred from run directory name, e.g. qwen_3st_r16)",
    )
    ap.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output root directory (default: {DEFAULT_OUT_DIR})",
    )
    ap.add_argument(
        "--yosys-csv",
        default=DEFAULT_YOSYS_CSV,
        help="Path to yosys_features_2004.csv to merge by design_id (pass 'none' to skip)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional design cap for quick sanity tests")
    ap.add_argument("--no-verify-head", action="store_true", help="Skip comparing head(emb) against predictions.csv")
    ap.add_argument("--overwrite", action="store_true", help="Re-extract even if embeddings.npz already exists")
    ap.add_argument("--dry-run", action="store_true", help="Run extraction + checks without writing files")
    ap.add_argument("--log-every", type=int, default=100, help="Progress log interval in designs")
    ap.add_argument("--allow-non-ignore-seen", action="store_true", help="Allow runs where ignore_seen=False")
    return ap


def main(argv: list[str] | None = None) -> list[dict]:
    args = build_parser().parse_args(argv)
    ckpts = ("best", "final") if args.ckpt == "both" else (args.ckpt,)
    yosys_csv = None if (args.yosys_csv or "").lower() in ("", "none") else Path(args.yosys_csv)
    out_dir = Path(args.out_dir)

    if args.tag is not None:
        inferred = {infer_tag(Path(r).name) for r in args.runs}
        if len(inferred) > 1:
            raise SystemExit(
                f"--tag {args.tag!r} was passed with multiple distinct run families {sorted(inferred)}; "
                "omit --tag to auto-infer per family or run each family separately."
            )

    summaries = []
    for run_str in args.runs:
        run_dir = Path(run_str)
        for ckpt_tag in ckpts:
            meta = extract_one_fold(
                run_dir,
                ckpt_tag,
                out_dir,
                tag=args.tag,
                yosys_csv=yosys_csv,
                limit=args.limit,
                verify_head=not args.no_verify_head,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                log_every=args.log_every,
                allow_non_ignore_seen=args.allow_non_ignore_seen,
            )
            summaries.append(meta)
    return summaries


if __name__ == "__main__":
    main()
