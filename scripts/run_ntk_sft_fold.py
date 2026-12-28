"""Compute single-fold eNTK (LoRA + probe) kernels and per-target KRR readout for one post-SFT checkpoint.

Designed specifically for leak-free ``pre-SFT -> post-SFT`` kernel shift analysis without running
4 leaked/redundant folds per SFT checkpoint (~5x faster than full 5-fold ``ppa_kernel.pipeline``):

- Loads the EXACT post-SFT backbone via ``mlops.eval.extract_sft_embeddings.load_sft_backbone``:
  - for ``Pre`` runs: base pretrained weights + unmerged r=16 SFT adapter (``default``);
  - for ``3-St`` runs: base weights with the 3-stage curriculum r=32 adapter **merged** first,
    then the unmerged r=16 SFT adapter (``default``) stacked on top.
- Verifies that ``splits.json['test']`` matches the exact ``ppa_kernel`` fold ``val`` MD5 hash
  and that ``ppa_head.pt`` target metadata matches.
- Computes:
  1. ``embeddings`` (all 1,247 designs, no-grad),
  2. ``probe`` (ridge probe with ``probe.lambda=1000.0`` on fold ``f`` train split only),
  3. ``grads`` (resumable shards for **fold ``f`` only**, attaching ``ntk`` LoRA on top of SFT),
  4. ``kernels`` (``lora.npy``, ``lora_blocknorm.npy``, ``probe.npy``, ``diag*.npy`` for fold ``f``),
  5. per-target KRR evaluation (``probe``, ``probe_ntk``, ``lora_ntk``, ``entk``) with
     ``center_kernel=True`` and LOO-tuned ``lambda_rel`` over ``--lambda-grid``.
- Deletes temp gradient shards once ``kernels/done.json`` is written (unless ``--keep-features``).

Usage (dry-run check on CPU):
    .venv/bin/python scripts/run_ntk_sft_fold.py \\
        --sft-run runs/ppa_sft_qwen_3st_r16_fold0 --dry-run

Usage (real GPU run for one fold):
    .venv/bin/python scripts/run_ntk_sft_fold.py \\
        --sft-run runs/ppa_sft_qwen_3st_r16_fold0 --ckpt best
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlops.eval.extract_sft_embeddings import load_sft_backbone  # noqa: E402
from ppa_kernel.inputs import targets as T  # noqa: E402
from ppa_kernel.inputs.config import DEFAULT_KERNEL_CONFIG, read_kernel_config  # noqa: E402
from ppa_kernel.inputs.dataset import CircuitNetData  # noqa: E402
from ppa_kernel.inputs.targets import prepare_targets  # noqa: E402
from ppa_kernel.kernels import FoldKernels, KernelSettings, RowStore, device_of, lora_kernels, probe_kernel  # noqa: E402
from ppa_kernel.kernels.variants import VARIANTS  # noqa: E402
from ppa_kernel.gradients.linear_probe import LinearProbe, fit_probe  # noqa: E402
from ppa_kernel.regression.metrics import all_metrics  # noqa: E402
from ppa_kernel.run.evaluate_per_target import (  # noqa: E402
    _relative_norm,
    krr_residual_target,
    parse_lambda_grid,
    target_kernel_blocks,
)
from ppa_kernel.run.folds import make_folds  # noqa: E402
from ppa_kernel.run.stages import Embeddings, FoldProbe, STAGE_VERSIONS, ids_key, targets_spec  # noqa: E402
from ppa_kernel.run.store import ShardManifest, folder_lock, save_json, save_npy, save_npz  # noqa: E402

DEFAULT_LAMBDA_GRID = "1e-4,1e-3,1e-2,0.1,1,10,100,1000,10000"


def _log(msg: str) -> None:
    print(f"[ntk_sft_fold] {msg}", flush=True)


def _model_short_tag(model_name: str) -> str:
    low = model_name.lower()
    if "qwen" in low:
        return "qwen"
    if "dream" in low:
        return "dream"
    if "diffucoder" in low:
        return "diffucoder"
    raise ValueError(f"Unrecognized model name: {model_name!r}")


def _stage_tag(args_d: dict) -> str:
    raw_ckpt = args_d.get("checkpoint")
    is_pre = bool(args_d.get("pretrained", False)) or (raw_ckpt or "").lower() in ("", "none", "base")
    return "pre" if is_pre else "3st"


def _build_kernel_cfg(args_d: dict, pooling: list[str], probe_lambda: float) -> dict:
    overrides = [
        "base.config=default.json",
        f"dataset.data_dir={args_d['data_dir']}",
        f"dataset.leakage_dir={args_d['leakage_dir']}",
        f"dataset.ignore_seen={'true' if bool(args_d.get('ignore_seen', True)) else 'false'}",
        f"dataset.dedup={float(args_d.get('dedup', 0.8))}",
        f"dataset.dedup_keep={args_d.get('dedup_keep', 'structure')}",
        f"dataset.leakage_threshold={float(args_d.get('leakage_threshold', 0.8))}",
        f"embedding.pooling={json.dumps(pooling)}",
        f"probe.lambda={float(probe_lambda)}",
        f"validation.folds={int(args_d.get('folds', 5))}",
        f"validation.seed={int(args_d.get('split_seed', 0))}",
    ]
    return read_kernel_config(DEFAULT_KERNEL_CONFIG, overrides)


def _verify_sft_artifacts(sft_run: Path, ckpt_tag: str, run_cfg: dict, targets_obj, fold, ids: list[str]) -> dict:
    sft_ckpt_dir = sft_run / ckpt_tag
    for fname in ("adapter_config.json", "adapter_model.safetensors", "ppa_head.pt"):
        p = sft_ckpt_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing required checkpoint file: {p}")

    splits_path = sft_run / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits.json: {splits_path}")
    saved_splits = json.loads(splits_path.read_text())

    fold_val_ids = [ids[i] for i in fold.val]
    fold_val_md5 = ids_key(fold_val_ids)
    sft_test_md5 = ids_key(saved_splits["test"])
    if fold_val_md5 != sft_test_md5:
        raise RuntimeError(
            f"{sft_run}: fold {fold.index} val hash ({fold_val_md5}) != "
            f"splits.json['test'] hash ({sft_test_md5})"
        )

    head_ckpt = torch.load(sft_ckpt_dir / "ppa_head.pt", map_location="cpu", weights_only=False)
    if list(head_ckpt["target_names"]) != list(targets_obj.names):
        raise RuntimeError(f"{sft_ckpt_dir}/ppa_head.pt: target_names mismatch")
    if list(head_ckpt["target_kinds"]) != list(targets_obj.kinds):
        raise RuntimeError(f"{sft_ckpt_dir}/ppa_head.pt: target_kinds mismatch")

    adapter_cfg = json.loads((sft_ckpt_dir / "adapter_config.json").read_text())
    args_d = run_cfg["args"]
    raw_base_ckpt = args_d.get("checkpoint")
    is_pre = bool(args_d.get("pretrained", False)) or (raw_base_ckpt or "").lower() in ("", "none", "base")
    if not is_pre:
        base_path = Path(raw_base_ckpt)
        if not base_path.is_absolute():
            base_path = ROOT / base_path
        if not (base_path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing curriculum base checkpoint: {base_path}/adapter_config.json")
        base_ckpt_str = str(base_path)
    else:
        base_ckpt_str = None

    return {
        "sft_ckpt_dir": str(sft_ckpt_dir),
        "base_checkpoint": base_ckpt_str,
        "folds_val_md5": fold_val_md5,
        "n_train": int(len(fold.train)),
        "n_val": int(len(fold.val)),
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "target_modules": adapter_cfg.get("target_modules"),
    }


def _make_embeddings(cfg: dict, data: CircuitNetData, ids: list[str], emb_dir: Path, lm_holder: list, loader_fn,
                     limit_n: int | None = None) -> Embeddings:
    npz_path = emb_dir / "embeddings.npz"
    done_path = emb_dir / "done.json"
    if done_path.is_file() and npz_path.is_file():
        z = np.load(npz_path)
        if list(z["ids"]) != ids:
            raise RuntimeError(f"{npz_path}: cached ids mismatch")
        _log(f"reuse embeddings -> {emb_dir}")
        return Embeddings(list(z["ids"]), z["E"], z["chunk_vecs"], z["owner"], z["ntok"])

    from ppa_kernel.gradients.diff_embed import DiffEmbedder

    lm = lm_holder[0] if lm_holder else loader_fn()
    if not lm_holder:
        lm_holder.append(lm)
    diff = DiffEmbedder(cfg, lm)
    E, vecs, owner, ntok = [], [], [], []
    t0 = time.time()
    n_total = len(data.entries)
    for i, e in enumerate(data.entries):
        v, cv, nt = diff.embed(data.text(e))
        E.append(v)
        vecs.append(cv)
        owner += [i] * len(cv)
        ntok.append(nt)
        if (i + 1) % 100 == 0 or (i + 1) == n_total:
            _log(f"embeddings {i + 1}/{n_total} ({time.time() - t0:.1f} s)")
    save_npz(
        npz_path,
        ids=np.array(ids),
        E=np.stack(E),
        chunk_vecs=np.concatenate(vecs),
        owner=np.array(owner),
        ntok=np.concatenate(ntok),
    )
    save_json(done_path, {"n": n_total, "seconds": round(time.time() - t0, 2), "limit_n": limit_n})
    _log(f"saved embeddings -> {emb_dir}")
    z = np.load(npz_path)
    return Embeddings(list(z["ids"]), z["E"], z["chunk_vecs"], z["owner"], z["ntok"])


def _make_probe(emb: Embeddings, targets_obj, fold, probe_lambda: float, probe_dir: Path) -> FoldProbe:
    npz_path = probe_dir / "probe.npz"
    done_path = probe_dir / "done.json"
    if done_path.is_file() and npz_path.is_file():
        z = np.load(npz_path)
        _log(f"reuse probe -> {probe_dir}")
        return FoldProbe(LinearProbe.from_state(z), z["y_mean"], z["y_sd"])

    Yt = targets_obj.Yt[fold.train]
    mean, sd = Yt.mean(0), Yt.std(0)
    sd[sd == 0] = 1.0
    probe = fit_probe(emb.E[fold.train], (Yt - mean) / sd, float(probe_lambda))
    save_npz(npz_path, y_mean=mean, y_sd=sd, **probe.state())
    save_json(done_path, {"fold": fold.index, "lambda": float(probe_lambda), "n_train": int(len(fold.train))})
    _log(f"saved probe (fold={fold.index}, lambda={probe_lambda}) -> {probe_dir}")
    return FoldProbe(probe, mean, sd)


def _compute_grads_single_fold(
    kcfg: dict,
    cfg: dict,
    data: CircuitNetData,
    ids: list[str],
    emb: Embeddings,
    fold_probe: FoldProbe,
    fold_idx: int,
    grads_dir: Path,
    lm_holder: list,
    loader_fn,
) -> dict:
    from ppa_kernel.gradients.raw_grad import RawGrad

    done_path = grads_dir / "done.json"
    if done_path.is_file():
        info = json.loads(done_path.read_text())
        if not info.get("features_deleted"):
            _log(f"reuse grads -> {grads_dir}")
            return info
        _log("previous grad shards were deleted; recomputing grads")
        done_path.unlink(missing_ok=True)

    lm = lm_holder[0] if lm_holder else loader_fn()
    if not lm_holder:
        lm_holder.append(lm)

    n = kcfg["ntk"]
    rg = RawGrad(kcfg, cfg, lm)
    layout = rg.layout
    save_json(grads_dir / "layout.json", layout.to_json())

    n_designs = len(data.entries)
    size = int(n["shard_designs"])
    shards = [list(range(s, min(s + size, n_designs))) for s in range(0, n_designs, size)]
    n_chunks = len(emb.ntok)
    _log(
        f"grads (single fold={fold_idx}): {n_designs} designs x 1 fold x {len(fold_probe.y_mean)} targets "
        f"x {len(n['lora_seeds'])} seeds | {n_chunks} chunks | {len(shards)} shards (size={size})"
    )

    t0 = time.time()
    done_designs = 0
    total_designs = n_designs * len(n["lora_seeds"])
    nonzero = np.zeros(len(layout.names), dtype=bool)
    for seed in n["lora_seeds"]:
        rg.set_seed(seed)
        manifest = ShardManifest(grads_dir / f"seed_{seed}")
        done = manifest.done()
        for j, designs in enumerate(shards):
            if j in done:
                done_designs += len(designs)
                continue
            shard_folder = manifest.folder / f"shard_{j:05d}"
            rows = []
            nz = np.zeros(len(layout.names), dtype=bool)
            for i in designs:
                chunks = rg.diff.chunks(data.text(data.entries[i]))
                vecs, ntok = emb.chunks_of(i)
                if len(chunks) != len(vecs):
                    raise RuntimeError(f"{ids[i]}: {len(chunks)} chunks now, {len(vecs)} in embeddings")
                per_out = rg.design_features(chunks, vecs, ntok, [fold_probe.probe])[0]
                for pieces in per_out:
                    rows.append(layout.row(pieces))
                    nz |= np.array([bool(p.any()) for p in pieces])
            for q, key in enumerate(layout.files):
                save_npy(shard_folder / f"{key}{fold_idx}.npy", np.stack([r[q] for r in rows]))
            manifest.add(j, designs=[ids[i] for i in designs], nonzero=np.flatnonzero(nz).tolist())
            done_designs += len(designs)
            dt = time.time() - t0
            rem = (total_designs - done_designs) * (dt / max(done_designs, 1)) if done_designs > 0 else 0.0
            _log(
                f"grads seed {seed} fold {fold_idx}: {done_designs}/{total_designs} designs "
                f"({dt:.0f} s elapsed, ~{rem:.0f} s left)"
            )
        for entry in manifest.entries():
            nonzero[entry["nonzero"]] = True

    dead = [layout.names[m] for m in np.flatnonzero(~nonzero)]
    if dead:
        raise RuntimeError(f"{len(dead)} LoRA pieces have zero features for every design (e.g. {dead[:3]})")

    info = {
        "layout": layout.to_json(),
        "n_shards": len(shards),
        "fold": fold_idx,
        "seconds": round(time.time() - t0, 2),
        "features_deleted": False,
    }
    save_json(done_path, info)
    return info


def _compute_kernels_single_fold(
    kcfg: dict,
    emb: Embeddings,
    fold_probe: FoldProbe,
    fold,
    grads_dir: Path,
    grads_info: dict,
    kernels_dir: Path,
    *,
    n_designs: int,
    d: int,
    keep_features: bool,
) -> FoldKernels:
    from ppa_kernel.features.layout import PieceLayout

    done_path = kernels_dir / "done.json"
    if done_path.is_file() and (kernels_dir / "lora.npy").is_file() and (kernels_dir / "probe.npy").is_file():
        _log(f"reuse kernels -> {kernels_dir}")
        return FoldKernels.load(kernels_dir)

    t0 = time.time()
    n, kc = kcfg["ntk"], kcfg["kernel"]
    layout = PieceLayout.from_json(grads_info["layout"])
    acc = None
    for seed in n["lora_seeds"]:
        folder = grads_dir / f"seed_{seed}"
        rows = RowStore.open(sorted(p for p in folder.glob("shard_*") if p.is_dir()), fold.index, layout.ternary)
        if rows.n_rows != n_designs * d:
            raise RuntimeError(f"{folder}: {rows.n_rows} rows, expected {n_designs * d}")
        part = lora_kernels(
            rows, layout, fold.columns, device_of(kc["device"]), kc["tile_columns"],
            kc["save_blocks"], fold.train_rows,
        )
        acc = part if acc is None else {key: acc[key] + part[key] for key in acc}
    S = len(n["lora_seeds"])
    Kp, dp = probe_kernel(fold_probe.z(emb.E), d, n["transform"], n["keep"], fold.columns)
    for key, val in acc.items():
        save_npy(kernels_dir / f"{key}.npy", (val / S).astype(np.float32 if key.startswith("block_") else np.float64))
    save_npy(kernels_dir / "probe.npy", Kp)
    save_npy(kernels_dir / "diag_probe.npy", dp)
    save_json(
        done_path,
        {
            "stage": "kernels",
            "fold": fold.index,
            "seconds": round(time.time() - t0, 2),
            "spec": {
                "fold": fold.index,
                "blocknorm": "train_rows",
                "save_blocks": kc["save_blocks"],
                "probe_lambda": float(kcfg["probe"]["lambda"]),
                "transform": n["transform"],
                "keep": n["keep"],
                "lora_r": n["lora_r"],
                "lora_alpha": n["lora_alpha"],
                "lora_seeds": n["lora_seeds"],
            },
        },
    )
    _log(f"saved kernels (fold={fold.index}) -> {kernels_dir} ({time.time() - t0:.1f} s)")

    if not keep_features:
        for seed in n["lora_seeds"]:
            for shard in (grads_dir / f"seed_{seed}").glob("shard_*"):
                shutil.rmtree(shard)
        grads_info = {**grads_info, "features_deleted": True}
        save_json(grads_dir / "done.json", grads_info)
        _log("deleted temporary gradient feature shards (--keep-features not set)")

    return FoldKernels.load(kernels_dir)


def _evaluate_single_fold(
    kcfg: dict,
    ids: list[str],
    targets_obj,
    emb: Embeddings,
    fold_probe: FoldProbe,
    K: FoldKernels,
    fold,
    lambda_grid: tuple[float, ...],
    out_dir: Path,
) -> dict:
    names, eps = targets_obj.names, kcfg["metrics"]["mape_eps"]
    Y, Yt, kinds, d = targets_obj.Y, targets_obj.Yt, targets_obj.kinds, len(names)
    settings = KernelSettings.from_config(kcfg, d)
    val = fold.val
    f0 = fold_probe.probe.numpy_outputs(emb.E)
    resid = fold_probe.standardize(Yt) - f0

    fold_entry = {
        "fold": fold.index,
        "n_train": int(len(fold.train)),
        "n_val": int(len(val)),
        "val_ids": [ids[i] for i in val],
        "variants": {},
    }
    pred_rows = []
    for v in VARIANTS:
        pred = f0[val].copy()
        v_info: dict = {}
        if v == "probe":
            v_info["lambda"] = None
        else:
            lams, lam_rels, op_norms, corr_norms = {}, {}, {}, {}
            for j, name in enumerate(names):
                blocks = target_kernel_blocks(K, v, settings, fold, j)
                r_j, lam_j, norm_j, rel_j = krr_residual_target(
                    blocks,
                    resid[fold.train, j],
                    len(val),
                    kcfg["krr"],
                    tune_lambda=True,
                    lambda_grid=lambda_grid,
                    center=True,
                )
                pred[:, j] += r_j
                lams[name] = lam_j
                lam_rels[name] = rel_j
                op_norms[name] = norm_j
                corr_norms[name] = _relative_norm(r_j, f0[val, j])
            v_info["lambda"] = lams
            v_info["lambda_rel"] = lam_rels
            v_info["op_norm"] = op_norms
            v_info["correction_rel_norm"] = corr_norms

        Pt = fold_probe.unstandardize(pred)
        P = T.inverse(Pt, kinds)
        v_info["metrics"] = {
            name: all_metrics(Y[val, j], P[:, j], Yt[val, j], Pt[:, j], eps)
            for j, name in enumerate(names)
        }
        fold_entry["variants"][v] = v_info

        for row_i, ds_i in enumerate(val):
            for j, name in enumerate(names):
                pred_rows.append(
                    (
                        v,
                        fold.index,
                        ids[ds_i],
                        name,
                        float(Y[ds_i, j]),
                        float(Yt[ds_i, j]),
                        float(P[row_i, j]),
                        float(Pt[row_i, j]),
                    )
                )

    pred_csv = out_dir / "predictions.csv"
    tmp_csv = pred_csv.with_name(pred_csv.name + ".tmp")
    with open(tmp_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "fold", "id", "target", "true", "true_t", "pred", "pred_t"])
        w.writerows(pred_rows)
    tmp_csv.replace(pred_csv)
    return fold_entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-run", type=Path, required=True, help="Path to runs/ppa_sft_*_fold<k>")
    ap.add_argument("--ckpt", choices=("best", "final"), default="best", help="SFT checkpoint subdir (default: best)")
    ap.add_argument("--out-root", type=Path, default=Path("embeddings/ppa_kernel_sft"))
    ap.add_argument("--probe-lambda", type=float, default=1000.0)
    ap.add_argument("--lambda-grid", type=str, default=DEFAULT_LAMBDA_GRID)
    ap.add_argument("--keep-features", action="store_true", help="Keep raw gradient shards after kernels are saved")
    ap.add_argument("--force", action="store_true", help="Recompute even if fold done.json exists")
    ap.add_argument("--dry-run", action="store_true", help="Verify config/splits/paths only (no GPU)")
    args = ap.parse_args(argv)

    sft_run = args.sft_run.resolve()
    cfg_path = sft_run / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {sft_run}")
    run_cfg = json.loads(cfg_path.read_text())
    args_d = run_cfg["args"]
    resolved_cfg = copy.deepcopy(run_cfg["resolved_cfg"])

    model_name = resolved_cfg["model"]["name"]
    m_tag = _model_short_tag(model_name)
    s_tag = _stage_tag(args_d)
    pooling = list(resolved_cfg["embedding"]["pooling"])
    pool_tag = "_".join(pooling)
    fold_idx = int(args_d["fold"])
    lambda_grid = parse_lambda_grid(args.lambda_grid)

    kcfg = _build_kernel_cfg(args_d, pooling, args.probe_lambda)
    data = CircuitNetData(kcfg, resolved_cfg)
    targets_obj = prepare_targets(kcfg["targets"], data, _log)
    ids = data.ids
    folds = make_folds(data, kcfg, len(targets_obj.names))
    if not (0 <= fold_idx < len(folds)):
        raise ValueError(f"Invalid fold index {fold_idx} for {len(folds)} folds")
    fold = folds[fold_idx]

    verify_info = _verify_sft_artifacts(sft_run, args.ckpt, run_cfg, targets_obj, fold, ids)
    out_dir = args.out_root / f"{m_tag}_{s_tag}_{pool_tag}" / f"fold_{fold_idx}"
    if args.ckpt != "best":
        out_dir = out_dir.with_name(f"fold_{fold_idx}_{args.ckpt}")

    spec = {
        "sft_run": str(sft_run),
        "sft_run_name": sft_run.name,
        "ckpt": args.ckpt,
        "model_tag": m_tag,
        "model_name": model_name,
        "stage_tag": s_tag,
        "pooling": pooling,
        "fold": fold_idx,
        "base_checkpoint": verify_info["base_checkpoint"],
        "folds_val_md5": verify_info["folds_val_md5"],
        "probe_lambda": float(args.probe_lambda),
        "lambda_grid": list(lambda_grid),
        "center_kernel": True,
        "per_target": True,
        "tune_lambda": True,
        "targets": targets_spec(type("R", (), {"targets": targets_obj, "k": kcfg})()),
        "ntk": kcfg["ntk"],
        "kernel": {k: kcfg["kernel"][k] for k in ("layer_weighting", "save_blocks")},
        "krr": kcfg["krr"],
        "stage_versions": STAGE_VERSIONS,
    }

    _log(
        f"model={model_name} ({s_tag}) | pooling={pooling} | fold={fold_idx} "
        f"(n_train={verify_info['n_train']}, n_val={verify_info['n_val']}, md5={verify_info['folds_val_md5'][:12]})"
    )
    _log(f"base_ckpt={verify_info['base_checkpoint'] or 'pretrained'} | sft_ckpt={verify_info['sft_ckpt_dir']}")
    _log(f"out_dir={out_dir} | probe.lambda={args.probe_lambda} | lora_r={verify_info['lora_r']} alpha={verify_info['lora_alpha']}")

    done_path = out_dir / "done.json"
    if done_path.is_file() and (out_dir / "results.json").is_file() and (out_dir / "kernels" / "lora.npy").is_file() and not args.force:
        existing = json.loads(done_path.read_text())
        if existing.get("spec") == json.loads(json.dumps(spec, default=str)):
            _log(f"[skip] already complete with matching spec: {out_dir}")
            return 0
        raise RuntimeError(f"{out_dir}/done.json exists with a DIFFERENT spec; remove or pass --force")

    if args.dry_run:
        _log("[dry-run] OK — all checks passed, GPU model NOT loaded.")
        return 0

    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with folder_lock(out_dir):
        lm_holder: list = []

        def _load():
            t_load = time.time()
            _log(f"loading SFT backbone (base={verify_info['base_checkpoint'] or 'pretrained'} + {args.ckpt})")
            lm, _ = load_sft_backbone(run_cfg, Path(verify_info["sft_ckpt_dir"]))
            _log(f"loaded model in {time.time() - t_load:.1f} s")
            return lm

        try:
            emb = _make_embeddings(resolved_cfg, data, ids, out_dir / "embeddings", lm_holder, _load)
            fold_probe = _make_probe(emb, targets_obj, fold, args.probe_lambda, out_dir / "probe")
            grads_info = _compute_grads_single_fold(
                kcfg, resolved_cfg, data, ids, emb, fold_probe, fold_idx,
                out_dir / "grads", lm_holder, _load,
            )
            K = _compute_kernels_single_fold(
                kcfg, emb, fold_probe, fold, out_dir / "grads", grads_info, out_dir / "kernels",
                n_designs=len(ids), d=len(targets_obj.names), keep_features=args.keep_features,
            )
        finally:
            if lm_holder:
                del lm_holder[:]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fold_entry = _evaluate_single_fold(
            kcfg, ids, targets_obj, emb, fold_probe, K, fold, lambda_grid, out_dir,
        )
        res_payload = {
            "spec": spec,
            "fold_result": fold_entry,
            "verify_info": verify_info,
            "total_seconds": round(time.time() - t_all, 2),
        }
        save_json(out_dir / "results.json", res_payload)
        save_json(done_path, {"spec": spec, "total_seconds": res_payload["total_seconds"]})

    # Log compact per-fold summary
    _log(f"=== DONE {m_tag}_{s_tag}_{pool_tag} fold={fold_idx} ({res_payload['total_seconds']:.1f} s) ===")
    for v in VARIANTS:
        vals = [fold_entry["variants"][v]["metrics"][t]["r2_t"] for t in targets_obj.names]
        rhos = [fold_entry["variants"][v]["metrics"][t]["spearman"] for t in targets_obj.names]
        _log(
            f"  {v:10s} | R2_t macro={np.mean(vals):.4f} "
            f"[{', '.join(f'{t}={x:.4f}' for t, x in zip(targets_obj.names, vals))}] | "
            f"rho macro={np.mean(rhos):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
