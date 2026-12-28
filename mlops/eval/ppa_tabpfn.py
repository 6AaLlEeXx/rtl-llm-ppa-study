"""Evaluate TabPFNRegressor on CircuitNet 3.0 embeddings (frozen or SFT per-fold) and Yosys features.

Supports three feature modes with strict per-fold isolation (zero leakage):
  - ``emb_only``: frozen or per-fold SFT embeddings (with train-fold scaling + optional PCA/SVD).
  - ``yosys_only``: 7 numeric Yosys features + ``yosys_ok`` indicator, with train-fold median imputation
    for failed/timed-out designs and train-fold StandardScaler.
  - ``emb_plus_yosys``: concatenation of train-fold transformed embeddings and Yosys features.

For SFT per-fold directories (``embeddings_sft/<tag>_<ckpt>/fold_<k>/embeddings.npz``), each fold k
uses strictly ``split == "train"`` for fitting scalers/imputers/reducers/TabPFN and ``split == "test"``
for out-of-fold prediction (excluding ``val`` to prevent early-stopping leakage). Across all 5 folds,
pooled predictions cover all 1,247 deduplicated CircuitNet designs for direct 1-to-1 comparison with
pure SFT (``mlops.training.ppa_sft``).

Examples::

    # Quick baseline: 5-fold Yosys-only on SFT train/test splits (CPU or CUDA)
    python -m mlops.eval.ppa_tabpfn --feature-modes yosys_only --device cpu

    # Compare emb_only, yosys_only, emb_plus_yosys on SFT Qwen 3-stage best checkpoints
    python -m mlops.eval.ppa_tabpfn \\
        --models qwen_3st_r16_best=embeddings_sft/qwen_3st_r16_best \\
        --feature-modes emb_only yosys_only emb_plus_yosys \\
        --target-space transformed
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

from config import load_config
from mlops.training.ppa_sft import make_leak_free_splits
from ppa_kernel.inputs.config import read_kernel_config
from ppa_kernel.inputs.dataset import CircuitNetData
from ppa_kernel.inputs.targets import FORWARD, INVERSE, prepare_targets
from ppa_kernel.regression.metrics import METRICS, all_metrics

DEFAULT_DATA_DIR = "data/circuitNetv3"
DEFAULT_LEAKAGE_DIR = os.environ.get("LEAKAGE_DIR", "embeddings/leakage/circuitNetv3__default")
DEFAULT_KERNEL_CONFIG = "ppa_kernel/configs/default.json"
DEFAULT_YOSYS_CSV = "data/yosys_features_2004.csv"
DEFAULT_OUT_DIR = "embeddings/ppa_tabpfn"

YOSYS_FEATURE_COLS = [
    "clock_constraint",
    "num_wires",
    "num_wire_bits",
    "num_cells",
    "num_dff",
    "num_comb_cells",
    "abc_logic_depth",
]
FEATURE_MODES = ("emb_only", "yosys_only", "emb_plus_yosys")

DEFAULT_MODELS = {
    "dream_pretrained": "embeddings/ppa_kernel/Dream-Coder-v0-Base-7B-pretrained/cache/embeddings/61aaf04d086a01cb",
    "qwen_pretrained": "embeddings/ppa_kernel/Qwen2.5-Coder-7B-pretrained/cache/embeddings/a926d10d3db08ae5",
    "dream_3st_1ep": "embeddings/ppa_kernel/curriculum_3st_1ep_dream/cache/embeddings/dbd12a0a7aa6120f",
    "qwen_3st_1ep": "embeddings/ppa_kernel/curriculum_3st_1ep_qwen/cache/embeddings/8880a238d2bed37c",
}


@dataclass
class FoldSpec:
    """Per-fold isolated inputs and train/test (plus optional val) indices."""
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: np.ndarray | None = None
    E: np.ndarray | None = None
    yosys_num: np.ndarray | None = None
    yosys_ok: np.ndarray | None = None


def parse_models_arg(raw_items: list[str] | None) -> dict[str, Path]:
    """Parse ``--models`` items (preset keys from ``DEFAULT_MODELS``, ``label=path``, or SFT dir paths)."""
    if not raw_items:
        return {k: Path(v) for k, v in DEFAULT_MODELS.items()}
    out: dict[str, Path] = {}
    for item in raw_items:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                label, path_str = part.split("=", 1)
                label, path_str = label.strip(), path_str.strip()
                if not label or not path_str:
                    raise ValueError(f"Invalid --models entry {part!r}; expected label=path")
                out[label] = Path(path_str)
            elif part in DEFAULT_MODELS:
                out[part] = Path(DEFAULT_MODELS[part])
            elif Path(part).exists():
                p = Path(part)
                out[p.name] = p
            else:
                raise ValueError(
                    f"Unknown model key or missing path {part!r}; choose from {list(DEFAULT_MODELS)} or pass label=path"
                )
    if not out:
        raise ValueError("No models selected")
    return out


def parse_feature_modes(raw_items: list[str] | None) -> tuple[str, ...]:
    """Parse ``--feature-modes`` into an ordered, deduplicated tuple of valid feature modes."""
    if not raw_items:
        return ("emb_only",)
    modes: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if part == "all":
                for m in FEATURE_MODES:
                    if m not in modes:
                        modes.append(m)
            elif part in FEATURE_MODES:
                if part not in modes:
                    modes.append(part)
            else:
                raise ValueError(f"Unknown feature mode {part!r}; choose from {list(FEATURE_MODES)} or 'all'")
    if not modes:
        raise ValueError("No feature modes selected")
    return tuple(modes)


def resolve_spaces(target_space: str) -> tuple[str, ...]:
    """Resolve ``--target-space`` into ordered evaluation spaces."""
    if target_space == "both":
        return ("transformed", "raw")
    if target_space in ("transformed", "raw"):
        return (target_space,)
    raise ValueError(f"Unknown --target-space {target_space!r}; choose transformed, raw, or both")


def is_sft_fold_dir(path: Path) -> bool:
    """Return True if ``path`` is a per-fold SFT embedding directory (contains ``fold_*/embeddings.npz``)."""
    return path.is_dir() and any(path.glob("fold_*/embeddings.npz"))


def load_cached_embeddings(folder_or_file: Path, expected_ids: list[str]) -> np.ndarray:
    """Load cached frozen ``embeddings.npz`` and verify design ID ordering matches ``CircuitNetData``."""
    npz_path = folder_or_file / "embeddings.npz" if folder_or_file.is_dir() else folder_or_file
    if not npz_path.is_file():
        raise FileNotFoundError(f"Cached embeddings not found: {npz_path}")
    z = np.load(npz_path)
    id_key = "ids" if "ids" in z else "design_id"
    emb_key = "E" if "E" in z else "embeddings"
    ids = [str(x) for x in z[id_key]]
    if ids != expected_ids:
        raise RuntimeError(f"{npz_path}: cached design IDs differ from CircuitNetData order (got {len(ids)} vs {len(expected_ids)})")
    E = np.asarray(z[emb_key], dtype=np.float64)
    if not np.isfinite(E).all():
        raise ValueError(f"{npz_path}: embeddings contain NaN/Inf")
    return E


def load_yosys_features(yosys_csv: Path, expected_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load Yosys structural features aligned 1-to-1 to ``expected_ids``."""
    if not yosys_csv.is_file():
        raise FileNotFoundError(f"Yosys features CSV not found: {yosys_csv}")
    df = pd.read_csv(yosys_csv)
    required = {"design_id", "status", *YOSYS_FEATURE_COLS}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"{yosys_csv}: missing required columns {sorted(missing_cols)}")
    if df["design_id"].astype(str).duplicated().any():
        raise ValueError(f"{yosys_csv}: duplicate design_id rows found")

    aligned = df.set_index(df["design_id"].astype(str)).reindex(expected_ids)
    missing_ids = [did for did, is_na in zip(expected_ids, aligned["status"].isna()) if is_na]
    if missing_ids:
        raise RuntimeError(f"{yosys_csv}: {len(missing_ids)} design_ids missing (first 5: {missing_ids[:5]})")

    feats = aligned[YOSYS_FEATURE_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(feats).all():
        raise ValueError(f"{yosys_csv}: aligned Yosys numeric features contain NaN/Inf")
    yosys_ok = (aligned["status"].astype(str).to_numpy() == "ok").astype(bool)
    return feats, yosys_ok


def load_sft_fold_specs(
    sft_dir: Path,
    data: CircuitNetData,
    targets,
    n_folds: int,
    seed: int,
    yosys_fallback: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[FoldSpec]:
    """Load and verify per-fold SFT embeddings + splits + Yosys features with zero cross-fold leakage."""
    fold_specs: list[FoldSpec] = []
    seen_test_indices: list[int] = []

    for k in range(n_folds):
        npz_path = sft_dir / f"fold_{k}" / "embeddings.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing SFT fold embeddings: {npz_path}")
        z = np.load(npz_path)

        ids = [str(x) for x in z["design_id"]]
        if ids != data.ids:
            raise RuntimeError(f"{npz_path}: design_id ordering differs from CircuitNetData")
        if "fold" in z and int(z["fold"]) != k:
            raise RuntimeError(f"{npz_path}: fold={int(z['fold'])} != expected {k}")
        if list(z["target_names"]) != targets.names:
            raise RuntimeError(f"{npz_path}: target_names {list(z['target_names'])} != {targets.names}")
        if not np.allclose(z["targets"], targets.Y, rtol=1e-6, atol=1e-8):
            raise RuntimeError(f"{npz_path}: targets differ from CircuitNetData")
        if not np.allclose(z["targets_transformed"], targets.Yt, rtol=1e-6, atol=1e-8):
            raise RuntimeError(f"{npz_path}: targets_transformed differ from prepare_targets")

        split_arr = np.asarray([str(s) for s in z["split"]])
        train_idx = np.where(split_arr == "train")[0].astype(np.int64)
        val_idx = np.where(split_arr == "val")[0].astype(np.int64)
        test_idx = np.where(split_arr == "test")[0].astype(np.int64)

        exp_tr, exp_va, exp_te = make_leak_free_splits(
            data.entries, n_folds=n_folds, test_fold=k, seed=seed, ignore_seen=bool(data.ignore_seen),
        )
        if not (np.array_equal(train_idx, exp_tr) and np.array_equal(val_idx, exp_va) and np.array_equal(test_idx, exp_te)):
            raise RuntimeError(f"{npz_path}: split assignments do not match make_leak_free_splits(fold={k})")
        if not (set(train_idx).isdisjoint(test_idx) and set(train_idx).isdisjoint(val_idx) and set(val_idx).isdisjoint(test_idx)):
            raise RuntimeError(f"{npz_path}: train/val/test splits overlap")

        E_k = np.asarray(z["embeddings"], dtype=np.float64)
        if not np.isfinite(E_k).all():
            raise ValueError(f"{npz_path}: embeddings contain NaN/Inf")

        if "yosys_features" in z and "yosys_ok" in z:
            y_num = np.asarray(z["yosys_features"], dtype=np.float64)
            y_ok = np.asarray(z["yosys_ok"], dtype=bool)
            if list(z["yosys_feature_names"]) != YOSYS_FEATURE_COLS:
                raise RuntimeError(f"{npz_path}: unexpected yosys_feature_names {list(z['yosys_feature_names'])}")
            if yosys_fallback is not None:
                fb_num, fb_ok = yosys_fallback
                if not (np.allclose(y_num, fb_num) and np.array_equal(y_ok, fb_ok)):
                    raise RuntimeError(f"{npz_path}: stored Yosys features disagree with {DEFAULT_YOSYS_CSV}")
        elif yosys_fallback is not None:
            y_num, y_ok = yosys_fallback
        else:
            y_num, y_ok = None, None

        seen_test_indices.extend(test_idx.tolist())
        fold_specs.append(FoldSpec(
            fold=k, train_idx=train_idx, test_idx=test_idx, val_idx=val_idx,
            E=E_k, yosys_num=y_num, yosys_ok=y_ok,
        ))

    if sorted(seen_test_indices) != list(range(len(data.ids))):
        raise RuntimeError(f"{sft_dir}: pooled test splits do not cover all {len(data.ids)} designs cleanly once")
    return fold_specs


def build_static_fold_specs(
    data: CircuitNetData,
    n_folds: int,
    seed: int,
    split_protocol: str,
    E: np.ndarray | None = None,
    yosys_data: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[FoldSpec]:
    """Build per-fold ``FoldSpec`` list for frozen embeddings or ``yosys_only``."""
    y_num, y_ok = yosys_data if yosys_data is not None else (None, None)
    specs: list[FoldSpec] = []
    if split_protocol == "cv4":
        for k, (tr, va) in enumerate(data.folds(n_folds, seed)):
            specs.append(FoldSpec(fold=k, train_idx=tr.astype(np.int64), test_idx=va.astype(np.int64),
                                  E=E, yosys_num=y_num, yosys_ok=y_ok))
        return specs
    if split_protocol == "sft":
        for k in range(n_folds):
            tr, va, te = make_leak_free_splits(
                data.entries, n_folds=n_folds, test_fold=k, seed=seed, ignore_seen=bool(data.ignore_seen),
            )
            specs.append(FoldSpec(fold=k, train_idx=tr, test_idx=te, val_idx=va, E=E, yosys_num=y_num, yosys_ok=y_ok))
        return specs
    raise ValueError(f"Unknown split_protocol {split_protocol!r}; choose 'sft' or 'cv4'")


def fit_transform_features(X_train: np.ndarray, X_val: np.ndarray, *, reducer: str = "pca",
                           n_components: int | None = 128, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit StandardScaler and optional PCA/TruncatedSVD strictly on ``X_train``, then transform ``X_val``."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    X_va = scaler.transform(np.asarray(X_val, dtype=np.float64))

    if reducer == "none" or n_components is None or n_components <= 0:
        return X_tr, X_va, {"scaler": scaler, "reducer": None, "reducer_kind": "none", "n_components": int(X_tr.shape[1])}

    eff_k = min(int(n_components), int(X_tr.shape[0]), int(X_tr.shape[1]))
    if reducer == "pca":
        red = PCA(n_components=eff_k, random_state=int(seed))
    elif reducer == "svd":
        if eff_k >= X_tr.shape[1]:
            eff_k = max(1, X_tr.shape[1] - 1) if X_tr.shape[1] > 1 else 1
        red = TruncatedSVD(n_components=eff_k, random_state=int(seed))
    else:
        raise ValueError(f"Unknown reducer {reducer!r}; choose pca, svd, or none")

    Z_tr = red.fit_transform(X_tr)
    Z_va = red.transform(X_va)
    return Z_tr, Z_va, {"scaler": scaler, "reducer": red, "reducer_kind": reducer, "n_components": int(Z_tr.shape[1])}


def fit_transform_yosys(
    yosys_num_train: np.ndarray,
    yosys_ok_train: np.ndarray,
    yosys_num_test: np.ndarray,
    yosys_ok_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Impute failed/timed-out Yosys rows using train-fold medians, append ``yosys_ok``, and standardize on train."""
    ok_tr = np.asarray(yosys_ok_train, dtype=bool)
    ok_te = np.asarray(yosys_ok_test, dtype=bool)
    num_tr = np.asarray(yosys_num_train, dtype=np.float64).copy()
    num_te = np.asarray(yosys_num_test, dtype=np.float64).copy()

    if ok_tr.any():
        medians = np.nanmedian(num_tr[ok_tr], axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
    else:
        medians = np.zeros(num_tr.shape[1], dtype=np.float64)

    if (~ok_tr).any():
        num_tr[~ok_tr] = medians
    if (~ok_te).any():
        num_te[~ok_te] = medians

    X_tr_raw = np.hstack([num_tr, ok_tr.astype(np.float64)[:, None]])
    X_te_raw = np.hstack([num_te, ok_te.astype(np.float64)[:, None]])

    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X_tr_raw)
    Z_te = scaler.transform(X_te_raw)
    if not (np.isfinite(Z_tr).all() and np.isfinite(Z_te).all()):
        raise ValueError("Non-finite values in transformed Yosys features")

    return Z_tr, Z_te, {
        "medians": medians,
        "scaler": scaler,
        "n_imputed_train": int((~ok_tr).sum()),
        "n_imputed_test": int((~ok_te).sum()),
        "n_yosys_features": int(Z_tr.shape[1]),
    }


def transform_features_with_fitted(X_eval: np.ndarray, info: dict) -> np.ndarray:
    """Transform an out-of-train split using ``scaler`` and optional ``reducer`` fitted on train."""
    X_sc = info["scaler"].transform(np.asarray(X_eval, dtype=np.float64))
    if info.get("reducer") is None:
        return X_sc
    return info["reducer"].transform(X_sc)


def transform_yosys_with_fitted(yosys_num: np.ndarray, yosys_ok: np.ndarray, info: dict) -> np.ndarray:
    """Impute and scale an out-of-train Yosys split using train-fitted medians and scaler."""
    ok = np.asarray(yosys_ok, dtype=bool)
    num = np.asarray(yosys_num, dtype=np.float64).copy()
    if (~ok).any():
        num[~ok] = info["medians"]
    X_raw = np.hstack([num, ok.astype(np.float64)[:, None]])
    Z = info["scaler"].transform(X_raw)
    if not np.isfinite(Z).all():
        raise ValueError("Non-finite values in transformed Yosys features")
    return Z


def prepare_fold_design_matrix(
    spec: FoldSpec,
    *,
    feature_mode: str,
    reducer: str,
    n_components: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build ``(Z_train, Z_test, info)`` (and optional ``Z_val`` inside ``info``) strictly from ``spec.train_idx``."""
    tr, te, va = spec.train_idx, spec.test_idx, spec.val_idx
    has_val = va is not None and len(va) > 0
    if feature_mode == "emb_only":
        if spec.E is None:
            raise ValueError("emb_only requires embeddings")
        Z_tr, Z_te, info = fit_transform_features(
            spec.E[tr], spec.E[te], reducer=reducer, n_components=n_components, seed=seed,
        )
        Z_va = transform_features_with_fitted(spec.E[va], info) if has_val else None
        return Z_tr, Z_te, {"n_features": int(Z_tr.shape[1]), "emb_dim": int(spec.E.shape[1]), "Z_val": Z_va, **info}

    if feature_mode == "yosys_only":
        if spec.yosys_num is None or spec.yosys_ok is None:
            raise ValueError("yosys_only requires aligned Yosys features")
        Z_tr, Z_te, y_info = fit_transform_yosys(
            spec.yosys_num[tr], spec.yosys_ok[tr], spec.yosys_num[te], spec.yosys_ok[te],
        )
        Z_va = transform_yosys_with_fitted(spec.yosys_num[va], spec.yosys_ok[va], y_info) if has_val else None
        return Z_tr, Z_te, {"n_features": int(Z_tr.shape[1]), "Z_val": Z_va, **y_info}

    if feature_mode == "emb_plus_yosys":
        if spec.E is None or spec.yosys_num is None or spec.yosys_ok is None:
            raise ValueError("emb_plus_yosys requires both embeddings and Yosys features")
        Ze_tr, Ze_te, e_info = fit_transform_features(
            spec.E[tr], spec.E[te], reducer=reducer, n_components=n_components, seed=seed,
        )
        Zy_tr, Zy_te, y_info = fit_transform_yosys(
            spec.yosys_num[tr], spec.yosys_ok[tr], spec.yosys_num[te], spec.yosys_ok[te],
        )
        Z_tr = np.hstack([Ze_tr, Zy_tr])
        Z_te = np.hstack([Ze_te, Zy_te])
        Z_va = None
        if has_val:
            Ze_va = transform_features_with_fitted(spec.E[va], e_info)
            Zy_va = transform_yosys_with_fitted(spec.yosys_num[va], spec.yosys_ok[va], y_info)
            Z_va = np.hstack([Ze_va, Zy_va])
        return Z_tr, Z_te, {
            "n_features": int(Z_tr.shape[1]),
            "n_emb_features": int(Ze_tr.shape[1]),
            "n_yosys_features": int(Zy_tr.shape[1]),
            "emb_dim": int(spec.E.shape[1]),
            "n_imputed_train": y_info["n_imputed_train"],
            "n_imputed_test": y_info["n_imputed_test"],
            "Z_val": Z_va,
        }

    raise ValueError(f"Unknown feature_mode {feature_mode!r}")


def make_tabpfn_regressor(*, device: str = "auto", seed: int = 0, n_estimators: int | None = None,
                          ignore_pretraining_limits: bool = True):
    """Instantiate ``TabPFNRegressor`` cleanly across TabPFN versions, failing loudly if uninstalled."""
    try:
        from tabpfn import TabPFNRegressor
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "[ERROR] 'tabpfn' is not installed in the active Python environment. "
            "Install it first (e.g., `pip install tabpfn`), then re-run."
        ) from exc

    params = inspect.signature(TabPFNRegressor.__init__).parameters
    kwargs = {}
    if "device" in params:
        kwargs["device"] = device
    if "random_state" in params:
        kwargs["random_state"] = int(seed)
    elif "seed" in params:
        kwargs["seed"] = int(seed)
    if n_estimators is not None:
        for k in ("n_estimators", "N_ensemble_configurations"):
            if k in params:
                kwargs[k] = int(n_estimators)
                break
    if ignore_pretraining_limits and "ignore_pretraining_limits" in params:
        kwargs["ignore_pretraining_limits"] = True
    return TabPFNRegressor(**kwargs)


def _predict_in_space(X_tr: np.ndarray, X_te: np.ndarray, y_raw_tr: np.ndarray, y_t_tr: np.ndarray,
                      kind: str, space: str, reg_factory: Callable[[], object],
                      X_val: np.ndarray | None = None):
    """Fit regressor strictly on fold train targets and return ``(pred_raw, pred_t, clamped[, val_raw, val_t])``."""
    reg = reg_factory()
    if space == "transformed":
        reg.fit(X_tr, np.asarray(y_t_tr, dtype=np.float64))
        pt = np.asarray(reg.predict(X_te), dtype=np.float64).reshape(-1)
        p = np.asarray(INVERSE[kind](pt), dtype=np.float64).reshape(-1)
        if X_val is None:
            return p, pt, 0
        pt_v = np.asarray(reg.predict(X_val), dtype=np.float64).reshape(-1)
        p_v = np.asarray(INVERSE[kind](pt_v), dtype=np.float64).reshape(-1)
        return p, pt, 0, p_v, pt_v

    if space == "raw":
        reg.fit(X_tr, np.asarray(y_raw_tr, dtype=np.float64))
        p = np.asarray(reg.predict(X_te), dtype=np.float64).reshape(-1)
        clamped = 0
        if kind == "log10":
            bad = p <= 0.0
            clamped = int(bad.sum())
            pt = FORWARD[kind](np.maximum(p, 1e-12))
        else:
            pt = np.asarray(FORWARD[kind](p), dtype=np.float64).reshape(-1)
        if X_val is None:
            return p, pt, clamped
        p_v = np.asarray(reg.predict(X_val), dtype=np.float64).reshape(-1)
        if kind == "log10":
            pt_v = FORWARD[kind](np.maximum(p_v, 1e-12))
        else:
            pt_v = np.asarray(FORWARD[kind](p_v), dtype=np.float64).reshape(-1)
        return p, pt, clamped, p_v, pt_v

    raise ValueError(f"Unknown target space {space!r}")


def evaluate_fold_specs(
    run_label: str,
    fold_specs: list[FoldSpec],
    data: CircuitNetData,
    targets,
    *,
    feature_mode: str,
    spaces: tuple[str, ...],
    reducer: str,
    n_components: int | None,
    seed: int,
    mape_eps: float,
    reg_factory: Callable[[], object],
    base_model: str | None = None,
    split_protocol: str = "sft",
) -> dict:
    """Run leak-free 5-fold CV over ``fold_specs`` and compute per-target + ``__macro__`` metrics."""
    Y, Yt, names, kinds = targets.Y, targets.Yt, targets.names, targets.kinds
    N, d = Y.shape

    pooled = {sp: {"Y": [], "P": [], "Yt": [], "Pt": [], "ids": [], "fold": []} for sp in spaces}
    pooled_val = {sp: {"Y": [], "P": [], "Yt": [], "Pt": [], "ids": [], "fold": []} for sp in spaces}
    has_any_val = False
    folds_out = []
    clamped_counts = {sp: {n: 0 for n in names} for sp in spaces}

    for spec in fold_specs:
        tr, te, va = spec.train_idx, spec.test_idx, spec.val_idx
        if spec.E is not None and spec.E.shape[0] != N:
            raise ValueError(f"{run_label}: expected {N} embedding rows, got {spec.E.shape[0]}")

        Z_tr, Z_te, prep_info = prepare_fold_design_matrix(
            spec, feature_mode=feature_mode, reducer=reducer, n_components=n_components, seed=seed + spec.fold,
        )
        Z_va = prep_info.get("Z_val")
        has_val = Z_va is not None and va is not None and len(va) > 0
        if has_val:
            has_any_val = True

        fold_rec = {
            "fold": int(spec.fold),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_val": int(len(va)) if has_val else 0,
            "n_features": int(prep_info["n_features"]),
            "test_ids": [data.ids[i] for i in te],
            "spaces": {},
        }
        if "n_imputed_train" in prep_info:
            fold_rec["n_yosys_imputed_train"] = prep_info["n_imputed_train"]
            fold_rec["n_yosys_imputed_test"] = prep_info["n_imputed_test"]

        for sp in spaces:
            P_fold = np.empty((len(te), d), dtype=np.float64)
            Pt_fold = np.empty((len(te), d), dtype=np.float64)
            P_val_fold = np.empty((len(va), d), dtype=np.float64) if has_val else None
            Pt_val_fold = np.empty((len(va), d), dtype=np.float64) if has_val else None
            sp_targets = {}
            for j, name in enumerate(names):
                res_j = _predict_in_space(
                    Z_tr, Z_te, Y[tr, j], Yt[tr, j], kinds[j], sp, reg_factory, X_val=Z_va if has_val else None,
                )
                if has_val:
                    p_j, pt_j, clamped, pv_j, ptv_j = res_j
                    P_val_fold[:, j] = pv_j
                    Pt_val_fold[:, j] = ptv_j
                else:
                    p_j, pt_j, clamped = res_j
                P_fold[:, j] = p_j
                Pt_fold[:, j] = pt_j
                clamped_counts[sp][name] += clamped
                sp_targets[name] = all_metrics(Y[te, j], p_j, Yt[te, j], pt_j, mape_eps)
            fold_rec["spaces"][sp] = {"targets": sp_targets}
            for key, arr in (("Y", Y[te]), ("P", P_fold), ("Yt", Yt[te]), ("Pt", Pt_fold)):
                pooled[sp][key].append(arr)
            pooled[sp]["ids"].extend(data.ids[i] for i in te)
            pooled[sp]["fold"].extend([int(spec.fold)] * len(te))
            if has_val:
                for key, arr in (("Y", Y[va]), ("P", P_val_fold), ("Yt", Yt[va]), ("Pt", Pt_val_fold)):
                    pooled_val[sp][key].append(arr)
                pooled_val[sp]["ids"].extend(data.ids[i] for i in va)
                pooled_val[sp]["fold"].extend([int(spec.fold)] * len(va))
        folds_out.append(fold_rec)

    summary = {}
    for sp in spaces:
        cat = {key: np.concatenate(pooled[sp][key], axis=0) for key in ("Y", "P", "Yt", "Pt")}
        summary[sp] = {}
        for j, name in enumerate(names):
            per = [fo["spaces"][sp]["targets"][name] for fo in folds_out]
            summary[sp][name] = {
                "mean": {m: float(np.nanmean([p[m] for p in per])) for m in METRICS},
                "std": {m: float(np.nanstd([p[m] for p in per])) for m in METRICS},
                "pooled": all_metrics(cat["Y"][:, j], cat["P"][:, j], cat["Yt"][:, j], cat["Pt"][:, j], mape_eps),
                "clamped_nonpositive_raw": clamped_counts[sp][name],
            }
        # Macro average across targets (matches ppa_sft results.csv `__macro__` row)
        summary[sp]["__macro__"] = {
            scope: {m: float(np.nanmean([summary[sp][t][scope][m] for t in names])) for m in METRICS}
            for scope in ("mean", "std", "pooled")
        }

    emb_dim = int(fold_specs[0].E.shape[1]) if fold_specs[0].E is not None else 0
    return {
        "model": run_label,
        "base_model": base_model or run_label,
        "feature_mode": feature_mode,
        "split_protocol": split_protocol,
        "n_designs": int(N),
        "embedding_dim": emb_dim,
        "folds": folds_out,
        "summary": summary,
        "pooled": pooled,
        "pooled_val": pooled_val if has_any_val else None,
    }


def evaluate_model_embeddings(
    model_label: str,
    E: np.ndarray,
    data: CircuitNetData,
    targets,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    spaces: tuple[str, ...],
    reducer: str,
    n_components: int | None,
    seed: int,
    mape_eps: float,
    reg_factory: Callable[[], object],
) -> dict:
    """Backward-compatible wrapper for evaluating a single pre-loaded embedding matrix ``E``."""
    specs = [
        FoldSpec(fold=k, train_idx=np.asarray(tr, dtype=np.int64), test_idx=np.asarray(va, dtype=np.int64), E=E)
        for k, (tr, va) in enumerate(folds)
    ]
    return evaluate_fold_specs(
        model_label, specs, data, targets,
        feature_mode="emb_only",
        spaces=spaces,
        reducer=reducer,
        n_components=n_components,
        seed=seed,
        mape_eps=mape_eps,
        reg_factory=reg_factory,
        base_model=model_label,
        split_protocol="cv4",
    )


def _write_predictions_table(path: Path, pooled_by_space: dict, names: list[str], spaces: tuple[str, ...]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "fold", "target", "true", "true_t", *spaces])
        base = pooled_by_space[spaces[0]]
        Ycat = np.concatenate(base["Y"], axis=0)
        Ytcat = np.concatenate(base["Yt"], axis=0)
        Pcats = {sp: np.concatenate(pooled_by_space[sp]["P"], axis=0) for sp in spaces}
        for i, (did, fo) in enumerate(zip(base["ids"], base["fold"])):
            for j, n in enumerate(names):
                w.writerow([
                    did, fo, n,
                    f"{Ycat[i, j]:.8g}",
                    f"{Ytcat[i, j]:.8g}",
                    *[f"{Pcats[sp][i, j]:.8g}" for sp in spaces],
                ])


def write_model_results(out_dir: Path, eval_res: dict, targets, spaces: tuple[str, ...]) -> Path:
    """Write per-model ``results.json``, ``results.csv``, ``predictions.csv``, and optional ``val_predictions.csv``."""
    model_dir = out_dir / eval_res["model"]
    model_dir.mkdir(parents=True, exist_ok=True)
    names = targets.names
    report_targets = [*names, "__macro__"]

    with open(model_dir / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["space", "target", "scope", *METRICS])
        for sp in spaces:
            for n in report_targets:
                for scope in ("mean", "std", "pooled"):
                    w.writerow([sp, n, scope, *[f"{eval_res['summary'][sp][n][scope][m]:.6g}" for m in METRICS]])

    _write_predictions_table(model_dir / "predictions.csv", eval_res["pooled"], names, spaces)
    if eval_res.get("pooled_val") is not None:
        _write_predictions_table(model_dir / "val_predictions.csv", eval_res["pooled_val"], names, spaces)

    (model_dir / "results.json").write_text(json.dumps({
        "model": eval_res["model"],
        "base_model": eval_res["base_model"],
        "feature_mode": eval_res["feature_mode"],
        "split_protocol": eval_res["split_protocol"],
        "n_designs": eval_res["n_designs"],
        "embedding_dim": eval_res["embedding_dim"],
        "targets": names,
        "transforms": dict(zip(names, targets.kinds)),
        "summary": eval_res["summary"],
        "folds": eval_res["folds"],
    }, indent=2))
    return model_dir


def write_combined_summary(out_dir: Path, all_results: list[dict], target_names: list[str],
                           spaces: tuple[str, ...]) -> tuple[Path, Path]:
    """Write combined ``summary_results.csv`` and ``summary_results.json`` across all evaluated setups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_targets = [*target_names, "__macro__"]
    csv_path = out_dir / "summary_results.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "feature_mode", "split_protocol", "space", "target", "scope", *METRICS])
        for res in all_results:
            for sp in spaces:
                for t in report_targets:
                    for scope in ("mean", "std", "pooled"):
                        w.writerow([
                            res["model"],
                            res["feature_mode"],
                            res["split_protocol"],
                            sp,
                            t,
                            scope,
                            *[f"{res['summary'][sp][t][scope][m]:.6g}" for m in METRICS],
                        ])
    json_path = out_dir / "summary_results.json"
    json_path.write_text(json.dumps({
        "models": {
            res["model"]: {
                "base_model": res["base_model"],
                "feature_mode": res["feature_mode"],
                "split_protocol": res["split_protocol"],
                "embedding_dim": res["embedding_dim"],
                "summary": res["summary"],
            }
            for res in all_results
        },
    }, indent=2))
    return csv_path, json_path


def format_summary_table(all_results: list[dict], target_names: list[str], spaces: tuple[str, ...]) -> str:
    """Format pooled OOF test metrics including ``__macro__`` for direct comparison with pure SFT."""
    cols = ("r2_t", "spearman", "pcc_t", "r2", "mae", "mape")
    report_targets = [*target_names, "__macro__"]
    w_model = max(18, *(len(r["model"]) for r in all_results))
    header = f"{'model':{w_model}s} {'target':12s} {'space':12s} " + " ".join(f"{c:>9s}" for c in cols)
    lines = [header, "-" * len(header)]
    for res in all_results:
        for sp in spaces:
            for t in report_targets:
                p = res["summary"][sp][t]["pooled"]
                vals = []
                for c in cols:
                    v = float(p[c])
                    vals.append(f"{v:9.2e}" if c == "mape" and abs(v) >= 1e4 else f"{v:9.4f}")
                lines.append(f"{res['model']:{w_model}s} {t:12s} {sp:12s} " + " ".join(vals))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m mlops.eval.ppa_tabpfn",
        description="Evaluate TabPFNRegressor on CircuitNet 3.0 embeddings (frozen or SFT per-fold) and Yosys features.",
    )
    ap.add_argument("--kernel-config", default=DEFAULT_KERNEL_CONFIG, help="Kernel config defining dataset/targets/folds/metrics")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="CircuitNet 3.0 dataset folder")
    ap.add_argument("--leakage-dir", default=DEFAULT_LEAKAGE_DIR, help="Leakage check directory")
    ap.add_argument("--no-ignore-seen", action="store_true", help="Respect seen flags instead of ignore_seen=True (default uses ignore_seen=True over all 1,247 designs)")
    ap.add_argument("--models", nargs="*", default=None, help=f"Subset of {list(DEFAULT_MODELS)}, label=path entries, or SFT fold dirs")
    ap.add_argument("--feature-modes", nargs="+", default=None, help=f"Feature modes to run: {list(FEATURE_MODES)} or 'all' (default: emb_only)")
    ap.add_argument("--yosys-csv", default=DEFAULT_YOSYS_CSV, help="Path to Yosys features CSV (used by yosys_only / emb_plus_yosys)")
    ap.add_argument(
        "--split-protocol",
        choices=("auto", "sft", "cv4"),
        default="auto",
        help="Split convention for frozen/yosys_only: 'sft' (3-fold train -> test, matching SFT), 'cv4' (4-fold train -> test), or 'auto'",
    )
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output folder for TabPFN CSV/JSON results")

    ap.add_argument("--reducer", choices=("pca", "svd", "none"), default="pca", help="Per-fold dimensionality reduction fitted on train embeddings only")
    ap.add_argument("--n-components", type=int, default=128, help="Target reduced embedding dimension before TabPFN (ignored when --reducer none)")
    ap.add_argument("--target-space", choices=("transformed", "raw", "both"), default="both", help="Target space to fit TabPFN in")
    ap.add_argument("--device", default="auto", help="TabPFN device (auto, cpu, cuda)")
    ap.add_argument("--n-estimators", type=int, default=None, help="Optional TabPFN ensemble size override")
    ap.add_argument("--no-ignore-pretraining-limits", action="store_true", help="Do not pass ignore_pretraining_limits=True to TabPFNRegressor")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for PCA/SVD and TabPFN")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def run_evaluation(args: argparse.Namespace, reg_factory: Callable[[], object] | None = None) -> Path:
    """Load CircuitNet 5-fold data, embeddings, and/or Yosys features; run TabPFN evaluation; write reports."""
    spaces = resolve_spaces(args.target_space)
    feature_modes_explicit = args.feature_modes is not None
    feature_modes = parse_feature_modes(args.feature_modes)
    need_embeddings = any(m in ("emb_only", "emb_plus_yosys") for m in feature_modes)
    need_yosys = any(m in ("yosys_only", "emb_plus_yosys") for m in feature_modes)

    # Allow `--feature-modes yosys_only` without loading embedding models when `--models` is omitted.
    if args.models is not None or need_embeddings:
        model_paths = parse_models_arg(args.models)
    else:
        model_paths = {}

    overrides = [
        f"dataset.data_dir={args.data_dir}",
        f"dataset.leakage_dir={args.leakage_dir if args.leakage_dir else 'null'}",
        f"dataset.ignore_seen={'false' if args.no_ignore_seen else 'true'}",
    ]
    kcfg = read_kernel_config(args.kernel_config, overrides)
    cfg = load_config(kcfg["base"]["config"], list(kcfg["base"]["overrides"]))
    data = CircuitNetData(kcfg, cfg)
    targets = prepare_targets(kcfg["targets"], data)
    n_folds = int(kcfg["validation"]["folds"])
    split_seed = int(kcfg["validation"]["seed"])
    mape_eps = float(kcfg["metrics"]["mape_eps"])

    has_sft = any(is_sft_fold_dir(p) for p in model_paths.values())
    if args.split_protocol == "auto":
        static_protocol = "sft" if (feature_modes_explicit or has_sft) else "cv4"
    else:
        static_protocol = args.split_protocol

    yosys_data = None
    if need_yosys:
        yosys_csv = Path(args.yosys_csv)
        if yosys_csv.is_file():
            yosys_data = load_yosys_features(yosys_csv, data.ids)
        elif not has_sft:
            raise FileNotFoundError(f"Yosys features CSV not found: {yosys_csv}")

    # Fail fast before looping folds if real TabPFN is requested but unavailable.
    if reg_factory is None:
        make_tabpfn_regressor(
            device=args.device,
            seed=args.seed,
            n_estimators=args.n_estimators,
            ignore_pretraining_limits=not args.no_ignore_pretraining_limits,
        )
        reg_factory = lambda: make_tabpfn_regressor(
            device=args.device,
            seed=args.seed,
            n_estimators=args.n_estimators,
            ignore_pretraining_limits=not args.no_ignore_pretraining_limits,
        )

    out_dir = Path(args.out_dir)
    all_results = []
    t0 = time.time()
    print(
        f"[ppa_tabpfn] {len(data.entries)} designs (n_seen={data.n_seen}), {n_folds} folds, "
        f"static_protocol={static_protocol}, modes={list(feature_modes)}, targets={targets.names}, "
        f"reducer={args.reducer}({args.n_components}), spaces={list(spaces)}"
    )

    # Keep legacy label (`<model>`) only when `--feature-modes` is omitted on a frozen model.
    use_mode_suffix = feature_modes_explicit or len(feature_modes) > 1

    if "yosys_only" in feature_modes:
        mt0 = time.time()
        y_specs = build_static_fold_specs(data, n_folds, split_seed, static_protocol, E=None, yosys_data=yosys_data)
        print(f"[ppa_tabpfn] evaluating yosys_only (protocol={static_protocol}, n_features=8)")
        res = evaluate_fold_specs(
            "yosys_only", y_specs, data, targets,
            feature_mode="yosys_only",
            spaces=spaces,
            reducer="none",
            n_components=None,
            seed=args.seed,
            mape_eps=mape_eps,
            reg_factory=reg_factory,
            base_model="yosys",
            split_protocol=static_protocol,
        )
        write_model_results(out_dir, res, targets, spaces)
        all_results.append(res)
        print(f"[ppa_tabpfn] finished yosys_only in {time.time() - mt0:.1f}s -> {out_dir / 'yosys_only'}")

    emb_modes = [m for m in feature_modes if m in ("emb_only", "emb_plus_yosys")]
    if emb_modes:
        for label, emb_path in model_paths.items():
            if is_sft_fold_dir(emb_path):
                if args.split_protocol == "cv4":
                    raise ValueError(f"{label} ({emb_path}) is an SFT per-fold directory and cannot be run with --split-protocol cv4")
                fold_specs = load_sft_fold_specs(emb_path, data, targets, n_folds, split_seed, yosys_fallback=yosys_data)
                model_protocol = "sft"
                source_kind = "sft-per-fold"
            else:
                E = load_cached_embeddings(emb_path, data.ids)
                fold_specs = build_static_fold_specs(data, n_folds, split_seed, static_protocol, E=E, yosys_data=yosys_data)
                model_protocol = static_protocol
                source_kind = "frozen"

            for mode in emb_modes:
                mt0 = time.time()
                run_label = f"{label}__{mode}" if (use_mode_suffix or is_sft_fold_dir(emb_path)) else label
                emb_dim = int(fold_specs[0].E.shape[1]) if fold_specs[0].E is not None else 0
                print(
                    f"[ppa_tabpfn] evaluating {run_label} ({source_kind}, protocol={model_protocol}): "
                    f"E_dim={emb_dim} from {emb_path}"
                )
                res = evaluate_fold_specs(
                    run_label, fold_specs, data, targets,
                    feature_mode=mode,
                    spaces=spaces,
                    reducer=args.reducer,
                    n_components=args.n_components,
                    seed=args.seed,
                    mape_eps=mape_eps,
                    reg_factory=reg_factory,
                    base_model=label,
                    split_protocol=model_protocol,
                )
                write_model_results(out_dir, res, targets, spaces)
                all_results.append(res)
                print(f"[ppa_tabpfn] finished {run_label} in {time.time() - mt0:.1f}s -> {out_dir / run_label}")

    write_combined_summary(out_dir, all_results, targets.names, spaces)
    print("\n=== TabPFN Pooled Out-of-Fold Summary ===")
    print(format_summary_table(all_results, targets.names, spaces))
    print(f"\n[ppa_tabpfn] saved results to {out_dir} (total {time.time() - t0:.1f}s)")
    return out_dir


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    return run_evaluation(args)


if __name__ == "__main__":
    main()
