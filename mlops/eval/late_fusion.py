"""Leak-free late fusion / stacking of Yosys-only predictions with SFT/embedding predictions.

Combines ``yosys_only`` TabPFN predictions with:
  a) ``emb_only`` TabPFN predictions (``qwen_3st_r16_best``, ``qwen_pre_r16_best``,
     ``dream_3st_r16_best``, ``dream_pre_r16_best``)
  b) Direct SFT regression head predictions (``runs/ppa_sft_*_r16_fold*/predictions.csv``)

All fusion weights (bounded linear blend ``alpha * y_hat_yosys + (1 - alpha) * y_hat_model``
with ``alpha in [0, 1]``, 2-feature ``RidgeCV``, and 9-feature ``[8 Yosys + y_hat_model]``
stacking via RidgeCV / TabPFNRegressor) are fitted strictly out-of-test on ``fold_k/val``
(or outer 4-fold OOF CV when ``--fit-on outer_oof``) and evaluated on ``fold_k/test``,
reporting pooled 5-fold metrics across all 1,247 deduplicated CircuitNet designs.

Example::

    python -m mlops.eval.late_fusion --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from config import load_config
from mlops.eval.ppa_tabpfn import (
    DEFAULT_DATA_DIR,
    DEFAULT_KERNEL_CONFIG,
    DEFAULT_LEAKAGE_DIR,
    DEFAULT_YOSYS_CSV,
    fit_transform_yosys,
    load_yosys_features,
    make_tabpfn_regressor,
)
from mlops.training.ppa_sft import make_leak_free_splits
from ppa_kernel.inputs.config import read_kernel_config
from ppa_kernel.inputs.dataset import CircuitNetData
from ppa_kernel.inputs.targets import FORWARD, INVERSE, prepare_targets
from ppa_kernel.regression.metrics import METRICS, all_metrics

DEFAULT_TABPFN_DIR = "embeddings/ppa_tabpfn_sft"
DEFAULT_RUNS_DIR = "runs"
DEFAULT_OUT_DIR = "embeddings/late_fusion"
SUPPORTED_MODELS = ("qwen_3st", "qwen_pre", "dream_3st", "dream_pre", "diffucoder_3st", "diffucoder_pre")
RIDGE_ALPHAS = np.logspace(-3, 4, 29)


def resolve_model_paths(
    model_key: str,
    tabpfn_dir: Path,
    sft_ckpt: str,
    runs_dir: Path = Path(DEFAULT_RUNS_DIR),
    tag_suffix: str = "",
) -> tuple[str, Path, str]:
    """Resolve ``emb_label``, TabPFN ``emb_only`` directory, and SFT run path template for ``model_key``."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model key {model_key!r}; expected one of {SUPPORTED_MODELS}")
    emb_label = f"{model_key}{tag_suffix}_r16_{sft_ckpt}"
    emb_dir = tabpfn_dir / f"{emb_label}__emb_only"
    sft_tpl = str(runs_dir / f"ppa_sft_{model_key}{tag_suffix}_r16_fold{{fold}}")
    return emb_label, emb_dir, sft_tpl


def load_tabpfn_split_predictions(
    pred_csv: Path,
    targets_names: list[str],
    target_kinds: list[str],
    expected_ids_by_fold: dict[int, list[str]],
    space: str = "transformed",
) -> dict[int, dict]:
    """Load per-fold predictions from ``ppa_tabpfn`` CSVs and convert raw-scale preds to transformed space."""
    if not pred_csv.is_file():
        raise FileNotFoundError(f"Missing TabPFN predictions file: {pred_csv}")
    df = pd.read_csv(pred_csv)
    if space not in df.columns:
        raise ValueError(f"{pred_csv} does not contain column {space!r}; columns={list(df.columns)}")

    out: dict[int, dict] = {}
    for fold_k, exp_ids in expected_ids_by_fold.items():
        sub = df[df["fold"] == fold_k]
        if sub.empty:
            raise RuntimeError(f"{pred_csv}: missing fold {fold_k}")
        piv_p = sub.pivot(index="id", columns="target", values=space)
        piv_yt = sub.pivot(index="id", columns="target", values="true_t")
        piv_y = sub.pivot(index="id", columns="target", values="true")
        missing = [did for did in exp_ids if did not in piv_p.index]
        if missing:
            raise RuntimeError(f"{pred_csv} fold {fold_k}: missing {len(missing)} expected designs (e.g. {missing[:5]})")
        if len(piv_p) != len(exp_ids):
            raise RuntimeError(f"{pred_csv} fold {fold_k}: got {len(piv_p)} rows, expected {len(exp_ids)}")

        P_raw = piv_p.loc[exp_ids, targets_names].to_numpy(dtype=np.float64)
        Pt = np.empty_like(P_raw, dtype=np.float64)
        for j, kind in enumerate(target_kinds):
            col = P_raw[:, j]
            Pt[:, j] = FORWARD[kind](np.maximum(col, 1e-12)) if kind == "log10" else FORWARD[kind](col)

        out[fold_k] = {
            "ids": exp_ids,
            "Pt": Pt,
            "Yt": piv_yt.loc[exp_ids, targets_names].to_numpy(dtype=np.float64),
            "Y": piv_y.loc[exp_ids, targets_names].to_numpy(dtype=np.float64),
        }
    return out


def load_sft_head_predictions(
    run_dir_template: str,
    targets_names: list[str],
    expected_val_by_fold: dict[int, list[str]],
    expected_test_by_fold: dict[int, list[str]],
    ckpt_tag: str = "best",
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Load direct SFT regression head ``val_<ckpt>`` and ``test_<ckpt>`` predictions across 5 folds."""
    val_out: dict[int, dict] = {}
    test_out: dict[int, dict] = {}
    val_split_tag = f"val_{ckpt_tag}"
    test_split_tag = f"test_{ckpt_tag}"

    for fold_k in sorted(expected_test_by_fold):
        run_dir = Path(run_dir_template.format(fold=fold_k))
        pred_csv = run_dir / "predictions.csv"
        if not pred_csv.is_file():
            raise FileNotFoundError(f"Missing SFT predictions.csv: {pred_csv}")
        df = pd.read_csv(pred_csv)

        for split_tag, exp_ids, store in (
            (val_split_tag, expected_val_by_fold[fold_k], val_out),
            (test_split_tag, expected_test_by_fold[fold_k], test_out),
        ):
            sub = df[df["split"] == split_tag]
            if sub.empty:
                raise RuntimeError(f"{pred_csv}: missing split {split_tag!r}")
            piv_p = sub.pivot(index="id", columns="target", values="y_pred_t")
            piv_yt = sub.pivot(index="id", columns="target", values="y_true_t")
            piv_y = sub.pivot(index="id", columns="target", values="y_true")
            if set(piv_p.index) != set(exp_ids):
                raise RuntimeError(f"{pred_csv} ({split_tag}): design IDs do not match fold {fold_k} split")
            store[fold_k] = {
                "ids": exp_ids,
                "Pt": piv_p.loc[exp_ids, targets_names].to_numpy(dtype=np.float64),
                "Yt": piv_yt.loc[exp_ids, targets_names].to_numpy(dtype=np.float64),
                "Y": piv_y.loc[exp_ids, targets_names].to_numpy(dtype=np.float64),
            }
    return val_out, test_out


def verify_prediction_alignment(
    preds_a: dict[int, dict],
    preds_b: dict[int, dict],
    name_a: str,
    name_b: str,
) -> None:
    """Assert identical fold IDs and ground-truth targets across two prediction dictionaries."""
    if sorted(preds_a) != sorted(preds_b):
        raise RuntimeError(f"Fold mismatch between {name_a} and {name_b}")
    for k in preds_a:
        if preds_a[k]["ids"] != preds_b[k]["ids"]:
            raise RuntimeError(f"Design ID mismatch on fold {k} between {name_a} and {name_b}")
        if not np.allclose(preds_a[k]["Yt"], preds_b[k]["Yt"], rtol=1e-5, atol=1e-5):
            raise RuntimeError(f"Ground-truth Yt mismatch on fold {k} between {name_a} and {name_b}")


def fit_bounded_blend(y_true: np.ndarray, y_yosys: np.ndarray, y_model: np.ndarray) -> float:
    """Closed-form ``alpha in [0, 1]`` minimizing MSE of ``alpha * y_yosys + (1 - alpha) * y_model``."""
    diff = y_yosys - y_model
    denom = float(np.dot(diff, diff))
    if denom <= 1e-12:
        return 0.5
    alpha = float(np.dot(y_true - y_model, diff) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def _apply_blend(alpha: float, y_yosys: np.ndarray, y_model: np.ndarray) -> np.ndarray:
    return alpha * y_yosys + (1.0 - alpha) * y_model


def _fit_predict_ridge2(
    y_fit: np.ndarray,
    yos_fit: np.ndarray,
    mod_fit: np.ndarray,
    yos_eval: np.ndarray,
    mod_eval: np.ndarray,
) -> np.ndarray:
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(np.column_stack([yos_fit, mod_fit]))
    X_eval = scaler.transform(np.column_stack([yos_eval, mod_eval]))
    reg = RidgeCV(alphas=RIDGE_ALPHAS)
    reg.fit(X_fit, y_fit)
    return np.asarray(reg.predict(X_eval), dtype=np.float64).reshape(-1)


def _fit_predict_stack9(
    y_fit: np.ndarray,
    yos_num_fit: np.ndarray,
    yos_ok_fit: np.ndarray,
    mod_fit: np.ndarray,
    yos_num_eval: np.ndarray,
    yos_ok_eval: np.ndarray,
    mod_eval: np.ndarray,
    estimator_factory: Callable[[], object],
) -> np.ndarray:
    Zy_fit, Zy_eval, _ = fit_transform_yosys(yos_num_fit, yos_ok_fit, yos_num_eval, yos_ok_eval)
    sc_m = StandardScaler()
    Zm_fit = sc_m.fit_transform(mod_fit[:, None])
    Zm_eval = sc_m.transform(mod_eval[:, None])
    X_fit = np.hstack([Zy_fit, Zm_fit])
    X_eval = np.hstack([Zy_eval, Zm_eval])
    reg = estimator_factory()
    reg.fit(X_fit, y_fit)
    return np.asarray(reg.predict(X_eval), dtype=np.float64).reshape(-1)


def summarize_test_predictions(
    label: str,
    group_tag: str,
    test_preds: dict[int, dict],
    target_names: list[str],
    target_kinds: list[str],
    mape_eps: float,
    extra_meta: dict | None = None,
) -> dict:
    """Compute per-fold and pooled 5-fold metrics (original & transformed scales) + ``__macro__``."""
    folds = sorted(test_preds)
    d = len(target_names)
    fold_records = []
    pooled_Y, pooled_P, pooled_Yt, pooled_Pt, pooled_ids, pooled_fold = [], [], [], [], [], []

    for k in folds:
        rec = test_preds[k]
        Y_k = rec["Y"]
        Yt_k = rec["Yt"]
        Pt_k = rec["Pt"]
        P_k = np.stack([INVERSE[target_kinds[j]](Pt_k[:, j]) for j in range(d)], axis=1)

        t_metrics = {
            target_names[j]: all_metrics(Y_k[:, j], P_k[:, j], Yt_k[:, j], Pt_k[:, j], mape_eps)
            for j in range(d)
        }
        fold_records.append({"fold": int(k), "n_test": int(len(rec["ids"])), "targets": t_metrics})
        pooled_Y.append(Y_k)
        pooled_P.append(P_k)
        pooled_Yt.append(Yt_k)
        pooled_Pt.append(Pt_k)
        pooled_ids.extend(rec["ids"])
        pooled_fold.extend([int(k)] * len(rec["ids"]))

    Y_cat = np.concatenate(pooled_Y, axis=0)
    P_cat = np.concatenate(pooled_P, axis=0)
    Yt_cat = np.concatenate(pooled_Yt, axis=0)
    Pt_cat = np.concatenate(pooled_Pt, axis=0)

    summary = {}
    for j, name in enumerate(target_names):
        per = [fo["targets"][name] for fo in fold_records]
        summary[name] = {
            "mean": {m: float(np.nanmean([p[m] for p in per])) for m in METRICS},
            "std": {m: float(np.nanstd([p[m] for p in per])) for m in METRICS},
            "pooled": all_metrics(Y_cat[:, j], P_cat[:, j], Yt_cat[:, j], Pt_cat[:, j], mape_eps),
        }
    summary["__macro__"] = {
        scope: {m: float(np.nanmean([summary[t][scope][m] for t in target_names])) for m in METRICS}
        for scope in ("mean", "std", "pooled")
    }

    return {
        "name": label,
        "group": group_tag,
        "summary": summary,
        "folds": fold_records,
        "pooled": {
            "ids": pooled_ids,
            "fold": pooled_fold,
            "Y": Y_cat,
            "P": P_cat,
            "Yt": Yt_cat,
            "Pt": Pt_cat,
        },
        "extra": extra_meta or {},
    }


def run_pairing_fusion(
    pairing_name: str,
    yos_val: dict[int, dict] | None,
    yos_test: dict[int, dict],
    mod_val: dict[int, dict] | None,
    mod_test: dict[int, dict],
    *,
    id_to_idx: dict[str, int],
    yosys_num: np.ndarray,
    yosys_ok: np.ndarray,
    target_names: list[str],
    target_kinds: list[str],
    mape_eps: float,
    fit_on: str,
    run_stack9_tabpfn: bool,
    tabpfn_factory: Callable[[], object] | None,
) -> tuple[list[dict], list[dict]]:
    """Run bounded blend, Ridge2, and 9-feature stacking strictly out-of-test for one model pairing."""
    verify_prediction_alignment(yos_test, mod_test, "yosys_test", f"{pairing_name}_test")
    if fit_on == "val":
        if yos_val is None or mod_val is None:
            raise RuntimeError(f"{pairing_name}: --fit-on val requested, but val predictions are missing")
        verify_prediction_alignment(yos_val, mod_val, "yosys_val", f"{pairing_name}_val")

    folds = sorted(yos_test)
    d = len(target_names)
    methods = ["blend", "ridge2", "stack9_ridge"]
    if run_stack9_tabpfn:
        methods.append("stack9_tabpfn")

    preds_by_method: dict[str, dict[int, dict]] = {m: {} for m in methods}
    alpha_rows: list[dict] = []

    for k in folds:
        te_rec = yos_test[k]
        te_ids = te_rec["ids"]
        te_ds_idx = np.array([id_to_idx[did] for did in te_ids], dtype=np.int64)
        n_te = len(te_ids)

        if fit_on == "val":
            va_rec = yos_val[k]
            fit_ids = va_rec["ids"]
            if not set(fit_ids).isdisjoint(te_ids):
                raise RuntimeError(f"{pairing_name} fold {k}: val and test overlap")
            fit_yt = va_rec["Yt"]
            fit_yos = va_rec["Pt"]
            fit_mod = mod_val[k]["Pt"]
        elif fit_on == "outer_oof":
            other_folds = [j for j in folds if j != k]
            fit_ids = [did for j in other_folds for did in yos_test[j]["ids"]]
            if not set(fit_ids).isdisjoint(te_ids):
                raise RuntimeError(f"{pairing_name} fold {k}: outer_oof fit and test overlap")
            fit_yt = np.concatenate([yos_test[j]["Yt"] for j in other_folds], axis=0)
            fit_yos = np.concatenate([yos_test[j]["Pt"] for j in other_folds], axis=0)
            fit_mod = np.concatenate([mod_test[j]["Pt"] for j in other_folds], axis=0)
        else:
            raise ValueError(f"Unknown fit_on {fit_on!r}")

        fit_ds_idx = np.array([id_to_idx[did] for did in fit_ids], dtype=np.int64)
        te_yos = te_rec["Pt"]
        te_mod = mod_test[k]["Pt"]

        out_pt = {m: np.empty((n_te, d), dtype=np.float64) for m in methods}
        for j, t_name in enumerate(target_names):
            alpha = fit_bounded_blend(fit_yt[:, j], fit_yos[:, j], fit_mod[:, j])
            out_pt["blend"][:, j] = _apply_blend(alpha, te_yos[:, j], te_mod[:, j])
            alpha_rows.append({
                "pairing": pairing_name,
                "fit_on": fit_on,
                "target": t_name,
                "fold": int(k),
                "alpha_yosys": alpha,
                "weight_model": 1.0 - alpha,
            })

            out_pt["ridge2"][:, j] = _fit_predict_ridge2(
                fit_yt[:, j], fit_yos[:, j], fit_mod[:, j], te_yos[:, j], te_mod[:, j],
            )
            out_pt["stack9_ridge"][:, j] = _fit_predict_stack9(
                fit_yt[:, j],
                yosys_num[fit_ds_idx], yosys_ok[fit_ds_idx], fit_mod[:, j],
                yosys_num[te_ds_idx], yosys_ok[te_ds_idx], te_mod[:, j],
                lambda: RidgeCV(alphas=RIDGE_ALPHAS),
            )
            if run_stack9_tabpfn:
                assert tabpfn_factory is not None
                out_pt["stack9_tabpfn"][:, j] = _fit_predict_stack9(
                    fit_yt[:, j],
                    yosys_num[fit_ds_idx], yosys_ok[fit_ds_idx], fit_mod[:, j],
                    yosys_num[te_ds_idx], yosys_ok[te_ds_idx], te_mod[:, j],
                    tabpfn_factory,
                )

        for m in methods:
            preds_by_method[m][k] = {
                "ids": te_ids,
                "Y": te_rec["Y"],
                "Yt": te_rec["Yt"],
                "Pt": out_pt[m],
            }

    results = []
    for m in methods:
        label = f"{pairing_name}__{m}"
        res = summarize_test_predictions(
            label, pairing_name, preds_by_method[m], target_names, target_kinds, mape_eps,
            extra_meta={"fit_on": fit_on, "method": m},
        )
        results.append(res)
    return results, alpha_rows


def write_outputs(
    out_dir: Path,
    all_results: list[dict],
    alpha_rows: list[dict],
    target_names: list[str],
) -> None:
    """Write summary CSV/JSON, learned alpha weights CSV, and per-method predictions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_targets = [*target_names, "__macro__"]

    with open(out_dir / "summary_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "group", "target", "scope", *METRICS])
        for res in all_results:
            for t in report_targets:
                for scope in ("mean", "std", "pooled"):
                    w.writerow([
                        res["name"], res["group"], t, scope,
                        *[f"{res['summary'][t][scope][m]:.6g}" for m in METRICS],
                    ])

    (out_dir / "summary_results.json").write_text(json.dumps({
        "models": {
            res["name"]: {
                "group": res["group"],
                "extra": res["extra"],
                "summary": res["summary"],
            }
            for res in all_results
        },
        "alphas": alpha_rows,
    }, indent=2))

    with open(out_dir / "alpha_weights.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pairing", "fit_on", "target", "fold", "alpha_yosys", "weight_model"])
        for r in alpha_rows:
            w.writerow([
                r["pairing"], r["fit_on"], r["target"], r["fold"],
                f"{r['alpha_yosys']:.6f}", f"{r['weight_model']:.6f}",
            ])

    for res in all_results:
        mdir = out_dir / res["name"]
        mdir.mkdir(parents=True, exist_ok=True)
        with open(mdir / "results.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["target", "scope", *METRICS])
            for t in report_targets:
                for scope in ("mean", "std", "pooled"):
                    w.writerow([t, scope, *[f"{res['summary'][t][scope][m]:.6g}" for m in METRICS]])

        p = res["pooled"]
        with open(mdir / "predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "fold", "target", "true", "true_t", "pred", "pred_t"])
            for i, (did, fo) in enumerate(zip(p["ids"], p["fold"])):
                for j, t_name in enumerate(target_names):
                    w.writerow([
                        did, fo, t_name,
                        f"{p['Y'][i, j]:.8g}",
                        f"{p['Yt'][i, j]:.8g}",
                        f"{p['P'][i, j]:.8g}",
                        f"{p['Pt'][i, j]:.8g}",
                    ])


def format_comparison_table(all_results: list[dict], target_names: list[str]) -> str:
    """Format side-by-side pooled 5-fold comparison table (per-target + ``__macro__``)."""
    cols = ("r2_t", "spearman", "pcc_t", "r2", "mae")
    report_targets = [*target_names, "__macro__"]
    w_name = max(32, *(len(r["name"]) for r in all_results))
    header = f"{'method':{w_name}s} {'target':12s} " + " ".join(f"{c:>9s}" for c in cols)
    lines = [header, "-" * len(header)]
    for t in report_targets:
        for res in all_results:
            p = res["summary"][t]["pooled"]
            vals = [f"{float(p[c]):9.4f}" for c in cols]
            lines.append(f"{res['name']:{w_name}s} {t:12s} " + " ".join(vals))
        lines.append("-" * len(header))
    return "\n".join(lines)


def format_alpha_table(alpha_rows: list[dict], target_names: list[str]) -> str:
    """Summarize learned ``alpha_yosys`` weights (mean ± std across 5 folds) per pairing and target."""
    df = pd.DataFrame(alpha_rows)
    if df.empty:
        return "(no alpha weights)"
    pairings = list(dict.fromkeys(df["pairing"].tolist()))
    header = f"{'pairing':30s} {'target':12s} {'alpha_yosys (mean±std)':24s} {'folds [0..4]'}"
    lines = [header, "-" * 96]
    for p in pairings:
        for t in target_names:
            sub = df[(df["pairing"] == p) & (df["target"] == t)].sort_values("fold")
            vals = sub["alpha_yosys"].to_numpy(dtype=float)
            fold_str = ", ".join(f"{v:.3f}" for v in vals)
            lines.append(f"{p:30s} {t:12s} {vals.mean():6.3f} ± {vals.std():5.3f}          [{fold_str}]")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m mlops.eval.late_fusion",
        description="Leak-free late fusion / stacking of yosys_only with emb_only TabPFN and SFT head predictions.",
    )
    ap.add_argument("--tabpfn-dir", default=DEFAULT_TABPFN_DIR, help="Directory holding yosys_only and *__emb_only subdirs")
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, help="Directory holding ppa_sft_*_r16_fold* SFT run subdirs")
    ap.add_argument("--models", nargs="+", default=["qwen_3st", "qwen_pre"], choices=SUPPORTED_MODELS,
                    help="Model families to evaluate (default: qwen_3st qwen_pre)")
    ap.add_argument("--sft-ckpt", choices=("best", "final"), default="best", help="SFT checkpoint tag (default: best)")
    ap.add_argument("--tag-suffix", default="", help="Optional suffix between model key and _r16 (e.g. _all_mean)")
    ap.add_argument("--fit-on", choices=("val", "outer_oof"), default="val",
                    help="Out-of-test split used to fit fusion weights per fold (default: val)")
    ap.add_argument("--no-tabpfn-9feat", action="store_true", help="Skip 9-feature TabPFNRegressor stacker")
    ap.add_argument("--device", default="auto", help="Device for 9-feature TabPFNRegressor (auto, cpu, cuda)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for TabPFNRegressor")
    ap.add_argument("--kernel-config", default=DEFAULT_KERNEL_CONFIG)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--leakage-dir", default=DEFAULT_LEAKAGE_DIR)
    ap.add_argument("--yosys-csv", default=DEFAULT_YOSYS_CSV)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    return ap


def run_late_fusion(args: argparse.Namespace, tabpfn_factory: Callable[[], object] | None = None) -> Path:
    t0 = time.time()
    kcfg = read_kernel_config(args.kernel_config, [
        f"dataset.data_dir={args.data_dir}",
        f"dataset.leakage_dir={args.leakage_dir if args.leakage_dir else 'null'}",
        "dataset.ignore_seen=true",
    ])
    cfg = load_config(kcfg["base"]["config"], list(kcfg["base"]["overrides"]))
    data = CircuitNetData(kcfg, cfg)
    targets = prepare_targets(kcfg["targets"], data)
    n_folds = int(kcfg["validation"]["folds"])
    split_seed = int(kcfg["validation"]["seed"])
    mape_eps = float(kcfg["metrics"]["mape_eps"])
    id_to_idx = {did: i for i, did in enumerate(data.ids)}
    yosys_num, yosys_ok = load_yosys_features(Path(args.yosys_csv), data.ids)

    val_ids_by_fold: dict[int, list[str]] = {}
    test_ids_by_fold: dict[int, list[str]] = {}
    for k in range(n_folds):
        _, va, te = make_leak_free_splits(data.entries, n_folds=n_folds, test_fold=k, seed=split_seed, ignore_seen=True)
        val_ids_by_fold[k] = [data.ids[i] for i in va]
        test_ids_by_fold[k] = [data.ids[i] for i in te]

    run_stack9_tabpfn = not args.no_tabpfn_9feat
    if run_stack9_tabpfn and tabpfn_factory is None:
        make_tabpfn_regressor(device=args.device, seed=args.seed, ignore_pretraining_limits=True)
        tabpfn_factory = lambda: make_tabpfn_regressor(device=args.device, seed=args.seed, ignore_pretraining_limits=True)

    tabpfn_dir = Path(args.tabpfn_dir)
    runs_dir = Path(getattr(args, "runs_dir", DEFAULT_RUNS_DIR))
    tag_suffix = getattr(args, "tag_suffix", "")
    yos_dir = tabpfn_dir / "yosys_only"
    yos_test = load_tabpfn_split_predictions(
        yos_dir / "predictions.csv", targets.names, targets.kinds, test_ids_by_fold, space="transformed",
    )
    yos_val = (
        load_tabpfn_split_predictions(
            yos_dir / "val_predictions.csv", targets.names, targets.kinds, val_ids_by_fold, space="transformed",
        )
        if (yos_dir / "val_predictions.csv").is_file()
        else None
    )

    all_results: list[dict] = [
        summarize_test_predictions("yosys_only", "baseline", yos_test, targets.names, targets.kinds, mape_eps),
    ]
    all_alpha_rows: list[dict] = []

    for model_key in args.models:
        emb_label, emb_dir, sft_tpl = resolve_model_paths(
            model_key, tabpfn_dir, args.sft_ckpt, runs_dir, tag_suffix=tag_suffix,
        )
        emb_test = load_tabpfn_split_predictions(
            emb_dir / "predictions.csv", targets.names, targets.kinds, test_ids_by_fold, space="transformed",
        )
        emb_val = (
            load_tabpfn_split_predictions(
                emb_dir / "val_predictions.csv", targets.names, targets.kinds, val_ids_by_fold, space="transformed",
            )
            if (emb_dir / "val_predictions.csv").is_file()
            else None
        )
        all_results.append(
            summarize_test_predictions(f"{emb_label}__emb_only", model_key, emb_test, targets.names, targets.kinds, mape_eps)
        )

        sft_val, sft_test = load_sft_head_predictions(
            sft_tpl, targets.names, val_ids_by_fold, test_ids_by_fold, ckpt_tag=args.sft_ckpt,
        )
        all_results.append(
            summarize_test_predictions(f"{emb_label}__sft_head", model_key, sft_test, targets.names, targets.kinds, mape_eps)
        )

        for pair_tag, m_val, m_test in (
            (f"{model_key}_yosys+emb", emb_val, emb_test),
            (f"{model_key}_yosys+sft_head", sft_val, sft_test),
        ):
            fused_res, alphas = run_pairing_fusion(
                pair_tag,
                yos_val, yos_test,
                m_val, m_test,
                id_to_idx=id_to_idx,
                yosys_num=yosys_num,
                yosys_ok=yosys_ok,
                target_names=targets.names,
                target_kinds=targets.kinds,
                mape_eps=mape_eps,
                fit_on=args.fit_on,
                run_stack9_tabpfn=run_stack9_tabpfn,
                tabpfn_factory=tabpfn_factory,
            )
            all_results.extend(fused_res)
            all_alpha_rows.extend(alphas)

    out_dir = Path(args.out_dir)
    write_outputs(out_dir, all_results, all_alpha_rows, targets.names)

    print(f"\n=== Late Fusion Side-by-Side Comparison (fit_on={args.fit_on}, 5-fold pooled test, N=1,247) ===")
    print(format_comparison_table(all_results, targets.names))
    print("\n=== Learned Bounded-Blend Alpha Weights (alpha * y_yosys + (1 - alpha) * y_model) ===")
    print(format_alpha_table(all_alpha_rows, targets.names))
    print(f"\n[late_fusion] saved results to {out_dir} in {time.time() - t0:.1f}s")
    return out_dir


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    return run_late_fusion(args)


if __name__ == "__main__":
    main()
