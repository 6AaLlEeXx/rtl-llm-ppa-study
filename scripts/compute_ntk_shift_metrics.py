"""Compute 5-fold NTK shift metrics (Effective Rank & Frobenius Kernel Alignment)
between pretrained (K_0) and 3-stage curriculum (K_T) kernels on CPU.

Usage:
    .venv/bin/python scripts/compute_ntk_shift_metrics.py \
        --qwen-pre <dir> --qwen-3st <dir> \
        --dream-pre <dir> --dream-3st <dir> \
        --diffucoder-pre <dir> --diffucoder-3st <dir> \
        --out ntk_shift_metrics_summary.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def center_matrix(K: np.ndarray) -> np.ndarray:
    """Double-center symmetric matrix H K H in float64."""
    K = np.asarray(K, dtype=np.float64)
    row_mean = K.mean(axis=1, keepdims=True)
    col_mean = K.mean(axis=0, keepdims=True)
    grand_mean = float(K.mean())
    Kc = K - row_mean - col_mean + grand_mean
    return 0.5 * (Kc + Kc.T)


def effective_rank(K: np.ndarray, *, centered: bool = False) -> float:
    """Roy & Vetterli (2007) effective rank: exp(-sum p_i log p_i) over positive eigenvalues."""
    M = center_matrix(K) if centered else 0.5 * (np.asarray(K, dtype=np.float64) + np.asarray(K, dtype=np.float64).T)
    evals = np.linalg.eigvalsh(M)
    evals = evals[evals > 1e-12 * max(float(evals.max()), 1.0)]
    if evals.size == 0:
        return 0.0
    p = evals / evals.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def kernel_alignment(K0: np.ndarray, KT: np.ndarray, *, centered: bool = False) -> float:
    """Frobenius cosine kernel alignment <K0, KT>_F / (||K0||_F ||KT||_F)."""
    A = center_matrix(K0) if centered else np.asarray(K0, dtype=np.float64)
    B = center_matrix(KT) if centered else np.asarray(KT, dtype=np.float64)
    na = float(np.linalg.norm(A, ord="fro"))
    nb = float(np.linalg.norm(B, ord="fro"))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.sum(A * B) / (na * nb))


def _load_run_info(result_dir: Path) -> tuple[Path, list[str], list[str], dict]:
    run_json = json.loads((result_dir / "run.json").read_text())
    res_json = json.loads((result_dir / "results.json").read_text())
    # result_dir is embeddings/ppa_kernel/<run_name>/<config_subdir>
    cache_root = result_dir.parent / "cache"
    kernels = run_json["stages"]["kernels"]
    folds = run_json["spec"]["folds"]
    return cache_root, kernels, folds, res_json


def _verify_probe_lambda(cache_root: Path, kernel_key: str, expected_lam: float = 1000.0) -> tuple[float | None, list[str] | None]:
    k_done = json.loads((cache_root / "kernels" / kernel_key / "done.json").read_text())
    probe_key = k_done["spec"]["probe"]
    p_done = json.loads((cache_root / "probe" / probe_key / "done.json").read_text())
    lam = p_done["spec"].get("lambda")
    emb_key = p_done["spec"].get("embeddings")
    e_done = json.loads((cache_root / "embeddings" / emb_key / "done.json").read_text())
    pooling = e_done["spec"]["vectors"]["embedding"]["pooling"]
    if lam != expected_lam:
        raise ValueError(f"Kernel {kernel_key} uses probe.lambda={lam}, expected {expected_lam}")
    return lam, pooling


def compute_model_shift(label: str, pre_dir: Path, st_dir: Path, *, max_folds: int | None = None) -> dict:
    pre_cache, pre_k, pre_folds, pre_res = _load_run_info(pre_dir)
    st_cache, st_k, st_folds, st_res = _load_run_info(st_dir)
    if len(pre_k) != len(st_k):
        raise ValueError(f"{label}: fold count mismatch ({len(pre_k)} vs {len(st_k)})")
    if pre_folds != st_folds:
        raise ValueError(f"{label}: fold hash mismatch between pre and 3-stage")

    n_folds = min(len(pre_k), max_folds) if max_folds else len(pre_k)
    per_fold = []
    pre_pooling = None
    st_pooling = None
    for f_idx in range(n_folds):
        pk = pre_k[f_idx]
        sk = st_k[f_idx]
        _, pp = _verify_probe_lambda(pre_cache, pk, 1000.0)
        _, sp = _verify_probe_lambda(st_cache, sk, 1000.0)
        pre_pooling, st_pooling = pp, sp
        if pp != sp:
            raise ValueError(f"{label} fold {f_idx}: pooling mismatch ({pp} vs {sp})")

        K0_lora = np.load(pre_cache / "kernels" / pk / "lora.npy")
        KT_lora = np.load(st_cache / "kernels" / sk / "lora.npy")
        K0_probe = np.load(pre_cache / "kernels" / pk / "probe.npy")
        KT_probe = np.load(st_cache / "kernels" / sk / "probe.npy")
        if K0_lora.shape != KT_lora.shape or K0_probe.shape != KT_probe.shape:
            raise ValueError(f"{label} fold {f_idx}: shape mismatch")

        fold_metrics = {
            "fold": f_idx,
            "erank_lora_pre_raw": effective_rank(K0_lora, centered=False),
            "erank_lora_3st_raw": effective_rank(KT_lora, centered=False),
            "erank_lora_pre_ctr": effective_rank(K0_lora, centered=True),
            "erank_lora_3st_ctr": effective_rank(KT_lora, centered=True),
            "erank_probe_pre_raw": effective_rank(K0_probe, centered=False),
            "erank_probe_3st_raw": effective_rank(KT_probe, centered=False),
            "erank_probe_pre_ctr": effective_rank(K0_probe, centered=True),
            "erank_probe_3st_ctr": effective_rank(KT_probe, centered=True),
            "align_lora_raw": kernel_alignment(K0_lora, KT_lora, centered=False),
            "align_lora_ctr": kernel_alignment(K0_lora, KT_lora, centered=True),
            "align_probe_raw": kernel_alignment(K0_probe, KT_probe, centered=False),
            "align_probe_ctr": kernel_alignment(K0_probe, KT_probe, centered=True),
        }
        per_fold.append(fold_metrics)

    keys = [k for k in per_fold[0] if k != "fold"]
    agg = {}
    for k in keys:
        vals = np.array([row[k] for row in per_fold], dtype=np.float64)
        agg[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "folds": [float(v) for v in vals],
        }
    TARGETS = ("n_cells", "power_total", "max_at", "tns")
    return {
        "label": label,
        "pooling": pre_pooling,
        "n_folds": n_folds,
        "pre_dir": str(pre_dir),
        "st_dir": str(st_dir),
        "per_fold": per_fold,
        "agg": agg,
        "pre_r2t_macro": {
            v: float(np.mean([pre_res["summary"][v][t]["pooled"]["r2_t"] for t in TARGETS]))
            for v in ("probe", "lora_ntk", "entk")
        },
        "st_r2t_macro": {
            v: float(np.mean([st_res["summary"][v][t]["pooled"]["r2_t"] for t in TARGETS]))
            for v in ("probe", "lora_ntk", "entk")
        },
    }


def fmt_ms(entry: dict, dec: int = 2) -> str:
    return f"{entry['mean']:.{dec}f} +- {entry['std']:.{dec}f}"


def fmt_latex_ms(entry: dict, dec: int = 2) -> str:
    return f"${entry['mean']:.{dec}f} \\pm {entry['std']:.{dec}f}$"


def format_report(results: list[dict]) -> str:
    lines = [
        "=== NTK SHIFT & EFFECTIVE RANK METRICS (5-fold mean +- std, probe.lambda=1000.0) ===",
        "",
        "Model             | Pooling    | erank(K_lora) Pre     | erank(K_lora) 3-St    | erank(K_probe) Pre    | erank(K_probe) 3-St",
        "-" * 124,
    ]
    for r in results:
        a = r["agg"]
        pool = ",".join(r["pooling"] or [])
        lines.append(
            f"{r['label']:<17} | {pool:<10} | "
            f"{fmt_ms(a['erank_lora_pre_raw'], 2):<21} | {fmt_ms(a['erank_lora_3st_raw'], 2):<21} | "
            f"{fmt_ms(a['erank_probe_pre_raw'], 2):<21} | {fmt_ms(a['erank_probe_3st_raw'], 2)}"
        )

    lines += [
        "",
        "--- Centered Effective Rank (H K H) ---",
        "Model             | erank_c(K_lora) Pre   | erank_c(K_lora) 3-St  | erank_c(K_probe) Pre  | erank_c(K_probe) 3-St",
        "-" * 111,
    ]
    for r in results:
        a = r["agg"]
        lines.append(
            f"{r['label']:<17} | "
            f"{fmt_ms(a['erank_lora_pre_ctr'], 2):<21} | {fmt_ms(a['erank_lora_3st_ctr'], 2):<21} | "
            f"{fmt_ms(a['erank_probe_pre_ctr'], 2):<21} | {fmt_ms(a['erank_probe_3st_ctr'], 2)}"
        )

    lines += [
        "",
        "--- Kernel Alignment A(K_0, K_T) = <K_0, K_T>_F / (||K_0||_F ||K_T||_F) ---",
        "Model             | A_lora (raw)          | A_lora (centered)     | A_probe (raw)         | A_probe (centered)",
        "-" * 111,
    ]
    for r in results:
        a = r["agg"]
        lines.append(
            f"{r['label']:<17} | "
            f"{fmt_ms(a['align_lora_raw'], 4):<21} | {fmt_ms(a['align_lora_ctr'], 4):<21} | "
            f"{fmt_ms(a['align_probe_raw'], 4):<21} | {fmt_ms(a['align_probe_ctr'], 4)}"
        )

    lines += ["", "=== PER-FOLD DETAILS & PRETRAINED vs 3-STAGE POOLED MACRO R2_t ==="]
    for r in results:
        lines.append(f"\n[{r['label']}] pooling={r['pooling']}")
        lines.append(f"  pre_dir: {r['pre_dir']}")
        lines.append(f"  3st_dir: {r['st_dir']}")
        lines.append(f"  Macro R2_t (Pre):  {r['pre_r2t_macro']}")
        lines.append(f"  Macro R2_t (3-St): {r['st_r2t_macro']}")
        for row in r["per_fold"]:
            lines.append(
                f"  fold {row['fold']}: "
                f"erank_lora(pre={row['erank_lora_pre_raw']:.2f}, 3st={row['erank_lora_3st_raw']:.2f}, "
                f"pre_c={row['erank_lora_pre_ctr']:.2f}, 3st_c={row['erank_lora_3st_ctr']:.2f}) | "
                f"erank_probe(pre={row['erank_probe_pre_raw']:.2f}, 3st={row['erank_probe_3st_raw']:.2f}) | "
                f"A_lora(raw={row['align_lora_raw']:.4f}, ctr={row['align_lora_ctr']:.4f}) | "
                f"A_probe(raw={row['align_probe_raw']:.4f}, ctr={row['align_probe_ctr']:.4f})"
            )

    lines += ["", "=== LATEX SHIFT CELLS (5-fold mean +- std; raw & centered) ==="]
    for r in results:
        a = r["agg"]
        lines.append(
            f"% {r['label']}:\n"
            f"%   erank(K_lora): Pre={fmt_latex_ms(a['erank_lora_pre_raw'], 1)} (ctr {fmt_latex_ms(a['erank_lora_pre_ctr'], 1)}), "
            f"3-St={fmt_latex_ms(a['erank_lora_3st_raw'], 1)} (ctr {fmt_latex_ms(a['erank_lora_3st_ctr'], 1)})\n"
            f"%   erank(K_probe): Pre={fmt_latex_ms(a['erank_probe_pre_raw'], 1)} (ctr {fmt_latex_ms(a['erank_probe_pre_ctr'], 1)}), "
            f"3-St={fmt_latex_ms(a['erank_probe_3st_raw'], 1)} (ctr {fmt_latex_ms(a['erank_probe_3st_ctr'], 1)})\n"
            f"%   A_lora(K_0, K_T): raw={fmt_latex_ms(a['align_lora_raw'], 3)}, ctr={fmt_latex_ms(a['align_lora_ctr'], 3)}\n"
            f"%   A_probe(K_0, K_T): raw={fmt_latex_ms(a['align_probe_raw'], 3)}, ctr={fmt_latex_ms(a['align_probe_ctr'], 3)}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-pre", type=Path)
    ap.add_argument("--qwen-3st", type=Path)
    ap.add_argument("--dream-pre", type=Path)
    ap.add_argument("--dream-3st", type=Path)
    ap.add_argument("--diffucoder-pre", type=Path)
    ap.add_argument("--diffucoder-3st", type=Path)
    ap.add_argument("--out", type=Path, default=Path("ntk_shift_metrics_summary.txt"))
    ap.add_argument("--smoke-test", action="store_true", help="Run fold-0 self-alignment test on 3-stage Qwen.")
    args = ap.parse_args()

    if args.smoke_test:
        q3 = Path("embeddings/ppa_kernel/curriculum_3st_1ep_qwen/default__base.config=default.json__dataset.data_dir=datacir_511c3988__per_target__tune_lambda__lambda_grid=0.0001,0.001,0.01,0.1,1,10,100,1000,10000__center_kernel")
        res = [compute_model_shift("Qwen2.5-Coder-7B (smoke)", q3, q3, max_folds=1)]
        print(format_report(res))
        return 0

    pairs = [
        ("Qwen2.5-Coder-7B", args.qwen_pre, args.qwen_3st),
        ("Dream-Coder-7B", args.dream_pre, args.dream_3st),
        ("DiffuCoder-7B", args.diffucoder_pre, args.diffucoder_3st),
    ]
    for name, p0, pt in pairs:
        if p0 is None or pt is None:
            ap.error(f"Both pretrained and 3-stage dirs must be provided for {name}")
    results = [compute_model_shift(name, p0, pt) for name, p0, pt in pairs]
    report = format_report(results)
    args.out.write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
