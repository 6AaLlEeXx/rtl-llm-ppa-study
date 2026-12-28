"""Compute 5-fold pre-SFT -> post-SFT eNTK shift metrics on CPU (no GPU needed).

Reports (separately for Pre and 3-St checkpoints across Qwen2.5-Coder-7B [last_token/answer],
Dream-Coder-7B [all_mean], and DiffuCoder-7B [all_mean]):
  1. Effective Rank erank(K_lora) and erank(K_probe) (raw & centered H K H) for pre-SFT vs post-SFT,
     plus delta (post - pre), 5-fold mean +- std (ddof=0, matching repo convention).
  2. Kernel Alignment A(K_preSFT, K_postSFT) (raw & centered) for lora.npy and probe.npy,
     5-fold mean +- std (ddof=0).
  3. Readout ablation on post-SFT checkpoints: R2_t and Spearman rho (5-fold pooled + per-fold
     mean +- std) for probe, probe_ntk, lora_ntk, entk — per target and __macro__ — alongside
     pre-SFT eNTK/probe and (when available) SFT (MLP Head) and SFT+TabPFN reference scores.

Writes formatted summary to --out (default: ntk_sft_shift_summary.txt) and optional --out-json.

Usage:
    .venv/bin/python scripts/compute_ntk_sft_shift_metrics.py \\
        --sft-root embeddings/ppa_kernel_sft \\
        --out ntk_sft_shift_summary.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppa_kernel.inputs.targets import FORWARD  # noqa: E402
from ppa_kernel.regression.metrics import r2, spearman  # noqa: E402
from ppa_kernel.run.stages import ids_key  # noqa: E402

TARGETS = ("n_cells", "power_total", "max_at", "tns")
VARIANTS = ("probe", "probe_ntk", "lora_ntk", "entk")
MODEL_SPECS = (
    ("qwen", "Qwen2.5-Coder-7B", "answer", "Qwen2.5-Coder-7B-pretrained", "curriculum_3st_1ep_qwen"),
    ("dream", "Dream-Coder-7B", "all_mean", "Dream-Coder-v0-Base-7B-pretrained", "curriculum_3st_1ep_dream"),
    ("diffucoder", "DiffuCoder-7B", "all_mean", "DiffuCoder-7B-Base-pretrained", "curriculum_3st_1ep_diffucoder"),
)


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
    M = np.asarray(K, dtype=np.float64)
    M = center_matrix(M) if centered else 0.5 * (M + M.T)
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


def _auto_find_presft_dir(run_root: Path, expected_pool: str, expected_lam: float) -> Path:
    """Find the matching pre-SFT result directory with probe.lambda=expected_lam, center_kernel, 5 folds."""
    if not run_root.is_dir():
        raise FileNotFoundError(f"pre-SFT root does not exist: {run_root}")
    cache_root = run_root / "cache"
    matches: list[Path] = []
    for sub in sorted(run_root.iterdir()):
        if not sub.is_dir() or sub.name == "cache":
            continue
        rj = sub / "run.json"
        if not rj.is_file() or not (sub / "results.json").is_file():
            continue
        r = json.loads(rj.read_text())
        sp = r.get("spec", {})
        pt = sp.get("per_target") or {}
        if not (pt.get("enabled") and pt.get("center_kernel") and pt.get("tune_lambda")):
            continue
        kkeys = r.get("stages", {}).get("kernels", [])
        if len(kkeys) != 5:
            continue
        lams, pools = set(), set()
        complete = True
        for kk in kkeys:
            kd = cache_root / "kernels" / kk
            if not ((kd / "lora.npy").is_file() and (kd / "probe.npy").is_file() and (kd / "done.json").is_file()):
                complete = False
                break
            pk = json.loads((kd / "done.json").read_text())["spec"]["probe"]
            p_done = json.loads((cache_root / "probe" / pk / "done.json").read_text())
            lams.add(float(p_done["spec"].get("lambda")))
            ek = p_done["spec"]["embeddings"]
            e_done = json.loads((cache_root / "embeddings" / ek / "done.json").read_text())
            pools.add(tuple(e_done["spec"]["vectors"]["embedding"]["pooling"]))
        if complete and lams == {float(expected_lam)} and pools == {(expected_pool,)}:
            matches.append(sub)
    if not matches:
        raise FileNotFoundError(
            f"No complete 5-fold pre-SFT run found in {run_root} with "
            f"pooling={expected_pool!r}, probe.lambda={expected_lam}, per_target+tune_lambda+center_kernel"
        )
    # Prefer the newest match if multiple lambda grids exist, prioritizing 1e-4..1e4
    for m in matches:
        if "10000" in m.name:
            return m
    return sorted(matches, key=lambda p: (p / "run.json").stat().st_mtime)[-1]


def _agg_stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "folds": [float(x) for x in arr],
    }


def _load_target_transforms(results_json_path: Path) -> dict[str, str]:
    """Read targets.transforms mapping from a pre-SFT results.json file."""
    data = json.loads(results_json_path.read_text())
    return data["settings"]["kernel_config"]["targets"]["transforms"]


def _normalize_predictions_df(df: pd.DataFrame, transforms: dict[str, str]) -> pd.DataFrame:
    """Normalize wide-format pre-SFT predictions.csv into long format with true_t / pred_t."""
    if "variant" not in df.columns:
        id_cols = ["id", "fold", "target", "true"]
        missing = [c for c in (*id_cols, *VARIANTS) if c not in df.columns]
        if missing:
            raise ValueError(f"Wide-format predictions.csv is missing columns: {missing}")
        df = df.melt(
            id_vars=id_cols,
            value_vars=list(VARIANTS),
            var_name="variant",
            value_name="pred",
        )
    else:
        df = df.copy()

    if "true_t" not in df.columns or "pred_t" not in df.columns:
        true_t = np.empty(len(df), dtype=np.float64)
        pred_t = np.empty(len(df), dtype=np.float64)
        for t in df["target"].unique():
            if t not in transforms:
                raise ValueError(f"No transform configured for target {t!r} in {sorted(transforms)}")
            kind = transforms[t]
            if kind not in FORWARD:
                raise ValueError(f"Unknown transform {kind!r} for target {t!r}; expected one of {sorted(FORWARD)}")
            mask = (df["target"] == t).to_numpy()
            y = df.loc[mask, "true"].to_numpy(dtype=np.float64)
            p = df.loc[mask, "pred"].to_numpy(dtype=np.float64)
            if kind == "log10" and ((y <= 0).any() or (p <= 0).any()):
                raise ValueError(f"Target {t!r} uses log10 transform but contains values <= 0")
            fn = FORWARD[kind]
            true_t[mask] = fn(y)
            pred_t[mask] = fn(p)
        if "true_t" not in df.columns:
            df["true_t"] = true_t
        if "pred_t" not in df.columns:
            df["pred_t"] = pred_t
    return df


def _evaluate_oof_predictions(df: pd.DataFrame) -> dict:
    """Compute pooled & per-fold R2_t and Spearman rho for all variants and targets + __macro__."""
    out: dict = {}
    for v in VARIANTS:
        sub_v = df[df["variant"] == v]
        out[v] = {}
        for t in TARGETS:
            st = sub_v[sub_v["target"] == t]
            yt = st["true_t"].to_numpy(dtype=np.float64)
            pt = st["pred_t"].to_numpy(dtype=np.float64)
            y = st["true"].to_numpy(dtype=np.float64)
            p = st["pred"].to_numpy(dtype=np.float64)
            fold_r2, fold_rho = [], []
            for f in range(5):
                sf = st[st["fold"] == f]
                fold_r2.append(r2(sf["true_t"].to_numpy(dtype=np.float64), sf["pred_t"].to_numpy(dtype=np.float64)))
                fold_rho.append(spearman(sf["true"].to_numpy(dtype=np.float64), sf["pred"].to_numpy(dtype=np.float64)))
            out[v][t] = {
                "pooled_r2_t": r2(yt, pt),
                "pooled_rho": spearman(y, p),
                "fold_r2_t": _agg_stats(fold_r2),
                "fold_rho": _agg_stats(fold_rho),
            }
        # __macro__ across 4 targets (mean of pooled, and per-fold mean)
        macro_f_r2 = [float(np.mean([out[v][t]["fold_r2_t"]["folds"][f] for t in TARGETS])) for f in range(5)]
        macro_f_rho = [float(np.mean([out[v][t]["fold_rho"]["folds"][f] for t in TARGETS])) for f in range(5)]
        out[v]["__macro__"] = {
            "pooled_r2_t": float(np.mean([out[v][t]["pooled_r2_t"] for t in TARGETS])),
            "pooled_rho": float(np.mean([out[v][t]["pooled_rho"] for t in TARGETS])),
            "fold_r2_t": _agg_stats(macro_f_r2),
            "fold_rho": _agg_stats(macro_f_rho),
        }
    return out


def _load_optional_refs(m_tag: str, s_tag: str) -> dict[str, dict]:
    refs: dict[str, dict] = {}
    if m_tag == "qwen":
        lf_json = ROOT / "embeddings/late_fusion/summary_results.json"
        tab_json = ROOT / "embeddings/ppa_tabpfn_sft/summary_results.json"
        mlp_key = f"qwen_{s_tag}_r16_best__sft_head"
        tab_key = f"qwen_{s_tag}_r16_best__emb_only"
    else:
        lf_json = ROOT / "embeddings/late_fusion_allmean/summary_results.json"
        tab_json = ROOT / "embeddings/ppa_tabpfn_sft_allmean/summary_results.json"
        mlp_key = f"{m_tag}_{s_tag}_all_mean_r16_best__sft_head"
        tab_key = f"{m_tag}_{s_tag}_all_mean_r16_best__emb_only"

    if lf_json.is_file():
        d = json.loads(lf_json.read_text())["models"].get(mlp_key)
        if d:
            s = d["summary"]["__macro__"]
            refs["SFT_MLP"] = {
                "pooled_r2_t": float(s["pooled"]["r2_t"]),
                "pooled_rho": float(s["pooled"]["spearman"]),
                "std_r2_t": float(s["std"]["r2_t"]),
                "std_rho": float(s["std"]["spearman"]),
                "per_target_pooled_r2_t": {t: float(d["summary"][t]["pooled"]["r2_t"]) for t in TARGETS},
            }
    if tab_json.is_file():
        d = json.loads(tab_json.read_text())["models"].get(tab_key)
        if d:
            s = d["summary"]["transformed"]["__macro__"]
            refs["SFT_TabPFN"] = {
                "pooled_r2_t": float(s["pooled"]["r2_t"]),
                "pooled_rho": float(s["pooled"]["spearman"]),
                "std_r2_t": float(s["std"]["r2_t"]),
                "std_rho": float(s["std"]["spearman"]),
                "per_target_pooled_r2_t": {t: float(d["summary"]["transformed"][t]["pooled"]["r2_t"]) for t in TARGETS},
            }
    return refs


def compute_pair(
    m_tag: str,
    label: str,
    s_tag: str,
    expected_pool: str,
    presft_dir: Path,
    postsft_root: Path,
    expected_lam: float,
) -> dict:
    pre_cache = presft_dir.parent / "cache"
    pre_rj = json.loads((presft_dir / "run.json").read_text())
    pre_kkeys = pre_rj["stages"]["kernels"]
    pre_fold_hashes = pre_rj["spec"]["folds"]
    pre_transforms = _load_target_transforms(presft_dir / "results.json")
    pre_pred_df = _normalize_predictions_df(pd.read_csv(presft_dir / "predictions.csv"), pre_transforms)
    pre_metrics = _evaluate_oof_predictions(pre_pred_df)

    per_fold = []
    post_dfs = []
    for f in range(5):
        fdir = postsft_root / f"fold_{f}"
        done_p = fdir / "done.json"
        if not done_p.is_file():
            raise FileNotFoundError(f"Incomplete post-SFT fold (missing done.json): {fdir}")
        post_spec = json.loads(done_p.read_text())["spec"]
        if float(post_spec["probe_lambda"]) != float(expected_lam):
            raise ValueError(f"{fdir}: probe_lambda={post_spec['probe_lambda']} != {expected_lam}")
        if list(post_spec["pooling"]) != [expected_pool]:
            raise ValueError(f"{fdir}: pooling={post_spec['pooling']} != {[expected_pool]}")
        if post_spec["folds_val_md5"] != pre_fold_hashes[f]:
            raise ValueError(
                f"{fdir}: fold {f} val hash mismatch ({post_spec['folds_val_md5']} vs {pre_fold_hashes[f]})"
            )

        K_pre_lora = np.load(pre_cache / "kernels" / pre_kkeys[f] / "lora.npy")
        K_pre_probe = np.load(pre_cache / "kernels" / pre_kkeys[f] / "probe.npy")
        K_post_lora = np.load(fdir / "kernels" / "lora.npy")
        K_post_probe = np.load(fdir / "kernels" / "probe.npy")
        if K_pre_lora.shape != K_post_lora.shape or K_pre_probe.shape != K_post_probe.shape:
            raise ValueError(
                f"{label} ({s_tag}) fold {f}: kernel shape mismatch "
                f"lora={K_pre_lora.shape} vs {K_post_lora.shape}, probe={K_pre_probe.shape} vs {K_post_probe.shape}"
            )

        row = {
            "fold": f,
            "erank_lora_pre_raw": effective_rank(K_pre_lora, centered=False),
            "erank_lora_post_raw": effective_rank(K_post_lora, centered=False),
            "erank_lora_pre_ctr": effective_rank(K_pre_lora, centered=True),
            "erank_lora_post_ctr": effective_rank(K_post_lora, centered=True),
            "erank_probe_pre_raw": effective_rank(K_pre_probe, centered=False),
            "erank_probe_post_raw": effective_rank(K_post_probe, centered=False),
            "erank_probe_pre_ctr": effective_rank(K_pre_probe, centered=True),
            "erank_probe_post_ctr": effective_rank(K_post_probe, centered=True),
            "align_lora_raw": kernel_alignment(K_pre_lora, K_post_lora, centered=False),
            "align_lora_ctr": kernel_alignment(K_pre_lora, K_post_lora, centered=True),
            "align_probe_raw": kernel_alignment(K_pre_probe, K_post_probe, centered=False),
            "align_probe_ctr": kernel_alignment(K_pre_probe, K_post_probe, centered=True),
        }
        row["delta_erank_lora_raw"] = row["erank_lora_post_raw"] - row["erank_lora_pre_raw"]
        row["delta_erank_lora_ctr"] = row["erank_lora_post_ctr"] - row["erank_lora_pre_ctr"]
        row["delta_erank_probe_raw"] = row["erank_probe_post_raw"] - row["erank_probe_pre_raw"]
        row["delta_erank_probe_ctr"] = row["erank_probe_post_ctr"] - row["erank_probe_pre_ctr"]
        per_fold.append(row)

        df_f = pd.read_csv(fdir / "predictions.csv")
        assert ids_key(sorted(df_f[(df_f["variant"] == "probe") & (df_f["target"] == TARGETS[0])]["id"].tolist())) is not None
        post_dfs.append(df_f)

    post_pred_df = pd.concat(post_dfs, ignore_index=True)
    # Sanity check: exact same validation IDs across all 5 folds as pre-SFT
    for v in VARIANTS:
        for t in TARGETS:
            n_rows = len(post_pred_df[(post_pred_df["variant"] == v) & (post_pred_df["target"] == t)])
            if n_rows != 1247:
                raise RuntimeError(f"{label} ({s_tag}) {v}/{t}: expected 1247 OOF rows, got {n_rows}")
    post_metrics = _evaluate_oof_predictions(post_pred_df)

    metric_keys = [k for k in per_fold[0] if k != "fold"]
    agg = {k: _agg_stats([r[k] for r in per_fold]) for k in metric_keys}
    return {
        "model_tag": m_tag,
        "label": label,
        "stage": s_tag,
        "pooling": expected_pool,
        "presft_dir": str(presft_dir),
        "postsft_root": str(postsft_root),
        "per_fold": per_fold,
        "agg": agg,
        "pre_metrics": pre_metrics,
        "post_metrics": post_metrics,
        "refs": _load_optional_refs(m_tag, s_tag),
    }


def _ms(entry: dict, dec: int = 2) -> str:
    return f"{entry['mean']:.{dec}f} +- {entry['std']:.{dec}f}"


def _signed_ms(entry: dict, dec: int = 2) -> str:
    return f"{entry['mean']:+.{dec}f} +- {entry['std']:.{dec}f}"


def format_report(results: list[dict], expected_lam: float) -> str:
    lines = [
        f"=== PRE-SFT -> POST-SFT eNTK SHIFT SUMMARY (5-fold mean +- std [ddof=0], N=1,247, probe.lambda={expected_lam}) ===",
        "",
        "1. EFFECTIVE RANK erank(K) — RAW",
        f"{'Model / Stage':<26} | {'Pool':<8} | {'lora pre-SFT':<18} | {'lora post-SFT':<18} | {'d_lora':<18} | {'probe pre-SFT':<18} | {'probe post-SFT':<18}",
        "-" * 140,
    ]
    for r in results:
        a = r["agg"]
        nm = f"{r['label']} ({r['stage']})"
        lines.append(
            f"{nm:<26} | {r['pooling']:<8} | {_ms(a['erank_lora_pre_raw']):<18} | {_ms(a['erank_lora_post_raw']):<18} | "
            f"{_signed_ms(a['delta_erank_lora_raw']):<18} | {_ms(a['erank_probe_pre_raw']):<18} | {_ms(a['erank_probe_post_raw']):<18}"
        )

    lines += [
        "",
        "1b. EFFECTIVE RANK erank_c(H K H) — CENTERED",
        f"{'Model / Stage':<26} | {'Pool':<8} | {'lora pre-SFT':<18} | {'lora post-SFT':<18} | {'d_lora':<18} | {'probe pre-SFT':<18} | {'probe post-SFT':<18}",
        "-" * 140,
    ]
    for r in results:
        a = r["agg"]
        nm = f"{r['label']} ({r['stage']})"
        lines.append(
            f"{nm:<26} | {r['pooling']:<8} | {_ms(a['erank_lora_pre_ctr']):<18} | {_ms(a['erank_lora_post_ctr']):<18} | "
            f"{_signed_ms(a['delta_erank_lora_ctr']):<18} | {_ms(a['erank_probe_pre_ctr']):<18} | {_ms(a['erank_probe_post_ctr']):<18}"
        )

    lines += [
        "",
        "2. KERNEL ALIGNMENT A(K_preSFT, K_postSFT) = <K0, KT>_F / (||K0||_F ||KT||_F)",
        f"{'Model / Stage':<26} | {'Pool':<8} | {'A_lora (raw)':<18} | {'A_lora (centered)':<18} | {'A_probe (raw)':<18} | {'A_probe (centered)':<18}",
        "-" * 119,
    ]
    for r in results:
        a = r["agg"]
        nm = f"{r['label']} ({r['stage']})"
        lines.append(
            f"{nm:<26} | {r['pooling']:<8} | {_ms(a['align_lora_raw'], 4):<18} | {_ms(a['align_lora_ctr'], 4):<18} | "
            f"{_ms(a['align_probe_raw'], 4):<18} | {_ms(a['align_probe_ctr'], 4):<18}"
        )

    lines += [
        "",
        "3. READOUT ABLATION — MACRO 5-FOLD POOLED (per-fold std underneath / inline)",
        f"{'Model / Stage':<26} | {'Variant':<12} | {'pre-SFT R2_t':<18} | {'post-SFT R2_t':<18} | {'post-SFT rho':<18}",
        "-" * 102,
    ]
    for r in results:
        nm = f"{r['label']} ({r['stage']})"
        for v in VARIANTS:
            pm = r["pre_metrics"][v]["__macro__"]
            qm = r["post_metrics"][v]["__macro__"]
            pre_s = f"{pm['pooled_r2_t']:.4f} +- {pm['fold_r2_t']['std']:.4f}"
            post_r2 = f"{qm['pooled_r2_t']:.4f} +- {qm['fold_r2_t']['std']:.4f}"
            post_rh = f"{qm['pooled_rho']:.4f} +- {qm['fold_rho']['std']:.4f}"
            lines.append(f"{nm:<26} | {v:<12} | {pre_s:<18} | {post_r2:<18} | {post_rh:<18}")
        for rk in ("SFT_MLP", "SFT_TabPFN"):
            if rk in r["refs"]:
                ref = r["refs"][rk]
                post_r2 = f"{ref['pooled_r2_t']:.4f} +- {ref['std_r2_t']:.4f}"
                post_rh = f"{ref['pooled_rho']:.4f} +- {ref['std_rho']:.4f}"
                lines.append(f"{nm:<26} | {rk:<12} | {'-':<18} | {post_r2:<18} | {post_rh:<18}")
        lines.append("-" * 102)

    lines += ["", "3b. POST-SFT PER-TARGET POOLED R2_t / Spearman rho (per-fold std)"]
    for r in results:
        lines.append(f"\n[{r['label']} ({r['stage']}, {r['pooling']})]")
        for v in VARIANTS:
            cells = []
            for t in (*TARGETS, "__macro__"):
                m = r["post_metrics"][v][t]
                cells.append(f"{t}={m['pooled_r2_t']:.4f}({m['fold_r2_t']['std']:.4f})/{m['pooled_rho']:.4f}")
            lines.append(f"  post {v:<10s}: " + " | ".join(cells))
        for v in ("probe", "lora_ntk", "entk"):
            cells = []
            for t in (*TARGETS, "__macro__"):
                m = r["pre_metrics"][v][t]
                cells.append(f"{t}={m['pooled_r2_t']:.4f}({m['fold_r2_t']['std']:.4f})/{m['pooled_rho']:.4f}")
            lines.append(f"  pre  {v:<10s}: " + " | ".join(cells))

    lines += ["", "4. PER-FOLD KERNEL SHIFT DETAILS"]
    for r in results:
        lines.append(f"\n[{r['label']} ({r['stage']}, {r['pooling']})]")
        lines.append(f"  presft_dir:   {r['presft_dir']}")
        lines.append(f"  postsft_root: {r['postsft_root']}")
        for row in r["per_fold"]:
            lines.append(
                f"  fold {row['fold']}: "
                f"erank_lora({row['erank_lora_pre_raw']:.2f}->{row['erank_lora_post_raw']:.2f}, "
                f"ctr {row['erank_lora_pre_ctr']:.2f}->{row['erank_lora_post_ctr']:.2f}) | "
                f"erank_probe({row['erank_probe_pre_raw']:.2f}->{row['erank_probe_post_raw']:.2f}) | "
                f"A_lora(raw={row['align_lora_raw']:.4f}, ctr={row['align_lora_ctr']:.4f}) | "
                f"A_probe(raw={row['align_probe_raw']:.4f}, ctr={row['align_probe_ctr']:.4f})"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presft-root", type=Path, default=Path("embeddings/ppa_kernel"))
    ap.add_argument("--sft-root", type=Path, default=Path("embeddings/ppa_kernel_sft"))
    ap.add_argument("--probe-lambda", type=float, default=1000.0)
    ap.add_argument("--models", nargs="+", default=["qwen", "dream", "diffucoder"], choices=("qwen", "dream", "diffucoder"))
    ap.add_argument("--stages", nargs="+", default=["pre", "3st"], choices=("pre", "3st"))
    ap.add_argument("--out", type=Path, default=Path("ntk_sft_shift_summary.txt"))
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    spec_by_tag = {s[0]: s for s in MODEL_SPECS}
    results = []
    for m_tag in args.models:
        _, label, pool, pre_dir_name, st_dir_name = spec_by_tag[m_tag]
        for s_tag in args.stages:
            run_name = pre_dir_name if s_tag == "pre" else st_dir_name
            presft_dir = _auto_find_presft_dir(args.presft_root / run_name, pool, args.probe_lambda)
            postsft_root = args.sft_root / f"{m_tag}_{s_tag}_{pool}"
            print(f"[compute] {label} ({s_tag}, {pool}) | pre={presft_dir.name} | post={postsft_root}", flush=True)
            results.append(compute_pair(m_tag, label, s_tag, pool, presft_dir, postsft_root, args.probe_lambda))

    report = format_report(results, args.probe_lambda)
    args.out.write_text(report)
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(results, indent=2))
    print("\n" + report)
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
