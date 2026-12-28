"""Generate publication-ready 2x3 (or 2x4) scatter plots for leak-free late fusion OOF predictions.

Strictly CPU-only: sets ``CUDA_VISIBLE_DEVICES=""`` before any imports and reads only saved
5-fold pooled OOF CSV files under ``embeddings/late_fusion/`` (no model inference or retraining).

Examples::

    python scripts/plot_late_fusion_scatter.py
    python scripts/plot_late_fusion_scatter.py --fusion-mode best_per_target
    python scripts/plot_late_fusion_scatter.py --fusion-mode both --include-cells
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

DEFAULT_LATE_FUSION_DIR = Path("embeddings/late_fusion")
DEFAULT_OUT_DIR = Path("figures")

BASE_TARGETS = ("power_total", "max_at", "tns")
ALL_TARGETS = ("power_total", "max_at", "tns", "n_cells")

TARGET_META = {
    "power_total": {
        "title": "Total power",
        "xlabel": "True total power",
        "scale": "log",
    },
    "max_at": {
        "title": "Max arrival time",
        "xlabel": "True max arrival time",
        "scale": "log",
    },
    "tns": {
        "title": "TNS",
        "xlabel": "True TNS",
        "scale": "symlog",
    },
    "n_cells": {
        "title": "Cell count",
        "xlabel": "True cell count",
        "scale": "log",
    },
}

METHOD_SUBDIRS = {
    "yosys_only": "yosys_only",
    "tabpfn9": "qwen_3st_yosys+emb__stack9_tabpfn",
    "ridge2": "qwen_3st_yosys+emb__ridge2",
}

METHOD_DISPLAY = {
    "yosys_only": "Yosys Only",
    "tabpfn9": "Qwen (3-St) TabPFN-9",
    "ridge2": "Qwen (3-St) Ridge2",
}

METHOD_TAG = {
    "tabpfn9": "TabPFN-9",
    "ridge2": "Ridge2",
}

BEST_PER_TARGET_MAP = {
    "power_total": "ridge2",
    "max_at": "tabpfn9",
    "tns": "ridge2",
    "n_cells": "ridge2",
}

# Reference (R^2_t, Spearman rho) in transformed target space for verification.
REFERENCE_METRICS: dict[str, dict[str, tuple[float, float]]] = {
    "yosys_only": {
        "power_total": (0.8908, 0.9264),
        "max_at": (0.7356, 0.7237),
        "tns": (0.6642, 0.8073),
    },
    "tabpfn9": {
        "power_total": (0.8881, 0.9236),
        "max_at": (0.6512, 0.8391),
        "tns": (0.7005, 0.8349),
    },
    "ridge2": {
        "power_total": (0.8957, 0.9303),
        "max_at": (0.6002, 0.7603),
        "tns": (0.7173, 0.8447),
    },
}

QUANTILE_COL_PAIRS = (("q10", "q90"), ("pred_q10", "pred_q90"))
COLOR_YOSYS = "#8c969e"
COLOR_FUSION = "#b84a39"
METRIC_TOLERANCE = 0.002


def _ranks(x: np.ndarray) -> np.ndarray:
    """Compute average ranks for Spearman correlation (matches ``ppa_kernel.regression.metrics``)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return sums[inv] / counts[inv]


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation coefficient."""
    rx = _ranks(np.asarray(y_true, dtype=np.float64))
    ry = _ranks(np.asarray(y_pred, dtype=np.float64))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_tot = float(((yt - np.mean(yt)) ** 2).sum())
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - float(((yt - yp) ** 2).sum()) / ss_tot


def load_predictions(late_fusion_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    """Load saved 5-fold OOF predictions strictly from disk (raises if any file is missing)."""
    missing: list[Path] = []
    paths: dict[str, Path] = {}
    for key, subdir in METHOD_SUBDIRS.items():
        p = late_fusion_dir / subdir / "predictions.csv"
        paths[key] = p
        if not p.is_file():
            missing.append(p)
    if missing:
        msg = "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required saved 5-fold OOF prediction file(s); refusing to run training:\n" + msg
        )

    dfs = {key: pd.read_csv(path) for key, path in paths.items()}
    return dfs, paths


def detect_quantile_columns(df: pd.DataFrame) -> tuple[str, str] | None:
    """Return ``(q10_col, q90_col)`` if present in ``df``, else ``None``."""
    for lo_col, hi_col in QUANTILE_COL_PAIRS:
        if lo_col in df.columns and hi_col in df.columns:
            return lo_col, hi_col
    return None


def extract_target_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Filter and deterministically sort one target's OOF predictions by ``(fold, id)``."""
    sub = df[df["target"] == target].copy()
    if sub.empty:
        raise RuntimeError(f"Target {target!r} not found in predictions dataframe")
    return sub.sort_values(["fold", "id"]).reset_index(drop=True)


def verify_and_print_metrics(
    dfs: dict[str, pd.DataFrame],
    paths: dict[str, Path],
    targets: tuple[str, ...],
) -> None:
    """Compute transformed-space metrics, print verification table, and warn on > 0.002 drift."""
    print("\n=== OOF Metric Verification (Transformed Target Space, N=1,247) ===")
    header = (
        f"{'Method':24s} {'Target':12s} {'N':>5s}  "
        f"{'R2_t':>8s} {'Ref_R2_t':>8s}  {'Rho':>8s} {'Ref_Rho':>8s}  {'Status'}"
    )
    print(header)
    print("-" * len(header))

    warnings_found: list[str] = []
    for method_key in ("yosys_only", "tabpfn9", "ridge2"):
        df = dfs[method_key]
        disp = METHOD_DISPLAY[method_key]
        for target in targets:
            sub = extract_target_frame(df, target)
            r2_t = r2_score(sub["true_t"].to_numpy(), sub["pred_t"].to_numpy())
            rho = spearman_rho(sub["true_t"].to_numpy(), sub["pred_t"].to_numpy())
            ref = REFERENCE_METRICS.get(method_key, {}).get(target)
            if ref is not None:
                ref_r2, ref_rho = ref
                d_r2 = abs(r2_t - ref_r2)
                d_rho = abs(rho - ref_rho)
                ok = (d_r2 <= METRIC_TOLERANCE) and (d_rho <= METRIC_TOLERANCE)
                status = "OK" if ok else f"WARN (dR2={d_r2:.4f}, dRho={d_rho:.4f})"
                if not ok:
                    warnings_found.append(
                        f"{disp} / {target}: computed (R2_t={r2_t:.4f}, rho={rho:.4f}) vs "
                        f"ref (R2_t={ref_r2:.4f}, rho={ref_rho:.4f}); "
                        f"file={paths[method_key]}, cols={list(df.columns)}"
                    )
                print(
                    f"{disp:24s} {target:12s} {len(sub):5d}  "
                    f"{r2_t:8.4f} {ref_r2:8.4f}  {rho:8.4f} {ref_rho:8.4f}  {status}"
                )
            else:
                print(
                    f"{disp:24s} {target:12s} {len(sub):5d}  "
                    f"{r2_t:8.4f} {'—':>8s}  {rho:8.4f} {'—':>8s}  N/A"
                )

    if warnings_found:
        print("\n[WARNING] Metric discrepancy > 0.002 detected:")
        for w in warnings_found:
            print(f"  * {w}")
    else:
        print("\n[OK] All computed metrics match reference values within <= 0.002.")


def _compute_axis_limits(
    scale: str,
    arrays: list[np.ndarray],
) -> tuple[float, float]:
    """Compute synchronized square axis limits across all points in a column."""
    vals = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if scale == "log":
        pos = vals[vals > 0]
        lo_log = float(np.log10(pos.min()))
        hi_log = float(np.log10(pos.max()))
        pad = 0.06 * max(hi_log - lo_log, 0.5)
        return 10.0 ** (lo_log - pad), 10.0 ** (hi_log + pad)

    if scale == "symlog":
        v_min = float(vals.min())
        v_max = float(vals.max())
        # TNS is non-positive (<= 0); expand negative side multiplicatively and give small margin above 0.
        lo = v_min * 1.35 if v_min < 0 else -1.0
        hi = max(0.0, v_max) + 0.35
        return lo, hi

    v_min, v_max = float(vals.min()), float(vals.max())
    pad = 0.05 * max(v_max - v_min, 1e-6)
    return v_min - pad, v_max + pad


def _format_symlog_ticks(ax: plt.Axes, lo: float, hi: float) -> None:
    """Apply clean negative-decade ticks for non-positive TNS symlog axes."""
    ticks = [0.0]
    mag = 1.0
    while -mag >= lo * 0.95:
        ticks.append(-mag)
        mag *= 10.0
    ticks = sorted(ticks)

    def _fmt(val: float, _pos: int) -> str:
        if val == 0:
            return "0"
        av = abs(val)
        if av >= 1000:
            return f"$-10^{{{int(round(np.log10(av)))}}}$"
        if av >= 1:
            return f"$-{int(round(av))}$"
        return f"{val:g}"

    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt))


def _configure_axes_scale(ax: plt.Axes, scale: str, lim: tuple[float, float]) -> None:
    """Apply log or symlog scale and synchronized limits to both axes."""
    if scale == "log":
        ax.set_xscale("log")
        ax.set_yscale("log")
    elif scale == "symlog":
        ax.set_xscale("symlog", linthresh=1.0, linscale=0.5, base=10)
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.5, base=10)
        _format_symlog_ticks(ax, lim[0], lim[1])
    ax.set_xlim(lim)
    ax.set_ylim(lim)


def _sample_ci_indices(n: int, k: int = 40, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=min(k, n), replace=False))


def make_scatter_figure(
    dfs: dict[str, pd.DataFrame],
    fusion_mode: str,
    targets: tuple[str, ...],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Render and save PDF + PNG scatter grid for ``fusion_mode`` ('tabpfn9' or 'best_per_target')."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_cols = len(targets)
    figsize = (10.5, 6.2) if n_cols == 3 else (13.8, 6.2)
    fig, axes = plt.subplots(2, n_cols, figsize=figsize, sharex="col")
    if n_cols == 1:
        axes = axes[:, None]

    q_cols_yosys = detect_quantile_columns(dfs["yosys_only"])
    q_cols_tabpfn = detect_quantile_columns(dfs["tabpfn9"])
    q_cols_ridge = detect_quantile_columns(dfs["ridge2"])
    any_quantiles = any(q is not None for q in (q_cols_yosys, q_cols_tabpfn, q_cols_ridge))

    for col_idx, target in enumerate(targets):
        meta = TARGET_META[target]
        scale = meta["scale"]

        df_yos = extract_target_frame(dfs["yosys_only"], target)
        fusion_key = "tabpfn9" if fusion_mode == "tabpfn9" else BEST_PER_TARGET_MAP[target]
        df_fus = extract_target_frame(dfs[fusion_key], target)

        if not (df_yos["id"].equals(df_fus["id"]) and df_yos["fold"].equals(df_fus["fold"])):
            raise RuntimeError(f"Design ID/fold misalignment for target {target!r}")

        x_true = df_yos["true"].to_numpy(dtype=np.float64)
        y_yos = df_yos["pred"].to_numpy(dtype=np.float64)
        y_fus = df_fus["pred"].to_numpy(dtype=np.float64)

        xt = df_yos["true_t"].to_numpy(dtype=np.float64)
        yt_yos = df_yos["pred_t"].to_numpy(dtype=np.float64)
        yt_fus = df_fus["pred_t"].to_numpy(dtype=np.float64)

        lim = _compute_axis_limits(scale, [x_true, y_yos, y_fus])
        ci_idx = _sample_ci_indices(len(x_true), k=40, seed=42) if any_quantiles else None

        row_specs = [
            (0, y_yos, yt_yos, df_yos, q_cols_yosys, COLOR_YOSYS, None),
            (
                1,
                y_fus,
                yt_fus,
                df_fus,
                q_cols_tabpfn if fusion_key == "tabpfn9" else q_cols_ridge,
                COLOR_FUSION,
                METHOD_TAG[fusion_key] if fusion_mode == "best_per_target" else None,
            ),
        ]

        for row_idx, y_pred, yt_pred, df_row, q_cols, color, method_tag in row_specs:
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("white")
            ax.grid(True, which="major", linestyle=":", linewidth=0.5, color="#d0d4d8", zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#444444")
            ax.spines["bottom"].set_color("#444444")
            ax.tick_params(colors="#222222", length=3.5, width=0.7)

            ax.scatter(
                x_true,
                y_pred,
                s=12,
                color=color,
                alpha=0.45,
                edgecolors="none",
                zorder=2,
            )

            if ci_idx is not None and q_cols is not None:
                lo_c, hi_c = q_cols
                q_lo = df_row[lo_c].to_numpy(dtype=np.float64)[ci_idx]
                q_hi = df_row[hi_c].to_numpy(dtype=np.float64)[ci_idx]
                yerr = np.vstack([np.maximum(0.0, y_pred[ci_idx] - q_lo), np.maximum(0.0, q_hi - y_pred[ci_idx])])
                ax.errorbar(
                    x_true[ci_idx],
                    y_pred[ci_idx],
                    yerr=yerr,
                    fmt="none",
                    ecolor=color,
                    elinewidth=0.75,
                    capsize=1.5,
                    alpha=0.65,
                    zorder=2.5,
                )

            _configure_axes_scale(ax, scale, lim)
            ax.plot(lim, lim, linestyle="--", linewidth=1.0, color="black", zorder=3)

            rho = spearman_rho(xt, yt_pred)
            r2_t = r2_score(xt, yt_pred)
            ax.text(
                0.04,
                0.95,
                f"Spearman $\\rho$ = {rho:.4f}\n$R^2_t$ = {r2_t:.4f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8.6,
                color="#111111",
                zorder=4,
            )

            if method_tag is not None:
                ax.text(
                    0.96,
                    0.05,
                    method_tag,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#444444",
                    zorder=4,
                )

            if row_idx == 0:
                ax.set_title(meta["title"], fontweight="bold", pad=7)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(meta["xlabel"], labelpad=5)

            if col_idx == 0:
                ylabel = (
                    "Yosys (Post-Synth.)\npredicted"
                    if row_idx == 0
                    else "Yosys + Qwen2.5-Coder\n(Late Fusion) predicted"
                )
                ax.set_ylabel(ylabel, labelpad=6)

    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_4targets" if n_cols == 4 else ""
    stem = f"late_fusion_scatter_{fusion_mode}{suffix}"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Plot 5-fold pooled OOF scatter plots (CPU-only, saved artifacts only)."
    )
    ap.add_argument(
        "--late-fusion-dir",
        type=Path,
        default=DEFAULT_LATE_FUSION_DIR,
        help="Directory holding yosys_only and qwen_3st_yosys+emb__* OOF predictions",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for .pdf and .png figures (default: figures/)",
    )
    ap.add_argument(
        "--fusion-mode",
        choices=("tabpfn9", "best_per_target", "both"),
        default="tabpfn9",
        help="Bottom-row late fusion method: unified TabPFN-9, best_per_target, or both (default: tabpfn9)",
    )
    ap.add_argument(
        "--include-cells",
        action="store_true",
        help="Include n_cells as a 4th column (2x4 grid)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    targets = ALL_TARGETS if args.include_cells else BASE_TARGETS

    dfs, paths = load_predictions(args.late_fusion_dir)
    print("[info] Loaded saved 5-fold OOF prediction CSVs (CPU-only):")
    for k, p in paths.items():
        q_cols = detect_quantile_columns(dfs[k])
        print(f"  - {k:10s}: {p} | cols={list(dfs[k].columns)} | quantiles={q_cols}")
    if all(detect_quantile_columns(dfs[k]) is None for k in paths):
        print("[info] Quantile columns (q10/q90) absent in saved CSVs -> skipping 10-90% error bars.")

    verify_and_print_metrics(dfs, paths, targets)

    modes = ("tabpfn9", "best_per_target") if args.fusion_mode == "both" else (args.fusion_mode,)
    for mode in modes:
        pdf_path, png_path = make_scatter_figure(dfs, mode, targets, args.out_dir)
        print(f"[saved] ({mode}) {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
