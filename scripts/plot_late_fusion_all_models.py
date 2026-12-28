"""Generate three publication-ready multi-model late fusion figure variants (CPU-only).

Strictly CPU-only: sets ``CUDA_VISIBLE_DEVICES=""`` before any imports and reads only saved
5-fold pooled OOF CSV files (no model inference or retraining).

Variants saved into ``figures/`` (PDF + 300-DPI PNG):
1. ``late_fusion_allmodels_compact4x3`` (or ``compact4x4`` with ``--include-cells``)
2. ``late_fusion_allmodels_overlay3x3`` (or ``overlay3x4`` with ``--include-cells``)
3. ``late_fusion_allmodels_error_cdf`` (1x3, or 1x4 with ``--include-cells``)

Examples::

    CUDA_VISIBLE_DEVICES="" python scripts/plot_late_fusion_all_models.py
    CUDA_VISIBLE_DEVICES="" python scripts/plot_late_fusion_all_models.py --include-cells
    CUDA_VISIBLE_DEVICES="" python scripts/plot_late_fusion_all_models.py --fusion-mode best_per_target
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

try:
    from .plot_late_fusion_scatter import (
        BASE_TARGETS,
        TARGET_META,
        _compute_axis_limits,
        _configure_axes_scale,
        extract_target_frame,
        r2_score,
        spearman_rho,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plot_late_fusion_scatter import (  # type: ignore[no-redef]
        BASE_TARGETS,
        TARGET_META,
        _compute_axis_limits,
        _configure_axes_scale,
        extract_target_frame,
        r2_score,
        spearman_rho,
    )

# Match table order: cell count, total power, max arrival time, TNS.
ALL_TARGETS = ("n_cells", "power_total", "max_at", "tns")

DEFAULT_LF_DIR = Path("embeddings/late_fusion")
DEFAULT_LF_ALLMEAN_DIR = Path("embeddings/late_fusion_allmean")
DEFAULT_OUT_DIR = Path("figures")

MODEL_KEYS = ("yosys_only", "qwen", "dream", "diffucoder")
FUSION_KEYS = ("qwen", "dream", "diffucoder")

MODEL_DISPLAY = {
    "yosys_only": "Yosys Only",
    "qwen": "Qwen (3-St)",
    "dream": "Dream (3-St)",
    "diffucoder": "DiffuCoder (3-St)",
}

MODEL_SHORT = {
    "yosys_only": "Yosys",
    "qwen": "Qwen",
    "dream": "Dream",
    "diffucoder": "DiffuCoder",
}

# High-contrast unified palette: gray baseline + red / acid green / sky blue fusion models.
MODEL_COLORS = {
    "yosys_only": "#6e7681",
    "qwen": "#d92b2b",
    "dream": "#12b836",
    "diffucoder": "#0088d1",
}

# Baseline dashed; all 3 fusion models use equal solid lines.
CDF_LINESTYLES = {
    "yosys_only": "--",
    "qwen": "-",
    "dream": "-",
    "diffucoder": "-",
}

METHOD_TAG = {
    "tabpfn9": "TabPFN-9",
    "ridge2": "Ridge2",
}


def _apply_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.8,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, color="#d0d4d8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(colors="#222222", length=3.2, width=0.65)


def load_all_predictions(
    lf_dir: Path,
    lf_allmean_dir: Path,
) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], Path]]:
    """Load saved 5-fold pooled OOF predictions for Yosys and all 3 models (TabPFN-9 + Ridge2)."""
    spec = {
        ("yosys_only", "yosys_only"): lf_dir / "yosys_only" / "predictions.csv",
        ("qwen", "tabpfn9"): lf_dir / "qwen_3st_yosys+emb__stack9_tabpfn" / "predictions.csv",
        ("qwen", "ridge2"): lf_dir / "qwen_3st_yosys+emb__ridge2" / "predictions.csv",
        ("dream", "tabpfn9"): lf_allmean_dir / "dream_3st_yosys+emb__stack9_tabpfn" / "predictions.csv",
        ("dream", "ridge2"): lf_allmean_dir / "dream_3st_yosys+emb__ridge2" / "predictions.csv",
        ("diffucoder", "tabpfn9"): lf_allmean_dir / "diffucoder_3st_yosys+emb__stack9_tabpfn" / "predictions.csv",
        ("diffucoder", "ridge2"): lf_allmean_dir / "diffucoder_3st_yosys+emb__ridge2" / "predictions.csv",
    }
    missing = [p for p in spec.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required saved 5-fold OOF prediction file(s):\n"
            + "\n".join(f"  - {p}" for p in missing)
        )
    dfs = {k: pd.read_csv(p) for k, p in spec.items()}
    return dfs, spec


def verify_alignment_and_metrics(
    dfs: dict[tuple[str, str], pd.DataFrame],
    targets: tuple[str, ...],
) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Verify (fold, id, true_t) alignment across all CSVs and print transformed (R2_t, Spearman rho)."""
    metrics: dict[tuple[str, str, str], tuple[float, float]] = {}
    ordered_methods = [
        ("yosys_only", "yosys_only", "Yosys Only"),
        ("qwen", "tabpfn9", "Qwen (3-St) TabPFN-9"),
        ("qwen", "ridge2", "Qwen (3-St) Ridge2"),
        ("dream", "tabpfn9", "Dream (3-St) TabPFN-9"),
        ("dream", "ridge2", "Dream (3-St) Ridge2"),
        ("diffucoder", "tabpfn9", "DiffuCoder (3-St) TabPFN-9"),
        ("diffucoder", "ridge2", "DiffuCoder (3-St) Ridge2"),
    ]

    for target in targets:
        ref = extract_target_frame(dfs[("yosys_only", "yosys_only")], target)
        for m_key, var_key, _ in ordered_methods:
            sub = extract_target_frame(dfs[(m_key, var_key)], target)
            if not (sub["id"].equals(ref["id"]) and sub["fold"].equals(ref["fold"])):
                raise RuntimeError(f"ID/fold misalignment for ({m_key}, {var_key}) on target {target!r}")
            if not np.allclose(sub["true_t"].to_numpy(), ref["true_t"].to_numpy(), rtol=1e-7, atol=1e-7):
                raise RuntimeError(f"true_t mismatch for ({m_key}, {var_key}) on target {target!r}")
            r2_t = r2_score(sub["true_t"].to_numpy(), sub["pred_t"].to_numpy())
            rho = spearman_rho(sub["true_t"].to_numpy(), sub["pred_t"].to_numpy())
            metrics[(m_key, var_key, target)] = (r2_t, rho)

    print("\n=== OOF Verification (Transformed Target Space, N=1,247) ===")
    header = f"{'Method':28s} {'Target':12s} {'N':>5s}  {'R2_t':>8s}  {'Rho':>8s}"
    print(header)
    print("-" * len(header))
    for m_key, var_key, disp in ordered_methods:
        for target in targets:
            n_rows = len(extract_target_frame(dfs[(m_key, var_key)], target))
            r2_t, rho = metrics[(m_key, var_key, target)]
            print(f"{disp:28s} {target:12s} {n_rows:5d}  {r2_t:8.4f}  {rho:8.4f}")
    print("[OK] All design IDs, folds, and true_t values are strictly aligned across all files.")
    return metrics


def _resolve_variant_for_model(
    model_key: str,
    target: str,
    fusion_mode: str,
    metrics: dict[tuple[str, str, str], tuple[float, float]],
) -> str:
    if model_key == "yosys_only":
        return "yosys_only"
    if fusion_mode == "tabpfn9":
        return "tabpfn9"
    r2_tab, _ = metrics[(model_key, "tabpfn9", target)]
    r2_rid, _ = metrics[(model_key, "ridge2", target)]
    return "tabpfn9" if r2_tab >= r2_rid else "ridge2"


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def make_compact_grid(
    dfs: dict[tuple[str, str], pd.DataFrame],
    metrics: dict[tuple[str, str, str], tuple[float, float]],
    fusion_mode: str,
    targets: tuple[str, ...],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Variant 1: Compact 4x3 (or 4x4) scatter grid for Yosys + all 3 models."""
    _apply_rcparams()
    n_rows, n_cols = len(MODEL_KEYS), len(targets)
    figsize = (9.6, 6.7) if n_cols == 3 else (12.4, 6.7)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex="col")
    if n_cols == 1:
        axes = axes[:, None]

    for col_idx, target in enumerate(targets):
        meta = TARGET_META[target]
        scale = meta["scale"]
        frames = {}
        var_chosen = {}
        for m_key in MODEL_KEYS:
            v_key = _resolve_variant_for_model(m_key, target, fusion_mode, metrics)
            var_chosen[m_key] = v_key
            frames[m_key] = extract_target_frame(dfs[(m_key, v_key)], target)

        x_true = frames["yosys_only"]["true"].to_numpy(dtype=np.float64)
        lim = _compute_axis_limits(
            scale,
            [x_true] + [frames[m]["pred"].to_numpy(dtype=np.float64) for m in MODEL_KEYS],
        )

        for row_idx, m_key in enumerate(MODEL_KEYS):
            ax = axes[row_idx, col_idx]
            _style_axis(ax)
            df_row = frames[m_key]
            y_pred = df_row["pred"].to_numpy(dtype=np.float64)
            r2_t, rho = metrics[(m_key, var_chosen[m_key], target)]

            ax.scatter(
                x_true,
                y_pred,
                s=7,
                color=MODEL_COLORS[m_key],
                alpha=0.45,
                edgecolors="none",
                rasterized=True,
                zorder=2,
            )
            _configure_axes_scale(ax, scale, lim)
            ax.plot(lim, lim, linestyle="--", linewidth=0.9, color="black", zorder=3)

            ax.text(
                0.04,
                0.95,
                f"$\\rho$ = {rho:.4f}\n$R^2_t$ = {r2_t:.4f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.6,
                color="#111111",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.2},
                zorder=4,
            )

            if fusion_mode == "best_per_target" and m_key != "yosys_only":
                ax.text(
                    0.96,
                    0.05,
                    METHOD_TAG[var_chosen[m_key]],
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold",
                    color="#444444",
                    zorder=4,
                )

            if row_idx == 0:
                ax.set_title(meta["title"], fontweight="bold", pad=5)
            if row_idx < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(meta["xlabel"], labelpad=4)

            if col_idx == 0:
                ax.set_ylabel(f"{MODEL_DISPLAY[m_key]}\npredicted", labelpad=4)

    fig.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.08, wspace=0.22, hspace=0.12)
    mode_suffix = "" if fusion_mode == "tabpfn9" else f"_{fusion_mode}"
    stem = f"late_fusion_allmodels_compact{n_rows}x{n_cols}{mode_suffix}"
    return _save_figure(fig, out_dir, stem)


def make_overlay_grid(
    dfs: dict[tuple[str, str], pd.DataFrame],
    metrics: dict[tuple[str, str, str], tuple[float, float]],
    fusion_mode: str,
    targets: tuple[str, ...],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Variant 2: 3x3 (or 3x4) overlay grid with faint Yosys dots underneath each fusion model."""
    _apply_rcparams()
    n_rows, n_cols = len(FUSION_KEYS), len(targets)
    figsize = (9.6, 5.4) if n_cols == 3 else (12.4, 5.4)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex="col")
    if n_cols == 1:
        axes = axes[:, None]

    for col_idx, target in enumerate(targets):
        meta = TARGET_META[target]
        scale = meta["scale"]
        df_yos = extract_target_frame(dfs[("yosys_only", "yosys_only")], target)
        r2_yos, rho_yos = metrics[("yosys_only", "yosys_only", target)]

        frames = {}
        var_chosen = {}
        for m_key in FUSION_KEYS:
            v_key = _resolve_variant_for_model(m_key, target, fusion_mode, metrics)
            var_chosen[m_key] = v_key
            frames[m_key] = extract_target_frame(dfs[(m_key, v_key)], target)

        x_true = df_yos["true"].to_numpy(dtype=np.float64)
        y_yos = df_yos["pred"].to_numpy(dtype=np.float64)
        lim = _compute_axis_limits(
            scale,
            [x_true, y_yos] + [frames[m]["pred"].to_numpy(dtype=np.float64) for m in FUSION_KEYS],
        )

        for row_idx, m_key in enumerate(FUSION_KEYS):
            ax = axes[row_idx, col_idx]
            _style_axis(ax)
            y_fus = frames[m_key]["pred"].to_numpy(dtype=np.float64)
            r2_fus, rho_fus = metrics[(m_key, var_chosen[m_key], target)]
            d_r2 = r2_fus - r2_yos
            d_rho = rho_fus - rho_yos

            ax.scatter(
                x_true,
                y_yos,
                s=5,
                color="#b0b6bc",
                alpha=0.20,
                edgecolors="none",
                rasterized=True,
                zorder=1.5,
            )
            ax.scatter(
                x_true,
                y_fus,
                s=8,
                color=MODEL_COLORS[m_key],
                alpha=0.45,
                edgecolors="none",
                rasterized=True,
                zorder=2.5,
            )
            _configure_axes_scale(ax, scale, lim)
            ax.plot(lim, lim, linestyle="--", linewidth=0.9, color="black", zorder=3)

            ax.text(
                0.04,
                0.95,
                (
                    f"$\\rho$ = {rho_fus:.4f} ({d_rho:+.4f})\n"
                    f"$R^2_t$ = {r2_fus:.4f} ({d_r2:+.4f})"
                ),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.3,
                color="#111111",
                bbox={"facecolor": "white", "alpha": 0.76, "edgecolor": "none", "pad": 1.2},
                zorder=4,
            )

            if fusion_mode == "best_per_target":
                ax.text(
                    0.96,
                    0.05,
                    METHOD_TAG[var_chosen[m_key]],
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#444444",
                    zorder=4,
                )

            if row_idx == 0:
                ax.set_title(meta["title"], fontweight="bold", pad=5)
            if row_idx < n_rows - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(meta["xlabel"], labelpad=4)

            if col_idx == 0:
                ax.set_ylabel(f"{MODEL_DISPLAY[m_key]}\npredicted", labelpad=4)

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.0, color="#b0b6bc", alpha=0.75, label="Yosys Only (bg)"),
        *[
            Line2D([0], [0], marker="o", linestyle="None", markersize=5.5, color=MODEL_COLORS[m], alpha=0.85, label=MODEL_DISPLAY[m])
            for m in FUSION_KEYS
        ],
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8.2,
        bbox_to_anchor=(0.53, 0.995),
        handletextpad=0.35,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.095, wspace=0.22, hspace=0.12)
    mode_suffix = "" if fusion_mode == "tabpfn9" else f"_{fusion_mode}"
    stem = f"late_fusion_allmodels_overlay{n_rows}x{n_cols}{mode_suffix}"
    return _save_figure(fig, out_dir, stem)


def make_error_cdf(
    dfs: dict[tuple[str, str], pd.DataFrame],
    metrics: dict[tuple[str, str, str], tuple[float, float]],
    fusion_mode: str,
    targets: tuple[str, ...],
    out_dir: Path,
    y_power: float = 2.0,
) -> tuple[Path, Path]:
    """Variant 3: Compact 1x4 empirical CDF of |true_t - pred_t| across all 4 methods and all 4 targets."""
    _apply_rcparams()
    cdf_targets = ALL_TARGETS if len(targets) >= 3 else targets
    n_cols = len(cdf_targets)
    figsize = (13.6, 4.15) if n_cols == 4 else (10.4, 4.15)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, sharey=True)
    if n_cols == 1:
        axes = [axes]

    xticks_by_target = {
        "n_cells": [0.0, 0.05, 0.10, 0.15],
        "power_total": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
    }

    for col_idx, target in enumerate(cdf_targets):
        ax = axes[col_idx]
        _style_axis(ax)
        for spine in ("top", "right", "bottom", "left"):
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(0.85)
        meta = TARGET_META[target]

        err_arrays: dict[str, np.ndarray] = {}
        var_chosen: dict[str, str] = {}
        for m_key in MODEL_KEYS:
            v_key = _resolve_variant_for_model(m_key, target, fusion_mode, metrics)
            var_chosen[m_key] = v_key
            sub = extract_target_frame(dfs[(m_key, v_key)], target)
            err = np.sort(np.abs(sub["true_t"].to_numpy(dtype=np.float64) - sub["pred_t"].to_numpy(dtype=np.float64)))
            err_arrays[m_key] = err

        xmax = max(float(np.percentile(err, 93.0)) for err in err_arrays.values()) * 1.03
        for m_key in MODEL_KEYS:
            err = err_arrays[m_key]
            cdf = np.arange(1, len(err) + 1, dtype=np.float64) / len(err)
            ax.plot(
                err,
                cdf ** y_power,
                color=MODEL_COLORS[m_key],
                linestyle=CDF_LINESTYLES[m_key],
                linewidth=1.35 if m_key != "yosys_only" else 1.45,
                alpha=0.92,
                zorder=2 if m_key == "yosys_only" else 3,
            )

        ax.set_xlim(0.0, xmax)
        ax.set_ylim(0.0, 1.01)
        if target in xticks_by_target:
            ax.xaxis.set_major_locator(FixedLocator(xticks_by_target[target]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        if y_power != 1.0:
            ticks = [0.0, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
            ax.yaxis.set_major_locator(FixedLocator([t ** y_power for t in ticks]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v ** (1.0 / y_power):.1f}" if v > 0 else "0"))
        ax.tick_params(axis="both", which="major", labelsize=10.5, length=3.8, width=0.8)
        ax.set_title(meta["title"], fontsize=13.5, fontweight="bold", pad=7)
        ax.set_xlabel(r"$|y_{\mathrm{true}}^{(t)} - \hat{y}^{(t)}|$", fontsize=12.0, labelpad=5)
        if col_idx == 0:
            ylabel = f"Empirical CDF (scale $y^{{{y_power:g}}}$)" if y_power != 1.0 else "Empirical CDF"
            ax.set_ylabel(ylabel, fontsize=12.0, labelpad=6)

        best_rho_m = max(MODEL_KEYS, key=lambda m: metrics[(m, var_chosen[m], target)][1])
        best_r2_m = max(MODEL_KEYS, key=lambda m: metrics[(m, var_chosen[m], target)][0])
        yos_r2, yos_rho = metrics[("yosys_only", "yosys_only", target)]
        best_rho_val = metrics[(best_rho_m, var_chosen[best_rho_m], target)][1]
        best_r2_val = metrics[(best_r2_m, var_chosen[best_r2_m], target)][0]

        summary_lines = [
            f"Best $\\rho$: {best_rho_val:.4f} ({MODEL_SHORT[best_rho_m]})",
            f"Best $R^2_t$: {best_r2_val:.4f} ({MODEL_SHORT[best_r2_m]})",
            f"Yosys: $\\rho$={yos_rho:.3f}, $R^2_t$={yos_r2:.3f}",
        ]
        ax.text(
            0.975,
            0.03,
            "\n".join(summary_lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.5,
            linespacing=1.14,
            color="#111111",
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.6},
            zorder=4,
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[m],
            linestyle=CDF_LINESTYLES[m],
            linewidth=1.6,
            label=MODEL_DISPLAY[m],
        )
        for m in MODEL_KEYS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=12.0,
        bbox_to_anchor=(0.525, 0.995),
        handlelength=2.4,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.058, right=0.992, top=0.81, bottom=0.165, wspace=0.14)
    mode_suffix = "" if fusion_mode == "tabpfn9" else f"_{fusion_mode}"
    stem = f"late_fusion_allmodels_error_cdf{mode_suffix}"
    return _save_figure(fig, out_dir, stem)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Plot 3 multi-model late fusion figure variants (CPU-only, saved OOF CSVs only)."
    )
    ap.add_argument("--late-fusion-dir", type=Path, default=DEFAULT_LF_DIR)
    ap.add_argument("--late-fusion-allmean-dir", type=Path, default=DEFAULT_LF_ALLMEAN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--fusion-mode",
        choices=("tabpfn9", "best_per_target", "both"),
        default="tabpfn9",
        help="Late fusion method per model: unified TabPFN-9 (default), best_per_target, or both.",
    )
    ap.add_argument(
        "--include-cells",
        action="store_true",
        help="Include n_cells as a 4th column in scatter grids (4x4, 3x4).",
    )
    ap.add_argument(
        "--cdf-y-power",
        type=float,
        default=2.0,
        help="Power exponent applied to the CDF y-axis (default: 2.0 to expand the upper 0.5-1.0 region).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    targets = ALL_TARGETS if args.include_cells else BASE_TARGETS

    dfs, paths = load_all_predictions(args.late_fusion_dir, args.late_fusion_allmean_dir)
    print("[info] Loaded saved 5-fold OOF prediction CSVs (CPU-only):")
    for (m_key, v_key), p in paths.items():
        print(f"  - {m_key:10s} ({v_key:10s}): {p}")

    metrics = verify_alignment_and_metrics(dfs, ALL_TARGETS)
    modes = ("tabpfn9", "best_per_target") if args.fusion_mode == "both" else (args.fusion_mode,)
    for mode in modes:
        for fn in (make_compact_grid, make_overlay_grid):
            pdf_p, png_p = fn(dfs, metrics, mode, targets, args.out_dir)
            print(f"[saved] ({mode}) {pdf_p} and {png_p}")
        pdf_p, png_p = make_error_cdf(dfs, metrics, mode, targets, args.out_dir, y_power=args.cdf_y_power)
        print(f"[saved] ({mode}) {pdf_p} and {png_p}")


if __name__ == "__main__":
    main()
