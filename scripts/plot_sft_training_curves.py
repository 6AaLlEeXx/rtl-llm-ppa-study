"""Plot 5-fold SFT training & validation curves for Qwen2.5-Coder, Dream-Coder, and DiffuCoder (3-St).

Strictly CPU-only: sets ``CUDA_VISIBLE_DEVICES=""`` at the top of the file and reads only saved
per-fold CSV histories under ``runs/ppa_sft_*_r16_fold{0..4}/metrics/{train,eval}.csv``.

Example::

    python scripts/plot_sft_training_curves.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_OUT_DIR = Path("figures")
NUM_FOLDS = 5

MODEL_SPECS = (
    {
        "key": "qwen_3st",
        "label": "Qwen2.5-Coder-7B (3-St)",
        "color": "#3b6998",
        "marker": "o",
        "run_template": "ppa_sft_qwen_3st_r16_fold{fold}",
    },
    {
        "key": "dream_3st",
        "label": "Dream-Coder-7B (3-St)",
        "color": "#b84a39",
        "marker": "s",
        "run_template": "ppa_sft_dream_3st_r16_fold{fold}",
    },
    {
        "key": "diffucoder_3st",
        "label": "DiffuCoder-7B (3-St)",
        "color": "#2e7d5b",
        "marker": "^",
        "run_template": "ppa_sft_diffucoder_3st_r16_fold{fold}",
    },
)


def ema_smooth(y: np.ndarray, alpha: float = 0.92) -> np.ndarray:
    """Bias-corrected exponential moving average (matches ``plot_metrics.py``)."""
    arr = np.asarray(y, dtype=np.float64)
    if alpha <= 0.0 or len(arr) < 2:
        return arr
    out = np.empty_like(arr)
    acc = 0.0
    norm = 0.0
    for i, val in enumerate(arr):
        acc = alpha * acc + (1.0 - alpha) * val
        norm = alpha * norm + (1.0 - alpha)
        out[i] = acc / norm
    return out


def load_model_histories(
    runs_dir: Path,
    run_template: str,
    n_folds: int = NUM_FOLDS,
) -> list[dict]:
    """Load saved ``train.csv`` and ``eval.csv`` across all folds; fail if any is missing."""
    missing: list[Path] = []
    fold_paths: list[tuple[int, Path, Path]] = []
    for k in range(n_folds):
        metrics_dir = runs_dir / run_template.format(fold=k) / "metrics"
        tr_path = metrics_dir / "train.csv"
        ev_path = metrics_dir / "eval.csv"
        if not tr_path.is_file():
            missing.append(tr_path)
        if not ev_path.is_file():
            missing.append(ev_path)
        fold_paths.append((k, tr_path, ev_path))

    if missing:
        msg = "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required SFT training history file(s); refusing to run training:\n" + msg
        )

    folds: list[dict] = []
    for k, tr_path, ev_path in fold_paths:
        tr_df = pd.read_csv(tr_path).sort_values("step").reset_index(drop=True)
        ev_df = pd.read_csv(ev_path)
        val_df = ev_df[ev_df["split"] == "val"].sort_values("step").reset_index(drop=True)
        if val_df.empty:
            raise RuntimeError(f"No split=='val' rows found in {ev_path}")
        folds.append({
            "fold": k,
            "train": tr_df,
            "val": val_df,
            "train_path": tr_path,
            "eval_path": ev_path,
        })
    return folds


def stack_aligned_series(
    folds: list[dict],
    source: str,
    column: str,
    ema_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack per-fold curves on identical step grids, returning ``(steps, [n_folds, n_steps])``."""
    ref_steps = folds[0][source]["step"].to_numpy(dtype=np.int64)
    rows: list[np.ndarray] = []
    for f in folds:
        steps = f[source]["step"].to_numpy(dtype=np.int64)
        if not np.array_equal(steps, ref_steps):
            raise RuntimeError(
                f"Step grid mismatch on fold {f['fold']} ({source}): {steps[:5]} vs {ref_steps[:5]}"
            )
        vals = f[source][column].to_numpy(dtype=np.float64)
        if ema_alpha > 0.0:
            vals = ema_smooth(vals, alpha=ema_alpha)
        rows.append(vals)
    return ref_steps, np.stack(rows, axis=0)


def print_summary_table(loaded_models: dict[str, list[dict]]) -> None:
    """Print parsed step counts per fold and best/final validation metrics for each model."""
    print("\n=== SFT 5-Fold Training History Summary ===")
    header = (
        f"{'Model':26s} {'Fold':>4s} {'TrainSteps':>10s} {'ValEvals':>8s}  "
        f"{'BestValLoss':>11s} {'BestR2_t':>9s} {'BestRho':>8s}  "
        f"{'FinalValLoss':>12s} {'FinalR2_t':>9s} {'FinalRho':>8s}"
    )
    print(header)
    print("-" * len(header))

    for spec in MODEL_SPECS:
        folds = loaded_models[spec["key"]]
        best_losses, best_r2s, best_rhos = [], [], []
        fin_losses, fin_r2s, fin_rhos = [], [], []

        for f in folds:
            tr, val = f["train"], f["val"]
            b_loss = float(val["loss"].min())
            b_r2 = float(val["mean_r2_t"].max())
            b_rho = float(val["mean_spearman"].max())
            f_loss = float(val["loss"].iloc[-1])
            f_r2 = float(val["mean_r2_t"].iloc[-1])
            f_rho = float(val["mean_spearman"].iloc[-1])

            best_losses.append(b_loss)
            best_r2s.append(b_r2)
            best_rhos.append(b_rho)
            fin_losses.append(f_loss)
            fin_r2s.append(f_r2)
            fin_rhos.append(f_rho)

            print(
                f"{spec['label']:26s} {f['fold']:4d} {len(tr):10d} {len(val):8d}  "
                f"{b_loss:11.4f} {b_r2:9.4f} {b_rho:8.4f}  "
                f"{f_loss:12.4f} {f_r2:9.4f} {f_rho:8.4f}"
            )

        print(
            f"{spec['label'] + ' [Mean±Std]':33s} {'':>17s}"
            f"{np.mean(best_losses):6.4f}±{np.std(best_losses):.4f} "
            f"{np.mean(best_r2s):.4f}±{np.std(best_r2s):.4f} "
            f"{np.mean(best_rhos):.4f}±{np.std(best_rhos):.4f}  "
            f"{np.mean(fin_losses):6.4f}±{np.std(fin_losses):.4f} "
            f"{np.mean(fin_r2s):.4f}±{np.std(fin_r2s):.4f} "
            f"{np.mean(fin_rhos):.4f}±{np.std(fin_rhos):.4f}"
        )
        print("-" * len(header))


def plot_training_curves(
    loaded_models: dict[str, list[dict]],
    out_dir: Path,
    train_ema: float = 0.92,
) -> tuple[Path, Path]:
    """Create 1x3 publication-quality training curves figure (5-fold mean +/- 1 std)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.8,
        "axes.labelsize": 11.0,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 10.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharex=True)

    legend_handles = []
    legend_labels = []

    for spec in MODEL_SPECS:
        folds = loaded_models[spec["key"]]
        color = spec["color"]
        marker = spec.get("marker", "o")
        label = spec["label"]

        tr_steps, tr_loss = stack_aligned_series(folds, "train", "loss", ema_alpha=train_ema)
        ev_steps, val_loss = stack_aligned_series(folds, "val", "loss")
        _, val_r2 = stack_aligned_series(folds, "val", "mean_r2_t")
        _, val_rho = stack_aligned_series(folds, "val", "mean_spearman")

        # Panel (a): Validation Loss (solid bold +/- 1 std) + Smoothed Train Loss (dashed)
        ax0 = axes[0]
        ax0.plot(
            tr_steps,
            tr_loss.mean(axis=0),
            color=color,
            linestyle="--",
            linewidth=1.15,
            alpha=0.65,
            zorder=2,
        )
        v_mean, v_std = val_loss.mean(axis=0), val_loss.std(axis=0)
        ax0.fill_between(
            ev_steps,
            v_mean - v_std,
            v_mean + v_std,
            color=color,
            alpha=0.15,
            edgecolor="none",
            zorder=1,
        )
        (h_line,) = ax0.plot(
            ev_steps,
            v_mean,
            color=color,
            linestyle="-",
            linewidth=2.0,
            marker=marker,
            markersize=3.2,
            label=label,
            zorder=3,
        )
        legend_handles.append(h_line)
        legend_labels.append(label)

        # Panel (b): Validation R^2_t
        ax1 = axes[1]
        r2_mean, r2_std = val_r2.mean(axis=0), val_r2.std(axis=0)
        ax1.fill_between(
            ev_steps,
            r2_mean - r2_std,
            r2_mean + r2_std,
            color=color,
            alpha=0.15,
            edgecolor="none",
            zorder=1,
        )
        ax1.plot(
            ev_steps,
            r2_mean,
            color=color,
            linestyle="-",
            linewidth=2.0,
            marker=marker,
            markersize=3.2,
            zorder=3,
        )

        # Panel (c): Validation Spearman rho
        ax2 = axes[2]
        rho_mean, rho_std = val_rho.mean(axis=0), val_rho.std(axis=0)
        ax2.fill_between(
            ev_steps,
            rho_mean - rho_std,
            rho_mean + rho_std,
            color=color,
            alpha=0.15,
            edgecolor="none",
            zorder=1,
        )
        ax2.plot(
            ev_steps,
            rho_mean,
            color=color,
            linestyle="-",
            linewidth=2.0,
            marker=marker,
            markersize=3.2,
            zorder=3,
        )

    panel_specs = [
        (axes[0], "(a) Training & Validation Loss", "Huber Loss (normalized)"),
        (axes[1], "(b) Validation $R^2_t$", None),
        (axes[2], "(c) Validation Spearman $\\rho$", None),
    ]

    for ax, title, ylabel in panel_specs:
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#444444")
        ax.spines["bottom"].set_color("#444444")
        ax.tick_params(colors="#222222", length=3.5, width=0.7)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25, color="#888888", zorder=0)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Training Step", labelpad=5)
        if ylabel is not None:
            ax.set_ylabel(ylabel, labelpad=5)
        ax.set_xlim(0, 960)
        ax.set_xticks([0, 200, 400, 600, 800])

    axes[0].text(
        0.96,
        0.94,
        "Solid: Validation\nDashed: Train (EMA)",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=9.4,
        color="#333333",
    )
    axes[0].set_ylim(bottom=0.0)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(MODEL_SPECS),
        frameon=False,
        handlelength=2.4,
        columnspacing=1.6,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89], w_pad=1.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "sft_training_curves_3st.pdf"
    png_path = out_dir / "sft_training_curves_3st.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Plot 5-fold SFT training dynamics (CPU-only, saved CSV artifacts only)."
    )
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--train-ema", type=float, default=0.92, help="EMA smoothing alpha for train loss")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    loaded_models = {
        spec["key"]: load_model_histories(args.runs_dir, spec["run_template"], NUM_FOLDS)
        for spec in MODEL_SPECS
    }
    print_summary_table(loaded_models)
    pdf_path, png_path = plot_training_curves(loaded_models, args.out_dir, train_ema=args.train_ema)
    print(f"\n[saved] {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()