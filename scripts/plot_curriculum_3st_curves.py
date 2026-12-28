"""Plot 3-stage curriculum validation NLL / NLL-bound curves by category for Qwen, Dream, and DiffuCoder.

Strictly CPU-only: sets ``CUDA_VISIBLE_DEVICES=""`` at the top of the file and reads only saved
evaluation CSVs under ``runs/curriculum_3st_1ep_{qwen,dream,diffucoder}/metrics/eval.csv`` plus saved
training logs/CSVs for stage transition steps.

Example::

    python scripts/plot_curriculum_3st_curves.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_RUNS_DIR = Path("runs")
DEFAULT_LOGS_DIR = Path("logs")
DEFAULT_OUT_DIR = Path("figures")

MODEL_SPECS = (
    {
        "key": "qwen",
        "title": "(a) Qwen2.5-Coder-7B (3-Stage)",
        "run_dir": "curriculum_3st_1ep_qwen",
        "cols": {
            "overall": "nll",
            "line_level": "nll_line_level",
            "specs": "nll_specs",
            "functional": "nll_functional",
        },
    },
    {
        "key": "dream",
        "title": "(b) Dream-Coder-7B (3-Stage)",
        "run_dir": "curriculum_3st_1ep_dream",
        "cols": {
            "overall": "nll_bound",
            "line_level": "nll_bound_line_level",
            "specs": "nll_bound_specs",
            "functional": "nll_bound_functional",
        },
    },
    {
        "key": "diffucoder",
        "title": "(c) DiffuCoder-7B (3-Stage)",
        "run_dir": "curriculum_3st_1ep_diffucoder",
        "cols": {
            "overall": "nll_bound",
            "line_level": "nll_bound_line_level",
            "specs": "nll_bound_specs",
            "functional": "nll_bound_functional",
        },
    },
)

STAGE_SPECS = (
    {"stage": 0, "name": "line_level", "label": "Stage 0: line_level", "color": "#2b6cb0"},
    {"stage": 1, "name": "specs", "label": "Stage 1: specs", "color": "#d96b17"},
    {"stage": 2, "name": "functional", "label": "Stage 2: functional", "color": "#2e8b57"},
)

CURVE_STYLES = (
    ("overall", "Overall", {"color": "#111111", "linestyle": "-", "linewidth": 2.0, "marker": "o", "markersize": 3.2, "zorder": 5}),
    ("line_level", "line_level", {"color": "#2b6cb0", "linestyle": "--", "linewidth": 1.5, "marker": "s", "markersize": 3.2, "zorder": 4}),
    ("specs", "specs", {"color": "#e67e22", "linestyle": "-", "linewidth": 1.5, "marker": "o", "markersize": 2.8, "zorder": 4}),
    ("functional", "functional", {"color": "#2e8b57", "linestyle": "-", "linewidth": 1.5, "marker": "d", "markersize": 3.2, "zorder": 4}),
)

_STAGE_LOG_RE = re.compile(r"\[train\]\s+step\s+(\d+):\s+stage\s+(\w+)")


def detect_stage_transitions(
    run_path: Path,
    logs_dir: Path,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> list[tuple[int, str]]:
    """Detect exact ``(start_step, stage_name)`` transitions from saved logs, falling back to CSVs."""
    run_name = run_path.name
    candidate_logs = sorted(logs_dir.glob(f"{run_name}*.log"))
    for log_path in candidate_logs:
        text = log_path.read_text(errors="replace")
        matches = [(int(s), name) for s, name in _STAGE_LOG_RE.findall(text)]
        if len(matches) >= 3:
            return matches[:3]

    # Fallback: infer transition bounds from train.csv or eval.csv stage column
    df = train_df if "stage" in train_df.columns else eval_df
    if "stage" not in df.columns:
        raise RuntimeError(f"Could not find stage transitions in logs or CSVs for {run_path}")
    transitions: list[tuple[int, str]] = []
    stage_names = ["line_level", "specs", "functional"]
    for st_idx in sorted(df["stage"].unique()):
        step_val = 0 if int(st_idx) == 0 else int(df[df["stage"] == st_idx]["step"].min())
        transitions.append((step_val, stage_names[int(st_idx)]))
    return transitions


def load_curriculum_run(runs_dir: Path, logs_dir: Path, spec: dict) -> dict:
    """Load saved ``eval.csv`` and ``train.csv`` plus detected stage transitions."""
    run_path = runs_dir / spec["run_dir"]
    eval_path = run_path / "metrics" / "eval.csv"
    train_path = run_path / "metrics" / "train.csv"
    missing = [p for p in (eval_path, train_path) if not p.is_file()]
    if missing:
        msg = "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required curriculum log file(s); refusing to run training:\n" + msg
        )

    eval_df = pd.read_csv(eval_path).sort_values("step").reset_index(drop=True)
    train_df = pd.read_csv(train_path).sort_values("step").reset_index(drop=True)
    for cat, col in spec["cols"].items():
        if col not in eval_df.columns:
            raise RuntimeError(f"{eval_path} missing column {col!r} for {cat!r}")

    transitions = detect_stage_transitions(run_path, logs_dir, train_df, eval_df)
    return {
        "spec": spec,
        "run_path": run_path,
        "eval_path": eval_path,
        "eval_df": eval_df,
        "train_df": train_df,
        "transitions": transitions,
    }


def print_verification_summary(loaded: list[dict]) -> None:
    """Print detected stage transitions and final validation values per category."""
    print("\n=== 3-Stage Curriculum Validation Summary ===")
    for item in loaded:
        spec = item["spec"]
        df = item["eval_df"]
        final_row = df.iloc[-1]
        tr_str = ", ".join(f"{name}@step {step}" for step, name in item["transitions"])
        print(f"\n[{spec['title']}] ({item['eval_path']})")
        print(f"  Eval checkpoints : {len(df)} (steps {int(df['step'].min())}..{int(df['step'].max())})")
        print(f"  Stage transitions: {tr_str}")
        print(f"  Final values at step {int(final_row['step'])} (epoch {final_row['epoch']:.4f}):")
        for cat, col in spec["cols"].items():
            best_val = float(df[col].min())
            best_step = int(df.loc[df[col].idxmin(), "step"])
            fin_val = float(final_row[col])
            print(f"    - {cat:11s} ({col:22s}): final={fin_val:.4f} | min={best_val:.4f} @ step {best_step}")


def plot_curriculum_curves(loaded: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """Render 1x3 3-stage curriculum figure and save vector PDF + 300-DPI PNG."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 11.0,
        "axes.labelsize": 11.2,
        "axes.titlesize": 12.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 11.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, len(loaded), figsize=(14.0, 3.5), sharex=True)
    if len(loaded) == 1:
        axes = [axes]

    legend_handles = []
    legend_labels = []

    for ax_idx, (ax, item) in enumerate(zip(axes, loaded)):
        spec = item["spec"]
        df = item["eval_df"]
        steps = df["step"].to_numpy(dtype=np.float64)
        max_step = float(steps.max())
        transitions = item["transitions"]

        # Build stage intervals: [start_0, start_1], [start_1, start_2], [start_2, max_step]
        bounds = [s for s, _ in transitions] + [max_step]

        ax.set_facecolor("white")
        for spine in ("top", "right", "bottom", "left"):
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(0.85)
        ax.tick_params(colors="#222222", length=3.5, width=0.7)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25, color="#888888", zorder=0)

        all_vals = []
        for cat_key, disp_label, style in CURVE_STYLES:
            col = spec["cols"][cat_key]
            vals = df[col].to_numpy(dtype=np.float64)
            all_vals.append(vals)
            (line,) = ax.plot(steps, vals, label=disp_label, **style)
            if ax_idx == 0:
                legend_handles.append(line)
                legend_labels.append(disp_label)

        y_all = np.concatenate(all_vals)
        y_min, y_max = float(y_all.min()), float(y_all.max())
        y_span = max(y_max - y_min, 0.1)
        # Add generous top headroom so stage labels sit cleanly above every curve.
        y_lo = y_min - 0.06 * y_span
        y_hi = y_max + 0.25 * y_span
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(0.0, max_step)

        for st_meta, x0, x1 in zip(STAGE_SPECS, bounds[:-1], bounds[1:]):
            ax.axvspan(x0, x1, facecolor=st_meta["color"], alpha=0.07, edgecolor="none", zorder=0)
            if x0 > 0:
                ax.axvline(x0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.85, zorder=2)

            x_mid = 0.5 * (x0 + x1)
            label_text = st_meta["label"] if st_meta["stage"] == 0 else f"Stage {st_meta['stage']}:\n{st_meta['name']}"
            ax.text(
                x_mid,
                y_hi - 0.025 * (y_hi - y_lo),
                label_text,
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=st_meta["color"],
                zorder=6,
            )

        ax.set_title(spec["title"], fontweight="bold", pad=8)
        ax.set_xlabel("Optimizer Step", labelpad=5)
        if ax_idx == 0:
            ax.set_ylabel("Validation NLL / Bound", labelpad=6)
        ax.set_xticks([0, 3000, 6000, 9000, 12000])

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        handlelength=2.3,
        columnspacing=2.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], w_pad=1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "curriculum_3st_nll.pdf"
    png_path = out_dir / "curriculum_3st_nll.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Plot 3-stage curriculum validation curves by category (CPU-only, saved logs only)."
    )
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    loaded = [load_curriculum_run(args.runs_dir, args.logs_dir, spec) for spec in MODEL_SPECS]
    print_verification_summary(loaded)
    pdf_path, png_path = plot_curriculum_curves(loaded, args.out_dir)
    print(f"\n[saved] {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()