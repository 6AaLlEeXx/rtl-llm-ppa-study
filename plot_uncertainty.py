"""
Uncertainty figures for LLM+Yosys PPA prediction (TabPFN quantiles).

Input CSV (long format), one row per (design, target, model):
    design, target, model, y_true, y_pred, q10, q90
  target in {power, max_at, tns}; model in {yosys, hybrid}
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

TARGETS = [("power", "Total power", "log"),
           ("max_at", "Max arrival time", "log"),
           ("tns", "TNS", "symlog")]
MODELS = [("yosys", "Yosys", "#7f8c8d"),
          ("hybrid", "LLM + Yosys", "#c0392b")]
N_SHOW = 20      # number of designs that get an interval bar (spread evenly across range)
N_BINS = 6       # bins by |y_true| quantile in figure 2


def set_scale_and_ticks(ax, kind, lims, vals):
    if kind == "symlog":
        thr = np.percentile(np.abs(vals[vals != 0]), 10) if np.any(vals != 0) else 1
        ax.set_xscale("symlog", linthresh=thr)
        ax.set_yscale("symlog", linthresh=thr)
    else:
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Если диапазон узкий (< 2 порядков), ставим читаемые десятичные деления без 3x10^-1
        if lims[1] / max(lims[0], 1e-12) < 60:
            candidates = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0])
            ticks = candidates[(candidates >= lims[0] * 0.95) & (candidates <= lims[1] * 1.05)]
            if len(ticks) >= 3:
                ax.set_xticks(ticks)
                ax.set_yticks(ticks)
                fmt = ScalarFormatter()
                fmt.set_scientific(False)
                ax.xaxis.set_major_formatter(fmt)
                ax.yaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())


def pick_stratified_designs(df, n_show):
    """Выбирает n_show дизайнов равномерно по величине Total power, чтобы усы не слипались в центре."""
    ref = df[(df.target == "power") & (df.model == "yosys")].sort_values("y_true")
    if ref.empty:
        ref = df[df.model == "yosys"].drop_duplicates("design").sort_values("y_true")
    idx = np.linspace(0, len(ref) - 1, min(n_show, len(ref)), dtype=int)
    return set(ref.iloc[idx]["design"].values)


def fig_scatter(df, out):
    chosen_designs = pick_stratified_designs(df, N_SHOW)

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8))
    for j, (t, tname, scale) in enumerate(TARGETS):
        # Единые границы осей для верхней и нижней панели в одном столбце
        col_df = df[df.target == t]
        if col_df.empty:
            continue
        all_xy = np.concatenate([col_df.y_true.values, col_df.y_pred.values])
        lims = [all_xy.min() * 0.9, all_xy.max() * 1.1] if scale == "log" else [all_xy.min() * 1.1, all_xy.max() * 0.9]

        for i, (m, mname, col) in enumerate(MODELS):
            ax = axes[i, j]
            d = col_df[col_df.model == m]
            if d.empty:
                continue

            x, y = d.y_true.values, d.y_pred.values
            ax.scatter(x, y, s=11, alpha=0.45, color=col, linewidths=0, zorder=3)

            sub = d[d["design"].isin(chosen_designs)]
            sx, sy = sub.y_true.values, sub.y_pred.values
            slo, shi = sub.q10.values, sub.q90.values
            ax.errorbar(sx, sy,
                        yerr=[np.clip(sy - slo, 0, None),
                              np.clip(shi - sy, 0, None)],
                        fmt="none", ecolor=col, elinewidth=0.9, alpha=0.55, zorder=2)

            set_scale_and_ticks(ax, scale, lims, all_xy)
            ax.plot(lims, lims, "k--", lw=0.8, zorder=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)

            from scipy.stats import spearmanr
            rho, _ = spearmanr(x, y)
            if t == "tns":
                mask = np.abs(x) > 1e-3
                mape = np.mean(np.abs((x[mask] - y[mask]) / x[mask])) * 100.0
            else:
                mape = np.mean(np.abs((x - y) / np.maximum(np.abs(x), 1e-6))) * 100.0

            ax.text(
                0.05, 0.93,
                f"Spearman = {rho:.2f}\nMAPE = {mape:.1f}%",
                transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none")
            )
            if i == 0:
                ax.set_title(tname, fontsize=11, pad=8)
            if i == 1:
                ax.set_xlabel("true", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{mname}\npredicted", fontsize=10)

    fig.tight_layout()
    fig.savefig(out + "_scatter.pdf")
    fig.savefig(out + "_scatter.png", dpi=250)


def fig_bins(df, out):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharex="col")
    for j, (t, tname, _) in enumerate(TARGETS):
        base = df[(df.target == t) & (df.y_true != 0)]
        if base.empty:
            continue
        ref = base[base.model == "yosys"].y_true.abs()
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, N_BINS + 1)))
        for m, mname, col in MODELS:
            d = base[base.model == m].copy()
            d["bin"] = np.clip(np.digitize(d.y_true.abs(), edges[1:-1]), 0, len(edges) - 2)
            d["rel"] = (d.y_pred - d.y_true).abs() / d.y_true.abs()
            d["cov"] = ((d.y_true >= d.q10) & (d.y_true <= d.q90)).astype(float)
            g = d.groupby("bin")
            xc = [d.y_true.abs()[d.bin == b].median() for b in sorted(g.groups)]
            med = g.rel.median().values
            p10, p90 = g.rel.quantile(0.1).values, g.rel.quantile(0.9).values
            axes[0, j].plot(xc, med, "-o", color=col, ms=4, label=mname)
            axes[0, j].fill_between(xc, p10, p90, color=col, alpha=0.15)
            axes[1, j].plot(xc, g["cov"].mean().values, "-o", color=col, ms=4, label=mname)
        axes[0, j].set_xscale("log")
        axes[0, j].set_yscale("log")
        axes[0, j].set_xscale("log")
        axes[0, j].set_yscale("log")
        axes[1, j].xaxis.set_minor_formatter(NullFormatter())
        axes[0, j].set_title(tname, fontsize=11)
        axes[1, j].axhline(0.8, color="k", ls="--", lw=0.8)
        axes[1, j].set_ylim(0, 1.02)
        axes[1, j].set_xlabel("|true value| (bin median)", fontsize=10)
        if j == 0:
            axes[0, j].set_ylabel("relative error\n(median, 10–90%)", fontsize=10)
            axes[1, j].set_ylabel("coverage of 10–90%\ninterval (target 0.8)", fontsize=10)
            axes[0, j].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out + "_bins.pdf")
    fig.savefig(out + "_bins.png", dpi=250)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="fig")
    a = ap.parse_args()
    data = pd.read_csv(a.csv)
    fig_scatter(data, a.out)
    fig_bins(data, a.out)