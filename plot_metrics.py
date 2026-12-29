"""Plot and compare training metrics of one or more runs.

Reads ``<run>/metrics/{train,eval,final_eval}.jsonl`` (written by ``mlops/training/trainer.py``) and
draws one figure with a grid of panels: training loss, validation NLL, accuracy, learning rate,
gradient norm, throughput and loss tokens. LLaDA's ``nll_bound`` and LLaMA's ``nll`` share
the "val NLL" panel (both are nats per target token; LLaDA's is an upper bound). A summary table
is printed for every run.

Examples::

    python plot_metrics.py runs/llada-instruct-lora runs/llada-instruct-lora-llama3   # compare
    python plot_metrics.py runs/llada-instruct-lora*  --x tokens       # x = cumulative loss tokens
    python plot_metrics.py runs                        # every run under runs/
    python plot_metrics.py runs/x --panels loss,val_nll,lr --smooth 0.95 --out plots/x.png
    python plot_metrics.py runs/a runs/b --html plots/ab.html          # interactive (needs plotly)

``--x``: ``step`` (optimizer steps), ``epoch``, ``tokens`` (loss tokens seen) or ``time`` (hours).
Runs written before these columns existed fall back to ``step``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# validated categorical order (fixed, never cycled) and recessive chart inks
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"

X_AXES = {"step": ("step", "optimizer step"), "epoch": ("epoch", "epoch"),
          "tokens": ("loss_tokens_total", "loss tokens seen"), "time": ("elapsed_s", "hours")}

# panel name -> (title, split, candidate columns: the first one a run has is used, smooth?)
PANELS = {
    "loss":        ("train loss", "train", ["loss"], True),
    "val_nll":     ("val NLL per token (LLaDA: bound)", "eval", ["nll_bound", "nll"], False),
    "val_acc":     ("val accuracy", "eval", ["acc"], False),
    "train_acc":   ("train accuracy", "train", ["acc"], True),
    "lr":          ("learning rate", "train", ["lr"], False),
    "grad_norm":   ("gradient norm", "train", ["grad_norm"], True),
    "tokens_s":    ("throughput (target tokens/s)", "train", ["tokens_per_s"], True),
    "loss_tokens": ("loss tokens per update", "train", ["loss_tokens"], True),
    "tokens_total": ("loss tokens seen", "train", ["loss_tokens_total"], False),
}
DEFAULT_PANELS = ["loss", "val_nll", "val_acc", "lr", "grad_norm", "tokens_s", "loss_tokens", "tokens_total"]


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a metrics ``.jsonl`` file ([] if missing)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def find_runs(paths: list[str]) -> list[Path]:
    """Expand the arguments to run folders: a folder with ``metrics/`` is a run, otherwise its
    sub-folders that have one are used (so ``runs`` means every run under ``runs/``)."""
    out = []
    for p in map(Path, paths):
        if (p / "metrics").is_dir():
            out.append(p)
        elif p.is_dir():
            out += sorted(q for q in p.iterdir() if (q / "metrics").is_dir())
    return list(dict.fromkeys(out))


def load_run(run: Path) -> dict:
    """Metrics, config and token-matching info of one run folder."""
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    match = run / "token_matching.json"
    return {"name": run.name, "path": run, "cfg": cfg,
            "train": read_jsonl(run / "metrics" / "train.jsonl"),
            "eval": read_jsonl(run / "metrics" / "eval.jsonl"),
            "final": read_jsonl(run / "metrics" / "final_eval.jsonl"),
            "matching": json.loads(match.read_text()) if match.exists() else None}


def ema(y: np.ndarray, alpha: float) -> np.ndarray:
    """Bias-corrected exponential moving average (alpha = weight of the past, 0 = no smoothing)."""
    if alpha <= 0 or len(y) < 2:
        return y
    out, acc, norm = np.empty_like(y), 0.0, 0.0
    for i, v in enumerate(y):
        acc = alpha * acc + (1 - alpha) * v
        norm = alpha * norm + (1 - alpha)
        out[i] = acc / norm
    return out


def series(rows: list[dict], cols: list[str], x_key: str):
    """``(x, y, column)`` for the first column of ``cols`` present in ``rows``; x falls back to step."""
    col = next((c for c in cols if any(c in r for r in rows)), None)
    if col is None:
        return None
    rows = [r for r in rows if col in r]
    key = x_key if all(x_key in r for r in rows) else "step"
    x = np.array([r[key] for r in rows], dtype=float)
    if key == "elapsed_s":
        x = x / 3600
    return x, np.array([r[col] for r in rows], dtype=float), col


def summary(runs: list[dict]) -> None:
    """Print one line per run: family, steps, best / final validation, loss tokens, time, accumulation."""
    head = f"{'run':34} {'family':14} {'steps':>6} {'best val':>9} {'final val':>9} {'loss tokens':>13} {'hours':>6} {'accum':>7}"
    print(head + "\n" + "-" * len(head))
    for r in runs:
        family = r["cfg"].get("model", {}).get("family", "?")
        metric = "nll_bound" if family == "diffusion" else "nll"
        vals = [e[metric] for e in r["eval"] if metric in e]
        final = r["final"][-1].get(metric) if r["final"] else None
        last = r["train"][-1] if r["train"] else {}
        accum = r["cfg"].get("training", {}).get("grad_accum_steps", "?")
        if r["matching"]:
            accum = f"{accum}->{r['matching']['matched_grad_accum']}"
        f = lambda v, spec: format(v, spec) if isinstance(v, (int, float)) else "-"
        print(f"{r['name'][:34]:34} {family[:14]:14} {f(last.get('step'), '6d'):>6} {f(min(vals) if vals else None, '9.4f'):>9} "
              f"{f(final, '9.4f'):>9} {f(last.get('loss_tokens_total'), '13,d'):>13} "
              f"{f(last.get('elapsed_s', 0) / 3600 if last else None, '6.2f'):>6} {accum!s:>7}")


def plot_png(runs, panels, x_key, x_label, smooth, out: Path, log_y: set[str]) -> None:
    """Draw the panel grid with matplotlib and save it (format from the file extension)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter

    ncol = min(4, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.1 * nrow), squeeze=False, facecolor=SURFACE)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, panels):
        title, split, cols, smoothable = PANELS[name]
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(x_label)
        if x_key == "loss_tokens_total":
            ax.xaxis.set_major_formatter(EngFormatter(sep=""))        # 20k, 1.5M, ...
        if name in ("tokens_total", "tokens_s", "loss_tokens"):
            ax.yaxis.set_major_formatter(EngFormatter(sep=""))
        for i, r in enumerate(runs):
            s = series(r[split], cols, x_key)
            if s is None:
                continue
            x, y, _ = s
            c = SERIES[i % len(SERIES)]
            if smoothable and smooth > 0 and len(y) > 2:
                ax.plot(x, y, color=c, linewidth=1, alpha=0.25)
                ax.plot(x, ema(y, smooth), color=c, linewidth=2, label=r["name"])
            else:
                marker = "o" if split == "eval" else None
                ax.plot(x, y, color=c, linewidth=2, marker=marker, markersize=4, label=r["name"])
        if name in log_y:
            ax.set_yscale("log")
    if len(runs) > 1:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(runs)), frameon=False,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.suptitle(runs[0]["name"], x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"[plot] wrote {out}")


def plot_html(runs, panels, x_key, x_label, smooth, out: Path) -> None:
    """Interactive version of the same grid (hover, zoom, toggle runs); needs ``pip install plotly``."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("[plot] --html needs plotly: pip install plotly"); return
    ncol = min(4, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig = make_subplots(nrow, ncol, subplot_titles=[PANELS[p][0] for p in panels])
    for k, name in enumerate(panels):
        _, split, cols, smoothable = PANELS[name]
        for i, r in enumerate(runs):
            s = series(r[split], cols, x_key)
            if s is None:
                continue
            x, y, col = s
            y = ema(y, smooth) if smoothable else y
            fig.add_trace(go.Scatter(x=x, y=y, name=r["name"], legendgroup=r["name"], showlegend=k == 0,
                                     line=dict(color=SERIES[i % len(SERIES)], width=2),
                                     hovertemplate=f"{r['name']}<br>{x_label} %{{x}}<br>{col} %{{y:.4g}}<extra></extra>"),
                          row=k // ncol + 1, col=k % ncol + 1)
    fig.update_layout(template="plotly_white", height=320 * nrow, hovermode="x unified")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"[plot] wrote {out}")


def main(argv=None) -> None:
    """Command-line entry point (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders, or a folder containing runs (e.g. runs)")
    ap.add_argument("--x", choices=list(X_AXES), default="step", help="x axis (default: step)")
    ap.add_argument("--panels", default=",".join(DEFAULT_PANELS),
                    help=f"comma-separated panels from: {', '.join(PANELS)}")
    ap.add_argument("--smooth", type=float, default=0.8, help="EMA weight for noisy train curves (0 = off)")
    ap.add_argument("--log-y", default="", help="panels with a log y axis, e.g. loss,grad_norm")
    ap.add_argument("--out", help="image file (.png/.pdf/.svg); default <run>/metrics.png or plots/compare.png")
    ap.add_argument("--html", help="also write an interactive HTML file (needs plotly)")
    args = ap.parse_args(argv)

    runs = [load_run(p) for p in find_runs(args.runs)]
    runs = [r for r in runs if r["train"] or r["eval"]]
    if not runs:
        raise SystemExit("no runs with metrics found in: " + " ".join(args.runs))
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    unknown = [p for p in panels if p not in PANELS]
    if unknown:
        raise SystemExit(f"unknown panels {unknown}; choose from {list(PANELS)}")
    x_key, x_label = X_AXES[args.x]
    if args.x == "tokens" and "tokens_total" in panels and len(panels) > 1:
        panels.remove("tokens_total")                    # would be the identity line
    out = Path(args.out) if args.out else (runs[0]["path"] / "metrics.png" if len(runs) == 1
                                           else Path("plots") / "compare.png")
    summary(runs)
    plot_png(runs, panels, x_key, x_label, args.smooth, out, {p.strip() for p in args.log_y.split(",") if p})
    if args.html:
        plot_html(runs, panels, x_key, x_label, args.smooth, Path(args.html))


if __name__ == "__main__":
    main()
