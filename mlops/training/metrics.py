"""Metric files: every logged dict is appended to ``<split>.jsonl`` and ``<split>.csv``.

Optionally also TensorBoard (``training.tensorboard``) and Weights & Biases
(``training.wandb``) for watching a run live in the browser. The local files are always
written and stay the reference (``plot_metrics.py`` reads them); TensorBoard and W&B are
extra views, and a problem with either (not installed, not logged in, no network) only
prints a warning.
"""
from __future__ import annotations

import csv
import json
import netrc
import os
import secrets
from pathlib import Path


def _wandb_key_available() -> bool:
    """True if W&B credentials exist: ``WANDB_API_KEY`` or an entry written by ``wandb login`` in ``~/.netrc``."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    host = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").split("://")[-1].split("/")[0]
    try:
        return netrc.netrc().authenticators(host) is not None
    except (OSError, netrc.NetrcParseError):
        return False


def start_wandb(wcfg: dict, folder: Path, run_name: str, config: dict):
    """Start (or, after a resume, continue) the W&B run of this training run.

    Args:
        wcfg: ``training.wandb``: ``project``, ``entity``, ``mode`` ("online" | "offline"),
            ``group``, ``tags``.
        folder: the run's ``metrics/`` folder; W&B keeps its files in ``folder/wandb`` and
            the run id in ``folder/wandb_run_id.txt``, so a resumed run continues the same W&B run.
        run_name: shown as the W&B run name.
        config: the resolved config, stored with the W&B run (searchable in the web UI).

    Returns:
        The ``wandb`` run, or None (with a warning) if W&B cannot be used. Without
        credentials an "online" run falls back to "offline" instead of asking for a key;
        upload it later with ``wandb sync <folder>/wandb/offline-run-*``.
    """
    try:
        import wandb
    except ImportError:
        print("[train] WARNING: training.wandb.enabled is on but wandb is not installed (pip install wandb)")
        return None
    mode = wcfg["mode"]
    if mode == "online" and not _wandb_key_available():
        print("[train] WARNING: not logged in to W&B (run `wandb login` once, or set WANDB_API_KEY) - "
              f"logging offline; upload later with: wandb sync {folder / 'wandb'}/offline-run-*")
        mode = "offline"
    id_file = folder / "wandb_run_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else secrets.token_hex(4)   # 8 chars, as W&B's own ids
    try:
        run = wandb.init(project=wcfg["project"], entity=wcfg["entity"], name=run_name, id=run_id,
                         resume="allow", config=config, dir=str(folder), mode=mode, group=wcfg["group"],
                         tags=list(wcfg["tags"]), job_type="train")
    except Exception as e:  # noqa: BLE001 - monitoring must never stop training
        print(f"[train] WARNING: W&B could not start ({type(e).__name__}: {e}) - continuing without it")
        return None
    id_file.write_text(run_id)
    # our optimizer step is the x-axis of every chart ("trainer/step"), not W&B's own call counter
    run.define_metric("trainer/step")
    run.define_metric("*", step_metric="trainer/step")
    print(f"[train] W&B ({mode}): {getattr(run, 'url', None) or folder / 'wandb'}")
    return run


class MetricLogger:
    """Append metric dicts to ``<split>.jsonl`` and ``<split>.csv`` (and TensorBoard / W&B).

    One file pair per split ("train", "eval", "final_eval"); each call adds one
    row with the step number. CSV headers are written on the first row.
    """

    def __init__(self, folder: Path, tensorboard: bool, wandb_cfg: dict | None = None,
                 run_name: str = "", config: dict | None = None):
        """Args:
            folder: the run's ``metrics/`` folder (created if needed).
            tensorboard: also write TensorBoard scalars to ``folder/tb``.
            wandb_cfg: ``training.wandb``; if ``enabled``, also log to Weights & Biases.
            run_name, config: name and settings of the W&B run.
        """
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.wandb = start_wandb(wandb_cfg, folder, run_name, config or {}) \
            if wandb_cfg and wandb_cfg.get("enabled") else None
        self.tb = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(folder / "tb"))
            except ImportError:
                print("[train] WARNING: training.tensorboard is on but tensorboard is not installed "
                      "(pip install tensorboard) - writing only .jsonl / .csv metrics")

    def truncate_after(self, step: int) -> None:
        """Remove rows with ``step`` greater than ``step`` from every split (after resuming a run).

        Rows logged after the checkpoint that training resumes from would otherwise appear twice.
        """
        for path in self.folder.glob("*.jsonl"):
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            kept = [r for r in rows if r.get("step", 0) <= step]
            if len(kept) == len(rows):
                continue
            path.write_text("".join(json.dumps(r) + "\n" for r in kept))
            csv_path = path.with_suffix(".csv")
            if csv_path.exists():
                fields = list(dict.fromkeys(k for r in kept for k in r)) or ["step"]
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(kept)

    def log(self, split: str, step: int, metrics: dict) -> None:
        """Write one row of metrics.

        Args:
            split: file name stem, e.g. "train" or "eval".
            step: optimizer step the metrics belong to.
            metrics: name -> number (floats are rounded to 6 decimals).
        """
        row = {"step": step, **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()}}
        with open(self.folder / f"{split}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        path = self.folder / f"{split}.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        numbers = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if self.tb:
            for k, v in numbers.items():
                self.tb.add_scalar(f"{split}/{k}", v, step)
        if self.wandb:
            try:
                self.wandb.log({"trainer/step": step, **{f"{split}/{k}": v for k, v in numbers.items()}})
            except Exception as e:  # noqa: BLE001 - monitoring must never stop training
                print(f"[train] WARNING: W&B logging failed ({e}); continuing with local files only")
                self.wandb = None

    def close(self) -> None:
        """Flush TensorBoard and finish the W&B run (uploads what is left)."""
        if self.tb:
            self.tb.flush()
        if self.wandb:
            self.wandb.finish()
            self.wandb = None
