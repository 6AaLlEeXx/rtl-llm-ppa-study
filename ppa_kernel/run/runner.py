"""``KernelRun``: one pipeline run of a ``KernelSetup`` (the command is ``ppa_kernel/pipeline.py``).

It reads the dataset, targets and folds (cheap, every time), builds the stages (``stages.py``) with their
cache keys, and runs what is not cached: embeddings -> probes -> gradient features -> kernels -> results
(``evaluate.py``, ``report.py``). The model is loaded only when a stage needs it, and once.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..inputs.config import KernelSetup
from ..inputs.dataset import CircuitNetData
from ..inputs.targets import prepare_targets
from .evaluate import evaluate
from .folds import make_folds
from .report import summary_table, write_results
from .stages import STAGE_VERSIONS, EmbeddingsStage, GradsStage, KernelsStage, ProbeStage, ids_key, targets_spec
from .store import folder_lock


class KernelRun:
    """One pipeline run (see the module docstring).

    Attributes:
        s, k, cfg: the setup, its kernel config and its base training config.
        data: the dataset (``CircuitNetData``); targets: its ``TargetTable``; folds: ``Fold`` list.
        ids, N, d: design ids, number of designs, number of targets.
        embeddings_stage, probe_stage, grads_stage, kernels_stage: the cached stages.
    """

    def __init__(self, setup: KernelSetup, verbose: bool = True):
        self.s, self.k, self.cfg = setup, setup.kcfg, setup.cfg
        self.verbose = verbose
        self.root = setup.out_root
        self.data = CircuitNetData(self.k, self.cfg)
        self.targets = prepare_targets(self.k["targets"], self.data, self.log)
        self.ids = self.data.ids
        self.N, self.d = self.targets.Y.shape
        self.folds = make_folds(self.data, self.k, self.d)
        self.lm = None
        self.embeddings_stage = EmbeddingsStage(self)
        self.probe_stage = ProbeStage(self, self.embeddings_stage)
        self.grads_stage = GradsStage(self, self.embeddings_stage, self.probe_stage)
        self.kernels_stage = KernelsStage(self, self.grads_stage, self.probe_stage)
        self.result_spec = self._result_spec()

    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"[ppa_kernel] {msg}", flush=True)

    def _result_spec(self) -> dict:
        """What the results depend on: the kernels, every KRR / weighting / metric setting, the folds."""
        k = self.k
        spec = {"kernels": [c.key for c in self.kernels_stage.caches], "krr": k["krr"],
                "layer_weighting": k["kernel"]["layer_weighting"], "outputs": k["ntk"]["outputs"],
                "metrics": k["metrics"], "dropped": self.targets.dropped, "targets": targets_spec(self),
                "folds": [ids_key([self.ids[i] for i in f.val]) for f in self.folds],
                "version": STAGE_VERSIONS["results"]}
        if self.s.per_target:
            spec["per_target"] = {
                "enabled": True,
                "tune_lambda": bool(self.s.tune_lambda),
                "center_kernel": bool(self.s.center_kernel),
                "lambda_grid": list(self.s.lambda_grid) if self.s.lambda_grid is not None else None,
            }
        return spec

    def stage_keys(self) -> dict:
        """Cache keys of the stages this run uses (recorded in ``run.json``)."""
        return {"embeddings": self.embeddings_stage.cache.key, "probes": [c.key for c in self.probe_stage.caches],
                "grads": self.grads_stage.cache.key, "kernels": [c.key for c in self.kernels_stage.caches]}

    # plan
    def plan(self) -> list[tuple[str, bool]]:
        """``[(stage, cached)]`` of this run, without loading the model."""
        return (self.embeddings_stage.plan() + self.probe_stage.plan()
                + self.grads_stage.plan(self.kernels_stage.all_done) + self.kernels_stage.plan()
                + [("results", self.results_done())])

    def needs_model(self) -> bool:
        """New embeddings or gradient features are needed (GPU time)."""
        plan = dict(self.plan())
        return not plan["embeddings"] or not plan["grads"]

    def results_done(self) -> bool:
        """Results with exactly this spec exist."""
        p = self.s.result_dir / "run.json"
        return p.exists() and json.loads(p.read_text()).get("spec") == json.loads(json.dumps(self.result_spec, default=str))

    # model
    def model(self):
        """The loaded model (loaded on first use)."""
        if self.lm is None:
            from mlops.loading import load_model
            ck = str(self.s.checkpoint) if self.s.checkpoint else None
            self.log(f"loading {self.cfg['model']['name']} | weights {ck or 'pre-trained (no fine-tuning)'}")
            self.lm = load_model(self.cfg, training=False, checkpoint_dir=ck)
        return self.lm

    def release(self) -> None:
        """Drop the loaded model (sweeps run many combinations in one process)."""
        import gc
        self.lm = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - no CUDA
            pass

    # stages
    def embeddings(self):
        return self.embeddings_stage.get()

    def probes(self, emb):
        return self.probe_stage.get(emb)

    def kernels(self, emb, probes):
        """Every fold's ``FoldKernels`` (computing the gradient features first if a fold needs them)."""
        if not self.kernels_stage.all_done:
            self.grads_stage.ensure(emb, probes)
        return self.kernels_stage.get(emb, probes, self.grads_stage)

    def run(self, force: bool = False) -> Path:
        """Run what is not cached; returns the result folder."""
        if self.results_done() and not force:
            self.log(f"results with these settings already exist: {self.s.result_dir} (--force recomputes)")
            return self.s.result_dir
        self.log(f"{self.N} designs ({self.data.n_seen} seen, {self.N - self.data.n_seen} clean), {len(self.folds)} folds, "
                 f"targets {self.targets.names} -> {self.s.result_dir}")
        emb = self.embeddings()
        probes = self.probes(emb)
        kernels = self.kernels(emb, probes)
        with folder_lock(self.s.result_dir):
            if self.s.per_target:
                from .evaluate_per_target import evaluate_per_target
                ev = evaluate_per_target(
                    self, emb, probes, kernels,
                    tune_lambda=self.s.tune_lambda,
                    lambda_grid=self.s.lambda_grid,
                    center=self.s.center_kernel,
                )
            else:
                ev = evaluate(self, emb, probes, kernels)
            write_results(self, ev)
        self.log(f"results -> {self.s.result_dir}")
        self.log("pooled over all validation designs:\n" + summary_table(ev.summary, self.targets.names))
        return self.s.result_dir
