"""Embedding experiments: many embedding variants on all RTL designs with one trained model.

Run through ``cli.py experiments no_reasoning`` (the name is kept from when reasoning variants existed)
for either model family:

    python cli.py experiments no_reasoning     # prompts, poolings, layers, fields, robust, raw code, DeepRTL format
    python cli.py experiments no_reasoning --model llama             # the same for the LLaMA baseline
    python cli.py experiments no_reasoning --model rtlcoder          # any registry model / HF id / local path
    python cli.py experiments no_reasoning --dataset circuitnet --data-dir ~/data/circuitNetv3 --dedup   # CircuitNet 3.0 + PPA labels
    python cli.py experiments no_reasoning --variants 17-32          # only some jobs (names, numbers or ranges)

Common behaviour:

1. **Weights.** With a config, that config's run is used (for LLaMA its
   ``-llama3`` baseline run). Without one, ``runs/`` is scanned for runs of the
   model family and the one with the lowest validation NLL (bound) is taken.
   Inside a run: ``final/``, else ``best/``, else the newest checkpoint.
   ``--pretrained`` uses the model's own weights instead (always so for inference-only models
   such as RTLCoder). ``--model llada|llama|<name>`` picks the model: the config's, its LLaMA
   partner, or any registry name / HF id / path (a model the run was not trained on needs
   ``--pretrained``).
2. **Jobs.** The model is loaded once. Every *job* is one ``embed_designs`` run
   over the designs (RTL-Dataset, 62 designs, by default) and writes one *result folder*.
   Jobs the family cannot run (robust vectors, property fields on a causal LM) are skipped and
   marked as such.
3. **Outputs** under ``embeddings/experiments/inhouse/<run_name>/no_reasoning/`` (a mid-training checkpoint
   ``--checkpoint runs/<run>/checkpoints/step_000500``: ``.../<run_name>/step_000500/no_reasoning/``, so a sweep
   over checkpoints keeps one folder per checkpoint)
   (``--dataset inhouse``, the default: RTL-Dataset, or ``--data-dir`` with other designs)::

       README.md          table: result folder -> description, settings, dims, status, time
       experiment.json    the same, machine-readable, plus run / checkpoint info
       all_designs.npz    names + "<result>__<mean|tokens|yosys|yosys_ok>" for every finished result
       <result>/          design_embeddings.npz, chunk_embeddings.npz, meta.json

   Finished jobs are skipped on a rerun (``--force`` recomputes), so an
   interrupted experiment simply continues, and new jobs added to the list are the only ones computed.
   Results made before settings were added or removed (e.g. ``embedding.raw_code``, the removed
   reasoning / comments) are still recognised (``designs.comparable_embedding``).

   With ``--dataset circuitnet --data-dir <folder>`` the designs are CircuitNet 3.0's (with PPA labels) instead:
   every job is one ``embed_circuitnet`` run, results go to
   ``embeddings/experiments/circuitnet[_dedup<t>]/<run_name>/no_reasoning/<result>/`` as resumable
   packages (``--limit``, ``--package-size``, ``--dedup`` as in ``cli.py embed --circuitnet``), and
   ``all_designs.npz`` holds ``ids``, ``labels``, ``label_names`` and ``<result>__<tokens|mean>``
   (rows sorted by id).

The reasoning and in-code comment experiments were removed (``cli.py experiments reasoning|comments``
stops with a message); their old result folders are left alone.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np

from config import apply_override
from mlops.loading import family_package, load_model
from mlops.loading.weights import experiment_model, experiment_weights, weights_summary
from mlops.loading.weights import trained_run as find_weights  # noqa: F401 - the old name

from .designs import (changed_settings, designs_commit, designs_root, embed_designs, rtl_settings, select_designs,
                      settings_fingerprint)
from .options import add_circuitnet_options, add_weights_options
from .jobs import Job, no_reasoning_jobs  # noqa: F401 - importable from here
from .report import collect, collect_circuitnet, write_index


def _parser(kind: str) -> argparse.ArgumentParser:
    """Command-line options of the experiment."""
    ap = argparse.ArgumentParser(prog=f"cli.py experiments {kind}", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="config of the trained run; default: best run found in runs/")
    ap.add_argument("overrides", nargs="*", help="dotted overrides applied to every job, e.g. rtl.chunk_tokens=768")
    add_weights_options(ap, "", "embeddings/experiments/<dataset>/<model>-pretrained/")
    ap.add_argument("--dataset", choices=["inhouse", "circuitnet"], default="inhouse",
                    help="inhouse: RTL-Dataset (62 designs, default); circuitnet: CircuitNet 3.0 designs with PPA "
                         "labels, in resumable packages (needs --data-dir)")
    ap.add_argument("--data-dir", "--designs", dest="data_dir",
                    help="inhouse: folder with one sub-folder per design (default: the cloned RTL-Dataset); "
                         "circuitnet: the downloaded CircuitNet 3.0 folder")
    add_circuitnet_options(ap, "[circuitnet]")
    ap.add_argument("--only", help="comma-separated design names")
    ap.add_argument("--variants", help="comma-separated job names, numbers or ranges, e.g. 01,11,12 or 17-32")
    ap.add_argument("--out", help="output folder (default: embeddings/experiments/inhouse/<run_name>/<kind>)")
    ap.add_argument("--force", action="store_true", help="recompute jobs that are already done")
    ap.add_argument("--list", action="store_true", help="list the jobs and exit")
    return ap


def _expand_variants(spec: str) -> list[str]:
    """``--variants`` items: names or numbers; ``a-b`` (two numbers) is every number from a to b."""
    out = []
    for w in spec.split(","):
        a, _, b = w.partition("-")
        out += [str(n) for n in range(int(a), int(b) + 1)] if a.isdigit() and b.isdigit() else [w]
    return out


def _job_config(cfg: dict, job: Job) -> dict:
    """The config of one job: ``cfg`` with the job's embedding overrides.

    Every job starts with ``raw_code`` off, whatever the config sets: only the job's own overrides decide it.
    """
    vcfg = copy.deepcopy(cfg)
    base = {"raw_code": False}
    for key, value in {**base, **job.overrides}.items():
        apply_override(vcfg, f"embedding.{key}={json.dumps(value)}")
    vcfg["_config_name"] = job.name
    return vcfg


class Inhouse:
    """``--dataset inhouse``: RTL-Dataset (or ``--data-dir``) designs through ``embed_designs``; one
    ``design_embeddings.npz`` per result. A finished result is reused only if it was made with the same
    weights, settings and designs (its ``fingerprint`` in ``meta.json``)."""

    def __init__(self, args, ckpt, lm, root: Path, info: dict):
        self.args, self.ckpt, self.lm, self.root, self.info = args, ckpt, lm, root, info
        self.only = args.only.split(",") if args.only else None
        self.collect = collect

    def fingerprint(self, vcfg: dict) -> dict:
        """What the results must have been made with: weights, settings and the same designs."""
        root = designs_root(vcfg, self.args.data_dir)
        return {**settings_fingerprint(vcfg, self.ckpt), "designs": self.args.data_dir or "RTL-Dataset",
                "selected_designs (--only)": self.only, "rtl": rtl_settings(vcfg),
                "designs_commit": designs_commit(vcfg, root), "design_names": self.names(vcfg)}

    def names(self, vcfg: dict) -> list[str]:
        """The designs the job embeds now (in output order)."""
        return [d.name for d in select_designs(vcfg, designs_root(vcfg, self.args.data_dir), self.only, quiet=True)]

    def reuse(self, job: Job, entries: list[dict], vcfg: dict, dirs: dict) -> bool:
        """True (and the entries marked "done", "cached") if every result of the job is there and matches."""
        root = self.root
        if not all((root / e["name"] / "design_embeddings.npz").exists() for e in entries) or self.args.force:
            return False
        fp = self.fingerprint(vcfg)
        for e in entries:
            stored = json.loads((root / e["name"] / "meta.json").read_text()).get("fingerprint")
            changed = changed_settings(stored, fp) if stored else []     # results from before: reused ...
            if not stored and list(np.load(root / e["name"] / "design_embeddings.npz")["names"]) != fp["design_names"]:
                changed = ["designs"]                                    # ... unless they cover other designs
            if changed:
                raise SystemExit(f"[experiment] {job.name}: {root / e['name']} was made with other "
                                 f"{', '.join(changed)}; add --force to recompute it, or use another --out")
        for e in entries:
            d = np.load(root / e["name"] / "design_embeddings.npz")
            e.update(status="done", dims=int(d["mean"].shape[1]), minutes="cached")
            self.info["n_designs"] = len(d["names"])
        print(f"[experiment] {job.name}: already done, skipping")
        return True

    def run(self, job: Job, entries: list[dict], vcfg: dict, dirs: dict, t0: float) -> None:
        """Embed the designs with the job's settings and record the results (with their fingerprint)."""
        embed_designs(vcfg, designs_dir=self.args.data_dir, out=dirs["main"], only=self.only, loaded=self.lm,
                      output_dirs=dirs, weights=self.info["weights"])
        minutes, fp = round((time.time() - t0) / 60, 1), self.fingerprint(vcfg)
        for e in entries:
            d = np.load(self.root / e["name"] / "design_embeddings.npz")
            meta = json.loads((self.root / e["name"] / "meta.json").read_text())
            (self.root / e["name"] / "meta.json").write_text(json.dumps({**meta, "fingerprint": fp}, indent=2))
            e.update(status="done", dims=int(d["mean"].shape[1]), minutes=minutes)
            self.info["n_designs"] = len(d["names"])


class CircuitNet:
    """``--dataset circuitnet``: CircuitNet 3.0 designs through ``embed_circuitnet`` with the loaded model;
    resumable packages per result. A finished job is "0 to go" for ``embed_circuitnet`` (which also refuses
    results made with other settings); ``--force`` deletes the job's folders first."""

    def __init__(self, args, ckpt, lm, root: Path, info: dict, dedup: float | None):
        self.args, self.ckpt, self.lm, self.root, self.info, self.dedup = args, ckpt, lm, root, info, dedup
        self.collect = collect_circuitnet

    def reuse(self, job: Job, entries: list[dict], vcfg: dict, dirs: dict) -> bool:
        if self.args.force:
            for d in dirs.values():
                shutil.rmtree(d, ignore_errors=True)
        return False

    def run(self, job: Job, entries: list[dict], vcfg: dict, dirs: dict, t0: float) -> None:
        from .circuitnet import embed_circuitnet
        a = self.args
        embed_circuitnet(vcfg, a.data_dir, checkpoint=str(self.ckpt) if self.ckpt else None, limit=a.limit,
                         package_size=a.package_size, dedup=self.dedup, dedup_keep=a.dedup_keep, loaded=self.lm,
                         output_dirs=dirs, weights=self.info["weights"])
        for e in entries:
            lines = (self.root / e["name"] / "manifest.jsonl").read_text().splitlines()
            first = np.load(self.root / e["name"] / json.loads(lines[0])["package"])
            e.update(status="done", dims=int(first["embeddings"].shape[1]), minutes=round((time.time() - t0) / 60, 1))
            self.info["n_designs"] = sum(len(json.loads(l)["ids"]) for l in lines)


def run_jobs(jobs: list[Job], data, cfg: dict, readout, root: Path, info: dict) -> Path:
    """The job loop, the same for every dataset (``data``: ``Inhouse`` or ``CircuitNet``).

    Per job: skip it if the model family cannot run it; reuse its results if ``data`` says they are done;
    otherwise run it, recording a failure without stopping. ``README.md`` / ``experiment.json`` are rewritten
    after every job and ``all_designs.npz`` at the end.
    """
    for job in jobs:
        entries = [{"name": folder, "job": job.name, "description": desc, "overrides": job.overrides}
                   for folder, desc in job.results.values()]
        info["results"] += entries
        if any(n not in readout.CAPABILITIES for n in job.needs):
            for e in entries:
                e["status"] = "skipped (diffusion models only)"
            write_index(root, info)
            continue
        vcfg = _job_config(cfg, job)
        dirs = {out_name: str(root / folder) for out_name, (folder, _) in job.results.items()}
        if data.reuse(job, entries, vcfg, dirs):
            write_index(root, info)
            continue
        print(f"\n[experiment] === {job.name}: {job.description}")
        t0 = time.time()
        try:
            data.run(job, entries, vcfg, dirs, t0)
        except Exception as err:  # noqa: BLE001 - keep going with the other jobs
            for e in entries:
                e["status"] = f"failed: {type(err).__name__}: {str(err)[:200]}"
            print(f"[experiment] {job.name} FAILED: {err}")
        write_index(root, info)
    data.collect(root, info)
    failed = [r["name"] for r in info["results"] if r.get("status", "").startswith("failed")]
    if failed:                                 # finished, but not complete: say so and exit with an error
        raise SystemExit(f"\n[experiment] {len(failed)} result(s) FAILED: {', '.join(failed)} (details in "
                         f"{root}/README.md); the other results are written")
    print(f"\n[experiment] done -> {root}/README.md")
    return root


def run_experiment(argv: list[str], family: str, kind: str, model: str | None = None) -> Path:
    """Run an experiment from the command line (behind ``cli.py experiments <kind>``).

    Args:
        argv: command-line arguments (``--help`` lists them).
        family: "diffusion" or "autoregressive" (from ``cli.py``'s ``--model``).
        kind: "no_reasoning" (the only experiment left).
        model: a model name / HF id / path replacing the config's model (``--model <name>``); applied
            before the command-line overrides, so ``model.path=...`` can still point to local weights.

    Returns:
        The experiment folder ``embeddings/experiments/inhouse/<run_name>/<kind>`` (or ``--out``).

    Loads the model once, runs every selected job through ``embed_designs``,
    skips jobs the family cannot run and jobs that are already done (unless
    ``--force``), records failures without stopping, and keeps ``README.md`` /
    ``experiment.json`` / ``all_designs.npz`` up to date after every job.
    """
    args = _parser(kind).parse_intermixed_args(argv)
    if args.config and "=" in args.config:
        args.overrides.insert(0, args.config)
        args.config = None
    # --model <name> replaces the config's model; a causal-LM config is that family; RTLCoder: always own weights
    family, inference_only = experiment_model(args.config, args.overrides, family, model)

    if kind != "no_reasoning":
        raise SystemExit(f"the {kind!r} experiment was removed; run 'cli.py experiments no_reasoning'")
    jobs = no_reasoning_jobs()
    if args.variants:
        wanted = _expand_variants(args.variants)
        unknown = [w for w in wanted if not any(j.name == w or j.name.split("_")[0] == w.zfill(2) for j in jobs)]
        if unknown:                            # a typo would silently run fewer variants
            raise SystemExit(f"--variants: no variant {', '.join(unknown)} in {kind} (see --list)")
        jobs = [j for j in jobs if any(j.name == w or j.name.split("_")[0] == w.zfill(2) for w in wanted)]
    if args.list:
        for j in jobs:
            print(f"{j.name:34s} {j.description}\n{'':34s} {json.dumps(j.overrides)}")
            for out_name, (folder, _) in j.results.items():
                print(f"{'':34s}   -> {folder}")
        return Path(".")

    cfg, ckpt = experiment_weights(args.config, args.overrides, family, args.pretrained, args.checkpoint, inference_only)
    circuitnet = args.dataset == "circuitnet"
    if circuitnet and not args.data_dir:
        raise SystemExit("--dataset circuitnet needs --data-dir <CircuitNet 3.0 folder>")
    if circuitnet and args.only:
        raise SystemExit("--only does not apply to --dataset circuitnet (use --limit)")
    if not circuitnet and (args.dedup or args.limit is not None):
        raise SystemExit("--dedup / --limit only apply to --dataset circuitnet")
    dedup = args.dedup_threshold if args.dedup else None
    dataset = "circuitnet" + (f"_dedup{dedup:g}" if dedup is not None else "") if circuitnet else "inhouse"
    # a mid-training checkpoint (checkpoints/step_*) gets its own folder: a sweep over checkpoints never mixes
    # with (or is refused next to) the results of the run's final weights
    run_dir = Path(cfg["embeddings_dir"]) / "experiments" / dataset / cfg["run_name"]
    if ckpt is not None and Path(ckpt).name.startswith("step_"):
        run_dir = run_dir / Path(ckpt).name
    root = Path(args.out or run_dir / kind)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[experiment] {kind} | run {cfg['run_name']} | weights {ckpt or 'pre-trained (no fine-tuning)'} | "
          f"{len(jobs)} jobs -> {root}")

    lm = load_model(cfg, training=False, checkpoint_dir=str(ckpt) if ckpt else None)   # loaded once for all jobs
    readout = family_package(lm.family).readout
    info = {"experiment": kind, "run_name": cfg["run_name"], "model": cfg["model"]["name"], "family": lm.family,
            "checkpoint": str(ckpt) if ckpt else "pre-trained (no fine-tuning)",
            "weights": weights_summary(cfg, ckpt),
            "designs": args.data_dir or "RTL-Dataset (cloned)", "n_designs": None,
            "circuitnet": circuitnet, "dedup": dedup, "results": []}
    data = CircuitNet(args, ckpt, lm, root, info, dedup) if circuitnet else Inhouse(args, ckpt, lm, root, info)
    return run_jobs(jobs, data, cfg, readout, root, info)
