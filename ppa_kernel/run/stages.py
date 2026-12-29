"""The cached stages of a run: embeddings -> probes -> gradient features -> kernels.

Every stage has the same shape: it builds its cache folder(s) from a *spec* (everything its result depends
on, including the keys of the stages it reads, so a change anywhere upstream gives new folders downstream),
reports whether it is cached (``plan``), and ``get`` computes what is missing (under a folder lock) and loads
the result. The results stage (KRR + metrics) is in ``evaluate.py`` / ``report.py``.

**STAGE_VERSIONS.** A spec covers the *settings*; the *code* is covered by the stage's version number, which is
part of its spec. When a change makes a stage compute something else, bump that stage's version (and the
stages after it read its key, so they follow): old caches are then not reused. ``tests/golden/ppa_kernel.json``
records the versions with the golden numbers, so changed numbers without a bumped version fail the test.
"""
from __future__ import annotations

import hashlib
import shutil
import time
from dataclasses import dataclass

import numpy as np

from embedding.pipelines.designs import cache_fingerprint

from ..features.layout import PieceLayout
from ..gradients.linear_probe import LinearProbe, fit_probe
from ..kernels import FoldKernels, RowStore, device_of, lora_kernels, probe_kernel
from .store import ShardManifest, Stage, save_json, save_npy, save_npz

STAGE_VERSIONS = {"embeddings": 1, "probe": 1, "grads": 1, "kernels": 1, "results": 1}


def versioned(root, name: str, spec: dict) -> Stage:
    """The cache ``Stage`` of ``name`` with its code version in the spec."""
    return Stage(root, name, {**spec, "version": STAGE_VERSIONS[name]})


def ids_key(ids) -> str:
    """Hash of a list of design ids (order matters)."""
    return hashlib.md5("|".join(ids).encode()).hexdigest()


def targets_spec(run) -> dict:
    """What the targets of a run are: names, transforms, kind and a hash of the values themselves."""
    t = run.targets
    return {"names": t.names, "kinds": t.kinds, "kind": run.k["targets"]["kind"],
            "values": hashlib.md5(np.ascontiguousarray(t.Y, dtype=np.float64).tobytes()).hexdigest()}


# ---------------------------------------------------------------------------------------------- results of stages
@dataclass
class Embeddings:
    """Every design's vector and chunk vectors (no gradients).

    Attributes:
        ids: design ids, in run order.
        E: [N, D] design vectors.
        chunk_vecs: [C, D] chunk vectors of all designs, design after design.
        owner: [C] design index of every chunk.
        ntok: [C] token count of every chunk.
    """
    ids: list
    E: np.ndarray
    chunk_vecs: np.ndarray
    owner: np.ndarray
    ntok: np.ndarray

    def chunks_of(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """``(chunk vectors, token counts)`` of design i."""
        starts = np.concatenate([[0], np.cumsum(np.bincount(self.owner, minlength=len(self.ids)))])
        return self.chunk_vecs[starts[i]:starts[i + 1]], self.ntok[starts[i]:starts[i + 1]]


@dataclass
class FoldProbe:
    """A fold's probe and the target standardisation it was fitted with (both from training designs only)."""
    probe: LinearProbe
    y_mean: np.ndarray
    y_sd: np.ndarray

    def standardize(self, Yt: np.ndarray) -> np.ndarray:
        return (Yt - self.y_mean) / self.y_sd

    def unstandardize(self, P: np.ndarray) -> np.ndarray:
        return P * self.y_sd + self.y_mean

    def z(self, E: np.ndarray) -> np.ndarray:
        """Standardised embeddings (e - mu) / sigma in float64 (numpy: no device involved)."""
        p = self.probe
        return (E.astype(np.float64) - p.mu.double().cpu().numpy()) / p.sigma.double().cpu().numpy()


# ---------------------------------------------------------------------------------------------- stages
class EmbeddingsStage:
    """Every representative's chunk vectors and design vector, no gradients (``gradients/diff_embed.py``)."""

    def __init__(self, run):
        self.run = run
        self.cache = versioned(run.root, "embeddings", {
            "data": run.data.fingerprint(), "vectors": cache_fingerprint(run.cfg, run.s.checkpoint),
            "ids": ids_key(run.ids)})

    def plan(self) -> list[tuple[str, bool]]:
        return [("embeddings", self.cache.done)]

    def get(self) -> Embeddings:
        if not self.cache.done:
            with self.cache.lock():
                if not self.cache.done:
                    self._compute()
        z = np.load(self.cache.dir / "embeddings.npz")
        if list(z["ids"]) != self.run.ids:
            raise RuntimeError(f"{self.cache.dir}: cached embeddings are for other designs")
        return Embeddings(list(z["ids"]), z["E"], z["chunk_vecs"], z["owner"], z["ntok"])

    def _compute(self) -> None:
        from ..gradients.diff_embed import DiffEmbedder
        run = self.run
        diff = DiffEmbedder(run.cfg, run.model())
        E, vecs, owner, ntok = [], [], [], []
        t0 = time.time()
        for i, e in enumerate(run.data.entries):
            v, cv, nt = diff.embed(run.data.text(e))
            E.append(v)
            vecs.append(cv)
            owner += [i] * len(cv)
            ntok.append(nt)
            if (i + 1) % 50 == 0:
                run.log(f"embeddings {i + 1}/{run.N} ({time.time() - t0:.0f} s)")
        save_npz(self.cache.dir / "embeddings.npz", ids=np.array(run.ids), E=np.stack(E),
                 chunk_vecs=np.concatenate(vecs), owner=np.array(owner), ntok=np.concatenate(ntok))
        self.cache.finish()
        run.log(f"embeddings: {run.N} designs -> {self.cache.dir}")


class ProbeStage:
    """Per fold: target standardisation and a ridge probe fitted on the fold's training designs."""

    def __init__(self, run, embeddings: EmbeddingsStage):
        self.run = run
        self.caches = [versioned(run.root, "probe", {
            "embeddings": embeddings.cache.key, "train": ids_key([run.ids[i] for i in fold.train]),
            "targets": targets_spec(run), "lambda": run.k["probe"]["lambda"]}) for fold in run.folds]

    def plan(self) -> list[tuple[str, bool]]:
        return [(f"probe fold {f}", c.done) for f, c in enumerate(self.caches)]

    def get(self, emb: Embeddings) -> list[FoldProbe]:
        out = []
        for fold, cache in zip(self.run.folds, self.caches):
            if not cache.done:
                with cache.lock():
                    if not cache.done:
                        self._compute(cache, emb.E, fold.train)
            z = np.load(cache.dir / "probe.npz")
            out.append(FoldProbe(LinearProbe.from_state(z), z["y_mean"], z["y_sd"]))
        return out

    def _compute(self, cache: Stage, E: np.ndarray, train: np.ndarray) -> None:
        Yt = self.run.targets.Yt[train]
        mean, sd = Yt.mean(0), Yt.std(0)
        sd[sd == 0] = 1.0
        probe = fit_probe(E[train], (Yt - mean) / sd, self.run.k["probe"]["lambda"])
        save_npz(cache.dir / "probe.npz", y_mean=mean, y_sd=sd, **probe.state())
        cache.finish()


class GradsStage:
    """Transformed gradient features of every design, fold and LoRA seed, in resumable shards.

    For every LoRA seed and every design: one forward per chunk and folds x d backward passes
    (``gradients/raw_grad.py``); rows stored per fold in ``seed_<s>/shard_<j>/{plus,minus|values}<fold>.npy``.
    """

    # What the features depend on. Not here: how they are computed (gradient_checkpointing, backward_batch,
    # shard_designs), which changes time and memory only, like kernel.device / tile_columns for the kernels.
    NTK_KEYS = ("lora_r", "lora_alpha", "lora_seeds", "transform", "keep")

    def __init__(self, run, embeddings: EmbeddingsStage, probes: ProbeStage):
        self.run = run
        self.cache = versioned(run.root, "grads", {
            "embeddings": embeddings.cache.key, "probes": [c.key for c in probes.caches],
            "ntk": {key: run.k["ntk"][key] for key in self.NTK_KEYS}})

    @property
    def features_available(self) -> bool:
        """Complete, and the features not yet deleted after use."""
        return self.cache.done and not self.cache.info().get("features_deleted")

    def plan(self, kernels_done: bool) -> list[tuple[str, bool]]:
        """Cached when its features exist, or when no kernel needs them any more."""
        return [("grads", kernels_done or self.features_available)]

    def ensure(self, emb: Embeddings, probes: list[FoldProbe]) -> None:
        """Compute the features unless they exist (again, if they were deleted after use)."""
        if self.cache.done and not self.features_available:
            self.run.log("the gradient features were deleted after use; computing them again")
            self.cache.reset()
        if self.cache.done:
            return
        with self.cache.lock():
            if not self.cache.done:
                self._compute(emb, probes)

    def seed_folder(self, seed: int):
        return self.cache.dir / f"seed_{seed}"

    def layout(self) -> PieceLayout:
        return PieceLayout.from_json(self.cache.info()["layout"])

    def delete_features(self) -> None:
        """Delete the shards once every fold's kernels are stored (``ntk.keep_features = false``)."""
        for seed in self.run.k["ntk"]["lora_seeds"]:
            for shard in self.seed_folder(seed).glob("shard_*"):
                shutil.rmtree(shard)
        info = self.cache.info()
        self.cache.finish({k: v for k, v in info.items() if k not in ("stage", "key", "spec")} | {"features_deleted": True})
        self.run.log("gradient features deleted (ntk.keep_features=false); the kernels are kept")

    # ------------------------------------------------------------------ computing
    def _compute(self, emb: Embeddings, probes: list[FoldProbe]) -> None:
        from ..gradients.raw_grad import RawGrad
        from .progress import Progress, describe_features
        run, n = self.run, self.run.k["ntk"]
        rg = RawGrad(run.k, run.cfg, run.model())
        layout = rg.layout
        save_json(self.cache.dir / "layout.json", layout.to_json())
        models = [p.probe for p in probes]
        size = n["shard_designs"]
        shards = [list(range(s, min(s + size, run.N))) for s in range(0, run.N, size)]
        run.log(describe_features(run, layout, len(emb.ntok), self.cache.dir))
        progress = Progress(run.log, total=run.N * len(n["lora_seeds"]))
        nonzero = np.zeros(len(layout.names), dtype=bool)
        for seed in n["lora_seeds"]:
            rg.set_seed(seed)
            manifest = ShardManifest(self.seed_folder(seed))
            done = manifest.done()
            for j, designs in enumerate(shards):
                if j in done:
                    progress.skip(len(designs))
                    continue
                nz = self._shard(rg, emb, models, designs, manifest.folder / f"shard_{j:05d}")
                manifest.add(j, designs=[run.ids[i] for i in designs], nonzero=np.flatnonzero(nz).tolist())
                progress.step(len(designs), f"grads seed {seed}: {designs[-1] + 1}/{run.N} designs")
            for entry in manifest.entries():
                nonzero[entry["nonzero"]] = True
        dead = [layout.names[m] for m in np.flatnonzero(~nonzero)]
        if dead:
            raise RuntimeError(f"{len(dead)} LoRA pieces have zero features for every design (e.g. {dead[:3]})")
        self.cache.finish({"layout": layout.to_json(), "n_shards": len(shards)})

    def _shard(self, rg, emb: Embeddings, models: list, designs: list[int], folder) -> np.ndarray:
        """Compute and write one shard; returns which pieces had a nonzero feature in it."""
        run, layout = self.run, rg.layout
        rows = {f: [] for f in range(len(run.folds))}
        nz = np.zeros(len(layout.names), dtype=bool)
        for i in designs:
            chunks = rg.diff.chunks(run.data.text(run.data.entries[i]))
            vecs, ntok = emb.chunks_of(i)
            if len(chunks) != len(vecs):
                raise RuntimeError(f"{run.ids[i]}: {len(chunks)} chunks now, {len(vecs)} in the embeddings")
            for f, per_out in enumerate(rg.design_features(chunks, vecs, ntok, models)):
                for pieces in per_out:                                  # outputs in order: row = design * d + k
                    rows[f].append(layout.row(pieces))
                    nz |= np.array([bool(p.any()) for p in pieces])
        for f, rs in rows.items():
            for q, key in enumerate(layout.files):
                save_npy(folder / f"{key}{f}.npy", np.stack([r[q] for r in rs]))
        return nz


class KernelsStage:
    """Per fold: LoRA kernels per block from the features (seeds averaged) and the closed-form probe kernel."""

    def __init__(self, run, grads: GradsStage, probes: ProbeStage):
        self.run = run
        self.caches = [versioned(run.root, "kernels", {
            "grads": grads.cache.key, "fold": fold.index, "probe": probes.caches[fold.index].key,
            "columns": None if fold.columns is None else ids_key(map(str, fold.columns)),
            "save_blocks": run.k["kernel"]["save_blocks"], "blocknorm": "train_rows"}) for fold in run.folds]

    @property
    def all_done(self) -> bool:
        return all(c.done for c in self.caches)

    def plan(self) -> list[tuple[str, bool]]:
        return [(f"kernels fold {f}", c.done) for f, c in enumerate(self.caches)]

    def get(self, emb: Embeddings, probes: list[FoldProbe], grads: GradsStage) -> list[FoldKernels]:
        for fold, cache in zip(self.run.folds, self.caches):
            if not cache.done:
                with cache.lock():
                    if not cache.done:
                        self._compute(cache, fold, emb, probes[fold.index], grads)
        if self.all_done and not self.run.k["ntk"]["keep_features"] and grads.features_available:
            grads.delete_features()
        return [FoldKernels.load(c.dir) for c in self.caches]

    def _compute(self, cache: Stage, fold, emb: Embeddings, probe: FoldProbe, grads: GradsStage) -> None:
        run, n, kc = self.run, self.run.k["ntk"], self.run.k["kernel"]
        layout = grads.layout()
        acc = None
        for seed in n["lora_seeds"]:
            folder = grads.seed_folder(seed)
            rows = RowStore.open(sorted(p for p in folder.glob("shard_*") if p.is_dir()), fold.index, layout.ternary)
            if rows.n_rows != run.N * run.d:
                raise RuntimeError(f"{folder}: {rows.n_rows} rows, expected {run.N * run.d}")
            part = lora_kernels(rows, layout, fold.columns, device_of(kc["device"]), kc["tile_columns"],
                                kc["save_blocks"], fold.train_rows)
            acc = part if acc is None else {key: acc[key] + part[key] for key in acc}
        S = len(n["lora_seeds"])
        Kp, dp = probe_kernel(probe.z(emb.E), run.d, n["transform"], n["keep"], fold.columns)
        for key, val in acc.items():
            save_npy(cache.dir / f"{key}.npy", (val / S).astype(np.float32 if key.startswith("block_") else np.float64))
        save_npy(cache.dir / "probe.npy", Kp)
        save_npy(cache.dir / "diag_probe.npy", dp)
        cache.finish()
        run.log(f"kernels fold {fold.index} -> {cache.dir}")
