"""Which training rows each pass over the data sees, in what order: one shuffled mix, or curriculum stages.

``data.deeprtl.curriculum`` (mlops/data/deeprtl/selection.py):

* ``"mix"`` (default): ``training.epochs`` passes over all training rows - exactly the batches of the
  trainer before curriculum existed (``length_grouped_batches(lengths, mb, seed + pass)``);
* a list of categories, e.g. ``["functional", "specs"]``: the stages one after another, each
  ``training.epochs`` passes over its own rows. With ``replay`` r > 0, every stage after the first also
  gets r x (its size) rows drawn from the earlier stages (fixed by the seed; a new draw per stage).

An optimizer step is ``grad_accum_steps`` consecutive micro-batches of ``micro_batch_size`` rows (a step may
run over the end of a pass into the next one). ``step_plan`` lays the steps out; with
``training.max_tokens_per_micro_batch`` the rows of each step are re-packed into micro-batches under a token
budget (``mlops/data/batching.py``, ``pack_by_tokens``) - the same rows per step, so the same updates up to
floating-point order, in fewer forward passes.

One learning-rate schedule spans all passes; the trainer keeps the pass number and the batch inside it
(``state["epoch"]`` / ``state["batch_in_epoch"]``), so a resumed run continues in the same stage at the same
batch. The plan's fingerprint is stored with the training state, and a resume with another plan stops.
A curriculum that ``training.max_steps`` would cut stops too (a stage would silently be cut or skipped).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from mlops.data import length_grouped_batches, pack_by_tokens
from mlops.data.deeprtl import settings, stages


class CurriculumError(SystemExit):
    """A curriculum that cannot be trained as configured."""


def plan(cfg: dict, categories: list[str] | None) -> list[dict]:
    """The passes of a run: ``[{"stage": name, "rows": row indices or None (= all rows)}, ...]``.

    Args:
        cfg: resolved config (``data.deeprtl``, ``training.epochs``, ``seed``).
        categories: ``category`` of every training row (None: the cache predates categories).
    """
    s = settings(cfg["data"])
    order, epochs = stages(s), cfg["training"]["epochs"]
    if order == ["mix"]:
        return [{"stage": "mix", "rows": None} for _ in range(epochs)]
    if categories is None:
        raise CurriculumError("data.deeprtl.curriculum needs the category of every training row, but the data "
                              "cache predates categories; rebuild it (another data.cache_dir, or delete the "
                              "cache folder named in runs/<run>/data.json)")
    other = sorted(set(categories) - set(order))
    if other:
        raise CurriculumError(f"data.deeprtl.curriculum {order}: training rows of {other} belong to no stage "
                              "(rows of other sources); use curriculum \"mix\" or remove those sources")
    out, seen = [], []
    for k, cat in enumerate(order):
        own = [i for i, c in enumerate(categories) if c == cat]
        if not own:
            raise CurriculumError(f"data.deeprtl.curriculum: no training rows of {cat!r}")
        rows = own
        if s["replay"] and seen:
            n = min(int(round(s["replay"] * len(own))), len(seen))
            rep = np.random.default_rng([cfg["seed"], k]).choice(np.asarray(seen), size=n, replace=False)
            rows = sorted(own + rep.tolist())
        out += [{"stage": cat, "rows": rows} for _ in range(epochs)]
        seen += own
    return out


def fingerprint(passes: list[dict]) -> str:
    """Short id of a plan (stages and their rows); "mix" for the plain shuffled passes."""
    if all(p["rows"] is None for p in passes):
        return "mix"
    return hashlib.md5(json.dumps([[p["stage"], p["rows"]] for p in passes]).encode()).hexdigest()[:12]


def pass_batches(p: dict, k: int, lengths: list[int], mb: int, seed: int) -> list[list[int]]:
    """Micro-batches (training row indices) of pass number ``k``."""
    if p["rows"] is None:
        return length_grouped_batches(lengths, mb, seed + k)
    sub = length_grouped_batches([lengths[i] for i in p["rows"]], mb, seed + k)
    return [[p["rows"][i] for i in b] for b in sub]


def n_batches(p: dict, n_rows: int, mb: int) -> int:
    """Micro-batches in a pass."""
    return -(-(n_rows if p["rows"] is None else len(p["rows"])) // mb)


def step_plan(passes: list[dict], epoch: int, batch_in_epoch: int, lengths, mb: int, accum: int, seed: int,
              n_steps: int, budget: int | None = None) -> list[dict]:
    """The next ``n_steps`` optimizer steps from position (``epoch``, ``batch_in_epoch``).

    Each step is ``{"micro": [row lists], "weights": [loss weight per micro-batch], "epoch", "batch_in_epoch":
    the position after the step, "stage_start": stage name if the step starts a curriculum stage, else None}``.

    Without a budget the micro-batches are the ``accum`` length-grouped batches of ``micro_batch_size`` rows,
    each weighted 1 / accum (``weights`` None: the loop divides by accum) - exactly the loop before budgets
    existed. With a budget the step's rows are packed
    into micro-batches of at most ``budget`` padded tokens, each weighted (its rows) / (the step's rows): the
    loss of a micro-batch is a mean over its rows, so the step's gradient is the mean over the step's rows
    either way.
    """
    out, e, b = [], epoch, batch_in_epoch
    batches = pass_batches(passes[e], e, lengths, mb, seed) if e < len(passes) else []
    for _ in range(n_steps):
        micro, stage_start = [], None
        while len(micro) < accum:
            while b >= len(batches):                          # this pass is used up: the next one
                e, b = e + 1, 0
                if e >= len(passes):
                    raise RuntimeError(f"ran out of data passes after {len(out)} of {n_steps} planned steps")
                batches = pass_batches(passes[e], e, lengths, mb, seed)
            if b == 0 and passes[e]["rows"] is not None:
                stage_start = stage_start or passes[e]["stage"]
            micro.append(batches[b])
            b += 1
        if budget:
            rows = [i for m in micro for i in m]
            micro = pack_by_tokens(rows, lengths, budget)
            weights = [len(m) / len(rows) for m in micro]
        else:
            weights = None                                    # loss / accum per micro-batch, as always
        out.append({"micro": micro, "weights": weights, "epoch": e, "batch_in_epoch": b, "stage_start": stage_start})
    return out


def total_steps(passes: list[dict], n_rows: int, mb: int, accum: int, max_steps) -> int:
    """Optimizer steps of the run: all passes, or ``max_steps`` if smaller (a curriculum must not be cut)."""
    full = sum(n_batches(p, n_rows, mb) for p in passes) // accum
    steps = min(max_steps or 10**12, full)
    if steps < full and any(p["rows"] is not None for p in passes):
        ends, done = [], 0
        for p in passes:
            done += n_batches(p, n_rows, mb)
            ends.append(f"{p['stage']} until step {done // accum}")
        raise CurriculumError(
            f"training.max_steps = {max_steps} stops the curriculum before its end ({full} steps: "
            f"{' -> '.join(ends)}), so a stage would be cut or skipped. Set training.max_steps=null (or "
            f">= {full}), or train on fewer rows (data.deeprtl.categories)")
    return steps
