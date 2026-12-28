"""Which validation rows are evaluated when, and per-category metrics.

* ``training.eval_rows`` (default 512): the periodic evaluations use a fixed subset of this many rows,
  balanced over the categories (``category`` column: DeepRTL functional / specs / line_level; equal shares,
  all rows of a category that has fewer). The same rows every time, so the curve is comparable.
  ``null``: the first ``training.eval_max_batches`` length-grouped batches of all rows, as before.
* ``training.final_eval_full`` (default true): the final evaluation uses every validation row.
* ``training.eval_max_tokens_per_micro_batch`` (default null): the evaluation rows packed into micro-batches
  of at most this many padded tokens (``mlops/data/batching.py``, ``pack_by_tokens``) instead of
  ``micro_batch_size`` rows. The same rows are evaluated and the sums are exact, so the metrics are the same
  in expectation; only the random evaluation masks fall differently. No backward pass: the budget can be
  larger than the training one (``cli.py vram --eval``).

With more than one category the metrics are reported overall (token-weighted over all evaluated rows)
and per category (``nll_bound_specs``, ``acc_functional``, ...). Each category's batches hold only its
rows, and the totals are combined exactly (``objective.eval_sums`` / ``combine``), so per-category numbers
and the overall one come from the same forward passes.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from mlops.data import length_grouped_batches, pack_by_tokens


def _batches(rows: list[int], lengths: list[int], mb: int, seed: int) -> list[list[int]]:
    sub = length_grouped_batches([lengths[i] for i in rows], mb, seed, shuffle=False)
    return [[rows[i] for i in b] for b in sub]


def eval_plans(val_ds, tcfg: dict, mb: int, seed: int) -> tuple[dict, dict, dict]:
    """``(periodic, final, info)``: each plan maps a group name to its batches (validation row indices).

    The group is the row's category, or "all" when there is only one category (or none: old caches).
    ``info`` gives the rows per group of both plans, for the run's ``data.json``. With
    ``training.eval_max_tokens_per_micro_batch`` every plan's rows are re-packed by tokens.
    """
    periodic, final, info = _plans(val_ds, tcfg, mb, seed)
    budget = tcfg.get("eval_max_tokens_per_micro_batch")
    if budget:
        lengths = list(val_ds["length"])
        periodic, final = ({c: pack_by_tokens([i for b in bs for i in b], lengths, budget) for c, bs in plan_.items()}
                           for plan_ in (periodic, final))
    return periodic, final, info


def _plans(val_ds, tcfg: dict, mb: int, seed: int) -> tuple[dict, dict, dict]:
    """``eval_plans`` with micro-batches of ``micro_batch_size`` rows."""
    lengths = list(val_ds["length"])
    n = len(lengths)
    if tcfg.get("eval_rows") is None:                                     # as before categories existed
        legacy = {"all": length_grouped_batches(lengths, mb, seed, shuffle=False)[:tcfg["eval_max_batches"]]}
        final = {"all": [list(b) for b in legacy["all"]]}
        return legacy, final, {"periodic": {"all": sum(map(len, legacy["all"]))}, "final": {"all": sum(map(len, final["all"]))}}
    cats = list(val_ds["category"]) if "category" in val_ds.column_names else ["all"] * n
    if len(set(cats)) == 1:
        cats = ["all"] * n
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(cats):
        groups.setdefault(c, []).append(i)
    quota = max(1, int(tcfg["eval_rows"]) // len(groups))
    rng = np.random.default_rng(seed)
    periodic, final = {}, {}
    for c in sorted(groups):
        rows = groups[c]
        pick = sorted(rng.choice(np.asarray(rows), size=min(quota, len(rows)), replace=False).tolist())
        periodic[c] = _batches(pick, lengths, mb, seed)
        final[c] = _batches(rows, lengths, mb, seed) if tcfg.get("final_eval_full", True) else periodic[c]
    info = {"periodic": {c: sum(map(len, b)) for c, b in periodic.items()},
            "final": {c: sum(map(len, b)) for c, b in final.items()},
            "validation_rows_per_category": dict(Counter(cats))}
    return periodic, final, info


def evaluate(objective, model, plan_: dict, batches_of, ocfg: dict, mask_id, mc: int, seed: int, device) -> dict:
    """Metrics of one evaluation: overall and, with several groups, per group (``<metric>_<group>``).

    Args:
        objective: the family's objective module (``eval_sums``, ``metrics``, ``combine``).
        model: the model in eval mode.
        plan_: group -> batches (from ``eval_plans``).
        batches_of: function ``batches -> iterator of collated batches on the device``.
        ocfg, mask_id, mc: as ``objective.evaluate``.
        seed: seed of the evaluation masks (one generator for the whole evaluation).
        device: the model's device.
    """
    import torch
    if list(plan_) == ["all"]:                                    # one group: exactly objective.evaluate
        return objective.evaluate(model, batches_of(plan_["all"]), ocfg, mask_id, mc, seed=seed)
    g = torch.Generator(device=device).manual_seed(seed)
    parts = {c: objective.eval_sums(model, batches_of(b), ocfg, mask_id, mc, g) for c, b in plan_.items()}
    out = objective.metrics(objective.combine(list(parts.values())))
    for c, sums in parts.items():
        out.update({f"{k}_{c}": v for k, v in objective.metrics(sums).items()})
    return out
