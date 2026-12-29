"""Leak-safe train / validation split (``data.split_by = "similarity"``, the default).

Goal: no validation module has a near-copy in training. A random row split puts the two directions and the
two description types of one module on both sides (48 % of DeepRTL's validation module rows had a sibling in
training), and near-copies of a module (renamed signals, another drive strength) leak just as well.

How (no transitive chaining, so validation stays a random, representative sample):

1. Rows are grouped by the code they are about (``codekeys.row_key``): all rows of one module share a group.
   DeepRTL rows take the code from where the dataset puts it, so a module without ``endmodule`` or with an
   unusual header is grouped and compared like any other.
2. Module groups are taken into validation in a random order (fixed by the group key and the seed) until
   ``val_fraction`` of the module rows are there. Validation is therefore a random sample of modules, not of
   clusters (and not biased to small groups, as taking the groups that appear last in the shuffled rows is).
3. **Purge.** Every training module whose token 5-gram Jaccard similarity to *any* validation module is at
   least ``split_threshold`` (0.8, the threshold calibrated on CircuitNet's PPA labels, see the paper) is
   dropped from training - not moved, so validation is unchanged. Similarity is measured to validation
   code only, so nothing chains. Code is compared module by module (the whole code when it has no complete
   module). Modules shorter than ``split_min_tokens`` tokens (30) cannot be compared
   reliably by Jaccard; identical copies of them still share a group, near-copies are not searched (counted
   in the report).
4. Line rows (DeepRTL ``line_level``) have no module. A line that occurs only in validation modules goes to
   validation; a line in no module goes to validation with probability ``val_fraction`` (fixed by its text);
   every other line stays in training. A line shared with training modules is common code, not a leak.

The search is MinHash / LSH over token 5-grams with an exact Jaccard check of every candidate
(embedding/rtl/similarity.py): no false matches, and a pair at J >= 0.8 is missed with probability < 0.001.
"""
from __future__ import annotations

from embedding.rtl.similarity import LSHIndex

from .codekeys import code_units, module_lines
from .deeprtl.selection import unit


def similarity_split(keys: list[str], mods: list[str | None], val_fraction: float, threshold: float,
                     min_tokens: int, seed: int) -> tuple[list[int], list[int], list[int], dict, list[tuple]]:
    """Split rows into train / validation with no near-copy of a validation module left in training.

    Args:
        keys: group key of every row (``codekeys.row_key``), rows in their (already shuffled) order.
        mods: code of every row (``codekeys.row_key``; None for line rows and rows without code).
        val_fraction: share of the module rows to put in validation.
        threshold: Jaccard similarity at or above which a training module is a near-copy (above 1: no purge,
            the ``"module"`` split).
        min_tokens: modules with fewer tokens are not searched for near-copies.
        seed: fixes which line-only rows go to validation.

    Returns:
        ``(train indices, validation indices, purged indices, report, purge pairs)``; a purge pair is
        ``(training group key, validation group key, jaccard)``. Indices keep the row order.
    """
    order, size, mod_of = [], {}, {}
    for i, (k, m) in enumerate(zip(keys, mods)):
        if k.startswith("l:"):
            continue
        if k not in size:
            order.append(k)
            size[k] = 0
            mod_of[k] = m
        size[k] += 1
    n_mod_rows = sum(size.values())
    want = max(1, int(n_mod_rows * val_fraction)) if n_mod_rows else 0
    val_groups, n = set(), 0
    # groups in an order fixed by their key and the seed - not by first appearance, which would favour
    # groups whose first row comes late, i.e. small groups (a 4-row module rarely first appears at the end)
    for k in sorted(order, key=lambda k: unit(k, seed, "val-group")):
        if n >= want:
            break
        val_groups.add(k)
        n += size[k]

    # ---- purge: training code that is a near-copy of validation code
    index, val_key_of = LSHIndex(), []
    for k in sorted(val_groups):
        for toks in code_units(mod_of[k]) if mod_of[k] else []:
            if len(toks) >= min_tokens:
                index.add(toks)
                val_key_of.append(k)
    purged, pairs, short = set(), [], 0
    for k in order:
        if k in val_groups or not mod_of[k] or threshold > 1:
            continue
        units = [t for t in code_units(mod_of[k]) if len(t) >= min_tokens]
        if not units:
            short += 1
            continue
        sim, j = max(index.best(t) for t in units)
        if sim >= threshold:
            purged.add(k)
            pairs.append((k, val_key_of[j], round(sim, 4)))

    # ---- line rows: by where their line occurs
    val_lines, train_lines = set(), set()
    for k in order:
        if mod_of[k] and k not in purged:
            (val_lines if k in val_groups else train_lines).update(module_lines(mod_of[k]))
    line_to_val, line_val_only, line_free_val = set(), 0, 0
    for k in {k for k in keys if k.startswith("l:")}:
        line = k[2:]
        if line in val_lines and line not in train_lines:
            line_to_val.add(k)
            line_val_only += 1
        elif line not in val_lines and line not in train_lines and unit(line, seed, "line-split") < val_fraction:
            line_to_val.add(k)
            line_free_val += 1

    train, val, drop = [], [], []
    for i, k in enumerate(keys):
        if k in val_groups or k in line_to_val:
            val.append(i)
        elif k in purged:
            drop.append(i)
        else:
            train.append(i)
    report = {"method": "similarity" if threshold <= 1 else "module", "val_fraction": val_fraction,
              "threshold": threshold if threshold <= 1 else None, "min_tokens": min_tokens,
              "module_groups": len(order), "val_module_groups": len(val_groups), "val_rows": len(val),
              "train_rows": len(train), "purged_groups": len(purged), "purged_rows": len(drop),
              "train_modules_not_searched_below_min_tokens": short,
              "val_groups_searchable": len(set(val_key_of)),
              "val_groups_without_code": sum(not mod_of[k] for k in val_groups),
              "line_groups_to_val_only_in_val_modules": line_val_only,
              "line_groups_to_val_in_no_module": line_free_val}
    return train, val, drop, report, pairs
