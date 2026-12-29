"""Which DeepRTL rows are trained on, in what proportions and in what order (``data.deeprtl``).

    "deeprtl": {
      "categories": {"line_level": 0.0, "functional": 1.0, "specs": 1.0},   # share of each category to keep
      "mix_share":  null,                       # or target shares of the final mix, e.g. {"functional": 0.5, "specs": 0.5}
      "curriculum": "mix",                      # "mix" / null: all shuffled together; or an order of categories
      "replay":     0.0                         # curriculum: share of earlier stages mixed into each later stage
    }

* ``categories``: the fraction of a category's **training** rows to keep, after filtering, deduplication,
  the leak removal and the split (0 = the category is not used at all, not even in validation; 1 = all rows).
  Rows are kept by a hash of their text, so the same rows are kept for every model.
* ``mix_share``: instead of fractions, the shares each category should have in the final training mix. The
  largest mix with exactly these shares is taken (each category is down-sampled, never repeated). With
  ``mix_share``, every category it names must have ``categories`` 1.0 and every other category 0.0, so the
  two settings can never disagree silently.
* ``curriculum``: a list of the used categories (each once) trains on them one after another, e.g.
  ``["line_level", "specs", "functional"]``; "mix" or null shuffles them together. Each stage is one pass over
  its own rows; one learning-rate schedule spans all stages (see mlops/training/curriculum.py).
* ``replay``: in a curriculum, every stage after the first also gets ``replay`` x its size of rows drawn from
  the earlier stages (0 = hard stages).

Validation keeps every used category, unsampled, so per-category losses are comparable between runs.
"""
from __future__ import annotations

import hashlib

from .categories import CATEGORIES

DEFAULTS = {"categories": {"line_level": 0.0, "functional": 1.0, "specs": 1.0}, "mix_share": None,
            "curriculum": "mix", "replay": 0.0}


class DeepRTLConfigError(SystemExit):
    """A ``data.deeprtl`` setting that cannot be applied as written."""


def settings(dcfg: dict) -> dict | None:
    """The validated ``data.deeprtl`` section (None = off: DeepRTL rows are used without categories).

    Raises:
        DeepRTLConfigError: an unknown category, a fraction outside [0, 1], shares that do not sum to 1,
            fractions that contradict ``mix_share``, or a curriculum that is not exactly the used categories.
    """
    d = dcfg.get("deeprtl")
    if d is None:
        return None
    s = {**DEFAULTS, **d, "categories": {**DEFAULTS["categories"], **(d.get("categories") or {})}}
    bad = sorted(set(s["categories"]) - set(CATEGORIES))
    if bad:
        raise DeepRTLConfigError(f"data.deeprtl.categories: unknown {bad}; the categories are {list(CATEGORIES)}")
    for c, f in s["categories"].items():
        if not isinstance(f, (int, float)) or isinstance(f, bool) or not 0 <= f <= 1:
            raise DeepRTLConfigError(f"data.deeprtl.categories.{c} = {f!r}: a fraction in [0, 1] is needed")
    if s["mix_share"] is not None:
        share = s["mix_share"]
        if not isinstance(share, dict):
            raise DeepRTLConfigError(f"data.deeprtl.mix_share = {share!r}: a mapping category -> share is needed")
        bad = sorted(set(share) - set(CATEGORIES))
        if bad:
            raise DeepRTLConfigError(f"data.deeprtl.mix_share: unknown {bad}; the categories are {list(CATEGORIES)}")
        if not isinstance(share, dict) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0
                                              for v in share.values()) or abs(sum(share.values()) - 1) > 1e-6:
            raise DeepRTLConfigError(f"data.deeprtl.mix_share {share}: shares must be >= 0 and sum to 1")
        wrong = [c for c in CATEGORIES if s["categories"][c] != (1.0 if share.get(c, 0) > 0 else 0.0)]
        if wrong:
            raise DeepRTLConfigError(
                f"data.deeprtl: mix_share {share} and categories {s['categories']} disagree for {wrong}. With "
                "mix_share, set categories to 1.0 for every category it names and 0.0 for the others (or drop "
                "mix_share and use the fractions alone).")
    used = used_categories(s)
    if not used:
        raise DeepRTLConfigError("data.deeprtl: every category is off (all fractions 0); nothing to train on")
    cur = s["curriculum"]
    if cur not in (None, "mix"):
        if not isinstance(cur, list) or sorted(cur) != sorted(used) or len(set(cur)) != len(cur):
            raise DeepRTLConfigError(
                f"data.deeprtl.curriculum {cur!r}: list every used category exactly once ({used}), "
                "or use \"mix\"")
    if isinstance(s["replay"], bool) or not isinstance(s["replay"], (int, float)) or not 0 <= s["replay"] < 1:
        raise DeepRTLConfigError(f"data.deeprtl.replay = {s['replay']}: a share in [0, 1) is needed")
    if s["replay"] and cur in (None, "mix"):
        raise DeepRTLConfigError("data.deeprtl.replay is set but there is no curriculum (curriculum = \"mix\")")
    return s


def used_categories(s: dict) -> list[str]:
    """The categories with a fraction above 0, in ``CATEGORIES`` order."""
    return [c for c in CATEGORIES if s["categories"][c] > 0]


def stages(s: dict | None) -> list[str]:
    """The curriculum stages in training order; ``["mix"]`` when everything is trained together."""
    if s is None or s["curriculum"] in (None, "mix"):
        return ["mix"]
    return list(s["curriculum"])


def unit(text: str, seed: int, salt: str) -> float:
    """A number in [0, 1) fixed by the text: rows are sampled by it, the same rows for every model and run."""
    return int(hashlib.md5(f"{salt}:{seed}:{text}".encode()).hexdigest()[:8], 16) / 2**32


def sample_train(categories: list[str], texts: list[str], s: dict, seed: int) -> tuple[list[int], dict]:
    """Indices of the training rows to keep (``categories`` / ``mix_share``) and what was done.

    Args:
        categories: category of every training row ("other" for rows of other sources, always kept).
        texts: prompt + response of every row (fixes the sampling).
        s: the validated settings.
        seed: run seed.

    Returns:
        ``(kept indices in the original order, report)``; the report gives, per category, rows available,
        kept and the fraction or share used.
    """
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(categories):
        by_cat.setdefault(c, []).append(i)
    target: dict[str, int] = {}
    if s["mix_share"] is not None:
        share = {c: v for c, v in s["mix_share"].items() if v > 0}
        empty = [c for c in share if not by_cat.get(c)]
        if empty:                                                # the largest mix with these shares would be empty
            raise DeepRTLConfigError(f"data.deeprtl.mix_share {s['mix_share']}: no training rows of {empty} "
                                     f"(rows per category: { {c: len(i) for c, i in by_cat.items()} })")
        total = min(len(by_cat[c]) / v for c, v in share.items())
        target = {c: int(share[c] * total) for c in share}
        mode = "mix_share"
    else:
        target = {c: int(round(s["categories"][c] * len(by_cat.get(c, [])))) for c in CATEGORIES if c in by_cat}
        mode = "categories"
    keep, report = set(), {"mode": mode, "per_category": {}}
    for c, idx in by_cat.items():
        if c not in CATEGORIES:                                  # rows of other sources: untouched
            keep.update(idx)
            report["per_category"][c] = {"available": len(idx), "kept": len(idx)}
            continue
        n = target.get(c, 0)
        chosen = sorted(idx, key=lambda i: unit(texts[i], seed, "deeprtl-sample"))[:n]
        keep.update(chosen)
        report["per_category"][c] = {"available": len(idx), "kept": len(chosen),
                                     ("share" if mode == "mix_share" else "fraction"):
                                         (s["mix_share"] or {}).get(c, 0) if mode == "mix_share" else s["categories"][c]}
    return sorted(keep), report
