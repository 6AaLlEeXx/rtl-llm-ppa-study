"""The dataset of a kernel run: deduplicated CircuitNet 3.0, seen / clean groups, validation folds.

1. Groups: ``embedding.pipelines.circuitnet.build_index`` + ``dedup_index`` (the code of
   ``embed --circuitnet --dedup``): one representative per group (best-written copy), labels = group means.
2. Seen / clean: from the leakage tool's output (``leakage.py``). A representative is clean only if its
   whole group is clean.
3. Folds: the clean designs, shuffled with ``validation.seed``, split into ``validation.folds`` parts;
   fold k validates on part k and trains on all seen designs plus the other clean parts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from embedding.pipelines.circuitnet import build_index, dedup_index, find_root, id_order

from .leakage import check_leakage_data, join_leakage, read_leakage, source_names  # noqa: F401  (old import path)


class CircuitNetData:
    """Representatives, their RTL text, labels, seen flags and folds.

    Attributes:
        root: the CircuitNet 3.0 folder.
        entries: one dict per representative, in id order: ``id``, ``rtl``, ``labels``, ``group``, ``seen``.
        leakage_dir: the leakage run used.

    Raises:
        SystemExit: ``dataset.data_dir`` / ``dataset.leakage_dir`` unset or wrong, or a leakage mismatch.
    """

    def __init__(self, kcfg: dict, cfg: dict):
        d = kcfg["dataset"]
        self.ignore_seen = bool(d.get("ignore_seen", False))
        if not d["data_dir"]:
            raise SystemExit("dataset.data_dir is not set: the CircuitNet 3.0 folder, e.g. dataset.data_dir=/data/circuitNetv3")
        if not d["leakage_dir"] and not self.ignore_seen:
            raise SystemExit("dataset.leakage_dir is not set: the output folder of "
                             "python tools/leakage.py <CircuitNet folder> <base config> --dedup")
        root = find_root(Path(d["data_dir"]).expanduser())
        if root is None:
            raise SystemExit(f"{d['data_dir']}: not a CircuitNet 3.0 folder (expected dataset/Final/)")
        self.root = root.resolve()
        cache = Path(cfg["data"]["cache_dir"])
        groups = dedup_index(build_index(self.root, cache), self.root, cache, d["dedup"], d["dedup_keep"])
        if d["leakage_dir"]:
            self.leakage_dir = Path(d["leakage_dir"]).expanduser().resolve()
            seen = join_leakage(groups, self.leakage_dir, d["dedup"], source_names(cfg["data"]["sources"]),
                                d["leakage_threshold"], cfg)
        else:
            self.leakage_dir = None
            seen = {e["id"]: False for e in groups}
        entries = sorted(groups, key=lambda e: id_order(e["id"]))
        if d["limit"] is not None and d["limit"] < len(entries):      # a pilot: a seeded subset of the groups
            pick = np.random.default_rng(kcfg["validation"]["seed"]).permutation(len(entries))[:d["limit"]]
            entries = [entries[i] for i in sorted(pick)]
        self.entries = [{**e, "seen": False if self.ignore_seen else seen[e["id"]]} for e in entries]

    def text(self, entry: dict) -> str:
        """The representative's Verilog text."""
        return (self.root / entry["rtl"]).read_text(errors="ignore")

    def keep(self, ids: set[str]) -> None:
        """Keep only these representatives (e.g. after dropping designs with missing targets)."""
        self.entries = [e for e in self.entries if e["id"] in ids]

    @property
    def ids(self) -> list[str]:
        return [e["id"] for e in self.entries]

    @property
    def n_seen(self) -> int:
        return sum(bool(e["seen"]) for e in self.entries)

    def folds(self, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """``[(train_index, val_index)]`` into ``entries``: validation clean only, seen always in training.

        Raises:
            SystemExit: fewer clean designs than folds.
            RuntimeError: a seen design ended up in validation (cannot happen; checked anyway).
        """
        clean = np.array([i for i, e in enumerate(self.entries) if not e["seen"]])
        if len(clean) < n_folds:
            raise SystemExit(f"{len(clean)} clean designs cannot be split into {n_folds} validation folds")
        parts = np.array_split(clean[np.random.default_rng(seed).permutation(len(clean))], n_folds)
        out = []
        for p in parts:
            val = np.sort(p)
            train = np.array(sorted(set(range(len(self.entries))) - set(val.tolist())))
            if any(self.entries[i]["seen"] for i in val):
                raise RuntimeError("a seen design in validation")
            out.append((train, val))
        return out

    def fingerprint(self) -> dict:
        """What the representatives and their seen flags depend on (part of every stage's fingerprint)."""
        h = hashlib.md5()
        for e in self.entries:
            h.update(f"{e['id']}|{','.join(e['group'])}|{int(e['seen'])}|".encode())
            h.update(hashlib.md5(self.text(e).encode()).digest())
        leak = hashlib.md5((self.leakage_dir / "dedup.csv").read_bytes()).hexdigest() if self.leakage_dir is not None else "none"
        fp = {"root": str(self.root), "designs": h.hexdigest(), "n": len(self.entries), "leakage_dedup_csv": leak}
        if self.ignore_seen:
            fp["ignore_seen"] = True
        return fp
