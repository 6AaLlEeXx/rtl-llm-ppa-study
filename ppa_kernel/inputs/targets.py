"""Target values of the designs and their transforms.

``kind: "ppa"`` takes CircuitNet's labels (``embedding.pipelines.circuitnet.LABELS``: power_total, wns,
tns, max_at, n_endpoints, n_cells). ``kind: "custom"`` takes providers registered here::

    @register_target("my_metric")
    def my_metric(entries, data):           # entries: the dataset's design dicts; data: the CircuitNetData
        return np.array([...])              # one value per entry (NaN = missing)

Each target is transformed (``targets.transforms``): ``log10`` (values must be > 0), ``signed_log``
(sign(y) * log10(1 + |y|), for values around 0 such as TNS) or ``none``. Models are fitted on the
transformed, standardised values; metrics are reported on the original scale.

``prepare_targets`` builds the run's ``TargetTable``: values of every design, designs with a missing value
dropped (``targets.drop_missing``) or stopped on, and the transformed values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from embedding.pipelines.circuitnet import LABELS

TARGETS: dict[str, Callable] = {}


def register_target(name: str):
    """Register a custom target provider under ``name`` (``targets.kind = "custom"``)."""
    def wrap(fn):
        TARGETS[name] = fn
        return fn
    return wrap


FORWARD = {"log10": np.log10, "signed_log": lambda y: np.sign(y) * np.log10(1 + np.abs(y)), "none": lambda y: y}
INVERSE = {"log10": lambda t: 10.0 ** t, "signed_log": lambda t: np.sign(t) * (10.0 ** np.abs(t) - 1),
           "none": lambda t: t}


def raw_targets(tcfg: dict, entries: list[dict], data=None) -> np.ndarray:
    """``[n, d]`` target values (NaN = missing), columns in ``targets.names`` order.

    Raises:
        ValueError: an unknown PPA label or an unregistered custom target.
    """
    cols = []
    for name in tcfg["names"]:
        if tcfg["kind"] == "ppa":
            if name not in LABELS:
                raise ValueError(f"targets.names: {name!r} is not a CircuitNet label; choose from {LABELS}")
            cols.append([e["labels"][LABELS.index(name)] for e in entries])
        else:
            if name not in TARGETS:
                raise ValueError(f"targets.names: no custom target {name!r} registered "
                                 f"(registered: {sorted(TARGETS)}); see ppa_kernel/targets.py")
            values = np.asarray(TARGETS[name](entries, data), dtype=float)
            if values.shape != (len(entries),):
                raise ValueError(f"custom target {name!r} returned shape {values.shape}, expected ({len(entries)},)")
            cols.append(values)
    return np.asarray(cols, dtype=float).T


def transform_names(tcfg: dict) -> list[str]:
    """The transform of every target (``targets.transforms``; a target not listed there stops)."""
    missing = [n for n in tcfg["names"] if n not in tcfg["transforms"]]
    if missing:
        raise ValueError(f"targets.transforms has no entry for {missing}; add e.g. targets.transforms.{missing[0]}=none")
    return [tcfg["transforms"][n] for n in tcfg["names"]]


def forward(Y: np.ndarray, kinds: list[str], ids: list[str], names: list[str]) -> np.ndarray:
    """Transformed targets.

    Raises:
        ValueError: ``log10`` of a value <= 0 (listing the designs).
    """
    out = np.empty_like(Y)
    for j, kind in enumerate(kinds):
        if kind == "log10" and (Y[:, j] <= 0).any():
            bad = [ids[i] for i in np.where(Y[:, j] <= 0)[0][:5]]
            raise ValueError(f"target {names[j]}: log10 of values <= 0 (e.g. {bad}); use signed_log or none")
        out[:, j] = FORWARD[kind](Y[:, j])
    return out


def inverse(T: np.ndarray, kinds: list[str]) -> np.ndarray:
    """Back to the original scale."""
    return np.stack([INVERSE[k](T[:, j]) for j, k in enumerate(kinds)], 1)


@dataclass
class TargetTable:
    """The targets of a run's designs (after dropping designs with a missing value).

    Attributes:
        names: ``targets.names``.
        kinds: the transform of every target.
        Y: [N, d] original values.
        Yt: [N, d] transformed values (what models are fitted on).
        dropped: ids of designs left out for a missing value.
    """
    names: list[str]
    kinds: list[str]
    Y: np.ndarray
    Yt: np.ndarray
    dropped: list[str]


def prepare_targets(tcfg: dict, data, log=print) -> TargetTable:
    """Target values of ``data``'s designs; designs with a missing value are dropped from ``data`` itself.

    Raises:
        SystemExit: a design misses a value and ``targets.drop_missing`` is false.
        ValueError: a bad target name or transform (see ``raw_targets`` / ``forward``).
    """
    kinds = transform_names(tcfg)
    Y = raw_targets(tcfg, data.entries, data)
    missing = np.isnan(Y).any(1)
    dropped = [e["id"] for e, m in zip(data.entries, missing) if m]
    if dropped:
        if not tcfg["drop_missing"]:
            raise SystemExit(f"{len(dropped)} designs have a missing target value (e.g. {dropped[:5]}); "
                             "set targets.drop_missing=true to leave them out")
        log(f"{len(dropped)} designs without a value for every target are left out "
            f"(listed in results.json): {dropped[:5]}{' ...' if len(dropped) > 5 else ''}")
        data.keep({e["id"] for e, m in zip(data.entries, missing) if not m})
        Y = Y[~missing]
    return TargetTable(list(tcfg["names"]), kinds, Y, forward(Y, kinds, data.ids, tcfg["names"]), dropped)
