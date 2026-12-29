"""Yosys backend of ``HardwareStats``: MasterRTL-style features of a simple operator graph (SOG).

MasterRTL (Fang et al., ICCAD 2023 / TCAD 2024) estimates PPA from a *bit-level* graph of simple
operators: AND, OR, XOR, NOT, 2:1 MUX and registers. Getting there from RTL text needs a synthesis
front end (elaborate parameters and generate loops, turn ``always`` blocks into registers and
multiplexers, bit-blast word-level operators, flatten the hierarchy, propagate constants). We use
Yosys for exactly that, then map onto abstract gates with ``abc -g AND,OR,XOR,MUX``. No technology
library is involved unless ``liberty`` is given.

    read_verilog ...; hierarchy -top T; proc; flatten; opt; memory -nomap; opt; techmap; opt;
    abc -g AND,OR,XOR,MUX; opt_clean; stat -json; write_json netlist.json

The netlist is turned into a graph (nodes = single-bit cells, edges = nets). Register outputs and
primary inputs start paths; register / memory inputs and primary outputs end them. Features:

* node counts per type (area-type), memory bits;
* fan-out / fan-in statistics;
* path depths in gates (max, percentiles over endpoints) and a fan-out-based critical-path delay
  ``sum(1 + alpha * fanout)`` with the count of each node type on that path (timing-type);
* ``fanout_weighted_nodes``: MasterRTL's fan-out x toggle term with a uniform toggle rate
  (a vector-less activity proxy, *not* power);
* with a liberty file: combinational / sequential area weighted by cell area.

Results are cached per design; on failure the regex backend fills what it can and the rest is NaN.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FEATURE_VERSION = "sog-v3"          # part of the cache key: change when the features change
SCRIPT_VERSION = "read-v7"          # stored in the record: cached *failures* are retried when this changes
GATES = ["and", "or", "xor", "not", "mux", "buf"]
BASE = (["sog_" + g for g in GATES] + ["sog_other", "sog_dff", "sog_latch", "sog_nodes", "memory_bits",
        "fanout_mean", "fanout_p90", "fanout_max", "fanout_sum", "fanin_mean", "num_input_bits", "num_output_bits",
        "depth_max", "depth_p50", "depth_p90", "depth_p99", "crit_delay"] + ["crit_" + g for g in GATES[:5]] +
        ["num_endpoints", "num_endpoints_near_critical", "comb_loop_nodes", "fanout_weighted_nodes"])
LIBERTY = ["area_comb", "area_seq", "area_total"]
# default sky130 HD cells used for the optional area weighting
SKY130_CELLS = {"and": "sky130_fd_sc_hd__and2_1", "or": "sky130_fd_sc_hd__or2_1", "xor": "sky130_fd_sc_hd__xor2_1",
                "not": "sky130_fd_sc_hd__inv_1", "mux": "sky130_fd_sc_hd__mux2_1", "buf": "sky130_fd_sc_hd__buf_1",
                "dff": "sky130_fd_sc_hd__dfxtp_1", "latch": "sky130_fd_sc_hd__dlxtp_1"}


def sog_feature_names(with_liberty: bool) -> list[str]:
    return BASE + (LIBERTY if with_liberty else [])


def _kind(cell_type: str) -> str:
    """Map a Yosys cell type to and/or/xor/not/mux/buf/dff/latch/mem/other/skip."""
    t = cell_type
    if t in ("$scopeinfo",):
        return "skip"
    m = re.fullmatch(r"\$_(AND|OR|XOR|NOT|MUX|BUF|NAND|NOR|XNOR|ANDNOT|ORNOT)_", t)
    if m:
        g = m.group(1).lower()
        return {"nand": "and", "nor": "or", "xnor": "xor", "andnot": "and", "ornot": "or"}.get(g, g)
    if re.match(r"\$_(S?DFF|DFFE|SDFFE|SDFFCE|ALDFF|ALDFFE|DFFSR|DFFSRE)", t) or t in ("$dff", "$adff", "$sdff", "$dffe"):
        return "dff"
    if re.match(r"\$_(DLATCH|SR)", t) or t in ("$dlatch",):
        return "latch"
    if t.startswith("$mem"):
        return "mem"
    return "other"


def run_sog(rtl_dir: Path, files: list[Path], top: str | None, binary: str, timeout_s: int) -> dict:
    """Run the SOG script; returns the netlist JSON of the (flattened) top module."""
    with tempfile.TemporaryDirectory(prefix="sog_") as tmp:
        tmp = Path(tmp)
        from embedding.rtl.yosys import stage_design
        script = stage_design(rtl_dir, files, top, tmp)
        script += [f"hierarchy -top {top}" if top else "hierarchy -auto-top",
                   "proc", "flatten", "opt", "memory -nomap", "opt", "techmap", "opt",
                   "abc -g AND,OR,XOR,MUX", "opt_clean", "write_json netlist.json"]
        (tmp / "run.ys").write_text("\n".join(script) + "\n")
        res = subprocess.run([binary, "-q", "-s", "run.ys"], cwd=tmp, capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0 or not (tmp / "netlist.json").exists():
            err = [l for l in (res.stdout + res.stderr).splitlines() if "ERROR" in l]
            raise RuntimeError(err[-1] if err else f"yosys exited with {res.returncode}")
        net = json.loads((tmp / "netlist.json").read_text())
    mods = net["modules"]
    real = {k: v for k, v in mods.items() if not v.get("attributes", {}).get("blackbox")}
    name = top if top in real else next((k for k, v in real.items() if v.get("attributes", {}).get("top")), None)
    name = name or (next(iter(real)) if real else None)
    if name is None:                       # everything optimised away: a design without logic
        return {"cells": {}, "ports": {}}
    return real[name]


def _clock_pins(kind: str) -> set:
    """Pins that are clocks (or latch enables), not data: they neither end nor continue timing paths."""
    return {"C", "CLK", "RD_CLK", "WR_CLK"} | ({"E"} if kind == "latch" else set())


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else 0.0


def graph_features(mod: dict, alpha: float = 0.1, cell_area: dict | None = None) -> dict:
    """SOG features of a flattened netlist module (see module docstring)."""
    cells = [(n, c) for n, c in mod["cells"].items() if _kind(c["type"]) != "skip"]
    kinds = [_kind(c["type"]) for _, c in cells]
    f = {k: 0.0 for k in BASE}
    cnt = Counter(kinds)
    for g in GATES:
        f["sog_" + g] = cnt[g]
    f["sog_other"] = cnt["other"]
    f["sog_latch"] = cnt["latch"]
    for (_, c), k in zip(cells, kinds):
        if k == "dff":
            f["sog_dff"] += max(len(c["connections"].get("Q", [])), 1)
        elif k == "mem":
            p = c.get("parameters", {})
            to_int = lambda v: int(v, 2) if isinstance(v, str) and set(v) <= {"0", "1"} else int(v or 0)
            f["memory_bits"] += to_int(p.get("WIDTH", 0)) * to_int(p.get("SIZE", 0))
    f["sog_nodes"] = sum(cnt[g] for g in GATES) + cnt["other"] + f["sog_dff"] + cnt["latch"]
    ports = mod.get("ports", {})
    po_bits = [b for p in ports.values() if p["direction"] == "output" for b in p["bits"] if isinstance(b, int)]
    f["num_input_bits"] = sum(len(p["bits"]) for p in ports.values() if p["direction"] == "input")
    f["num_output_bits"] = sum(len(p["bits"]) for p in ports.values() if p["direction"] == "output")

    # drivers and sinks
    driver = {}                                   # bit -> node index (comb gate or seq / mem / other cell)
    comb = {"and", "or", "xor", "not", "mux", "buf", "other"}
    ins, outs = [], []
    for i, ((_, c), k) in enumerate(zip(cells, kinds)):
        dirs = c.get("port_directions", {})
        cin, cout = [], []
        for port, bits in c["connections"].items():
            d = dirs.get(port, "input")
            ib = [b for b in bits if isinstance(b, int)]
            if d == "output":
                cout += ib
            elif not (k in ("dff", "latch", "mem") and port in _clock_pins(k)):
                cin += [(port, b) for b in ib]
        ins.append(cin); outs.append(cout)
        for b in cout:
            driver[b] = i
    sinks = Counter()
    for cin in ins:
        for _, b in cin:
            sinks[b] += 1
    for b in po_bits:
        sinks[b] += 1
    fan = np.array([sum(sinks[b] for b in outs[i]) for i in range(len(cells))], dtype=float)
    comb_idx = [i for i, k in enumerate(kinds) if k in comb]
    node_idx = [i for i, k in enumerate(kinds) if k in comb or k in ("dff", "latch")]   # SOG nodes (no memories)
    if node_idx:                                   # registers included: a register driving 50 gates matters
        nf = fan[node_idx]
        f["fanout_mean"], f["fanout_p90"], f["fanout_max"] = float(nf.mean()), _pct(nf, 90), float(nf.max())
    if comb_idx:
        f["fanin_mean"] = float(np.mean([len(ins[i]) for i in comb_idx]))
    f["fanout_sum"] = float(fan.sum())
    f["fanout_weighted_nodes"] = float(sum(fan[i] for i in comb_idx))

    # longest paths over the combinational subgraph (Kahn order; registers / PIs / memories are sources)
    preds = {i: [driver[b] for _, b in ins[i] if b in driver and kinds[driver[b]] in comb] for i in comb_idx}
    indeg = {i: len(p) for i, p in preds.items()}
    succ = defaultdict(list)
    for i, p in preds.items():
        for j in p:
            succ[j].append(i)
    order, queue = [], [i for i in comb_idx if indeg[i] == 0]
    while queue:
        i = queue.pop()
        order.append(i)
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                queue.append(s)
    f["comb_loop_nodes"] = len(comb_idx) - len(order)
    depth, delay, best_pred = {}, {}, {}
    for i in order:
        dp = [(depth[j], delay[j], j) for j in preds[i] if j in depth]
        d0 = max((x[0] for x in dp), default=0)
        jbest = max(dp, key=lambda x: x[1])[2] if dp else None
        depth[i] = d0 + 1
        delay[i] = (delay[jbest] if jbest is not None else 0.0) + 1.0 + alpha * fan[i]
        best_pred[i] = jbest
    end_depth, end_delay, end_node = [], [], []
    for i, k in enumerate(kinds):
        if k in ("dff", "latch", "mem"):
            for _, b in ins[i]:
                j = driver.get(b)
                if j is not None and j in depth:
                    end_depth.append(depth[j]); end_delay.append(delay[j]); end_node.append(j)
                else:
                    end_depth.append(0); end_delay.append(0.0); end_node.append(None)
    for b in po_bits:
        j = driver.get(b)
        ok = j is not None and j in depth
        end_depth.append(depth[j] if ok else 0); end_delay.append(delay[j] if ok else 0.0); end_node.append(j if ok else None)
    f["num_endpoints"] = len(end_depth)
    if end_depth:
        ed = np.array(end_depth, float)
        f["depth_max"], f["depth_p50"], f["depth_p90"], f["depth_p99"] = float(ed.max()), _pct(ed, 50), _pct(ed, 90), _pct(ed, 99)
        e = int(np.argmax(end_delay))
        f["crit_delay"] = float(end_delay[e])
        f["num_endpoints_near_critical"] = int(sum(d >= 0.9 * end_delay[e] for d in end_delay)) if end_delay[e] > 0 else 0
        j, path = end_node[e], Counter()
        while j is not None:
            path[kinds[j]] += 1
            j = best_pred.get(j)
        for g in GATES[:5]:
            f["crit_" + g] = path[g]

    if cell_area is not None:
        comb_area = sum(cnt[g] * cell_area.get(g, 0.0) for g in GATES)
        seq_area = f["sog_dff"] * cell_area.get("dff", 0.0) + cnt["latch"] * cell_area.get("latch", 0.0)
        f.update(area_comb=comb_area, area_seq=seq_area, area_total=comb_area + seq_area)
    return f


def liberty_areas(path: str, cells: dict | None = None) -> dict:
    """Cell areas from a liberty file for the SOG node types (``SKY130_CELLS`` by default)."""
    text = Path(path).read_text(errors="ignore")
    out = {}
    for kind, cell in (cells or SKY130_CELLS).items():
        m = re.search(r'cell\s*\(\s*"?' + re.escape(cell) + r'"?\s*\)\s*\{', text)
        if m:
            a = re.search(r"\barea\s*:\s*([\d.eE+-]+)", text[m.end(): m.end() + 20000])
            if a:
                out[kind] = float(a.group(1))
    return out


def _cache_key(design, hw) -> str:
    h = hashlib.md5()
    for f in design.files:
        h.update(f.read_bytes())
    for f in sorted(Path(design.rtl_dir).rglob("*")):     # data files ($readmemh, includes) matter too
        if f.is_file() and f.suffix not in (".v", ".sv") and f.stat().st_size < 20_000_000:
            h.update(f.name.encode()); h.update(f.read_bytes())
    h.update(json.dumps([str(design.top), FEATURE_VERSION, hw.liberty, hw.alpha_fanout]).encode())
    return h.hexdigest()


def _guess_top(text: str) -> str | None:
    from .verilog_lex import parse_modules
    mods = parse_modules(text)
    names = {m.name for m in mods}
    used = {i.child for m in mods for i in m.instances if i.child in names and i.child != m.name}
    tops = [m.name for m in mods if m.name not in used]
    return tops[0] if len(tops) >= 1 else None


def sog_features_from_design(design, hw) -> list[float]:
    """Feature vector (``sog_feature_names`` + ``yosys_ok``) of a design, cached; regex fallback on failure."""
    from embedding.rtl.yosys import find_yosys
    names = sog_feature_names(hw.liberty is not None)
    cache = Path(hw.cache_dir)
    key = _cache_key(design, hw) if design.files else None
    rec = json.loads((cache / f"{key}.json").read_text()) if key and (cache / f"{key}.json").exists() else None
    if rec is not None and not rec["ok"] and rec.get("script") != SCRIPT_VERSION:
        rec = None                                                # retry failures after a read-logic fix
    if rec is None:
        rec = {"ok": False, "error": None, "features": None}
        try:
            binary = find_yosys(hw.yosys_binary)
            if binary is None:
                raise RuntimeError("yosys not found (pip install yowasp-yosys)")
            top = design.top or _guess_top(design.text)
            mod = run_sog(design.rtl_dir, design.files, top, binary, hw.timeout_s)
            areas = liberty_areas(hw.liberty) if hw.liberty else None
            rec = {"ok": True, "error": None, "features": graph_features(mod, hw.alpha_fanout, areas)}
        except Exception as e:                                   # noqa: BLE001 - any failure -> fallback
            rec["error"] = f"{type(e).__name__}: {e}"[:500]
        rec["script"] = SCRIPT_VERSION
        if key:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / f"{key}.json").write_text(json.dumps(rec))
    hw.last_notes = {"yosys_ok": rec["ok"], "error": rec["error"]}
    if rec["ok"]:
        return [float(rec["features"].get(n, np.nan)) for n in names] + [1.0]
    from .hardware_stats import HardwareStats
    s = HardwareStats(backend="regex", hierarchy=hw.hierarchy).regex_stats(design.text, design.top)
    fallback = {"sog_dff": s["total_dff_bits"], "memory_bits": s["memory_bits"],
                "num_input_bits": s["input_bits"], "num_output_bits": s["output_bits"]}
    return [float(fallback.get(n, np.nan)) for n in names] + [0.0]


def sog_features_from_code(code: str, hw) -> list[float]:
    """SOG features of a code string (written to a temporary single-file design)."""
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory(prefix="sogcode_") as tmp:
        p = Path(tmp) / "design.v"
        p.write_text(code)
        design = SimpleNamespace(rtl_dir=Path(tmp), files=[p], top=None, text=code, name="code")
        return sog_features_from_design(design, hw)
