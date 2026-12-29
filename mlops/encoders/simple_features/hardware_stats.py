"""``HardwareStats``: hardware quantities of RTL (PLAN.md §5).

``backend="regex"``: word-level statistics on any code (register / memory / port bits, operator and
mux counts in hardware regions, hierarchical sums with parameter overrides).
``backend="yosys"``: MasterRTL-style simple-operator-graph features, see ``sog.py``.
"""
from __future__ import annotations

import numpy as np

from .base import Extractor
from .verilog_lex import DIRECTIONS, Module, Tok, eval_expr, parse_modules, width


HW_FEATURES = ["total_dff_bits", "memory_bits", "num_registers", "num_clocked_blocks", "num_comb_blocks",
               "input_bits", "output_bits", "inout_bits", "num_add_sub", "num_mul", "num_div_mod",
               "num_logic_ops", "num_bool_ops", "num_shifts", "num_comparators", "num_mux_branches",
               "num_assigns", "num_instances", "unresolved_widths"]
_OPS = {"num_add_sub": {"+", "-"}, "num_mul": {"*", "**"}, "num_div_mod": {"/", "%"},
        "num_logic_ops": {"&", "|", "^", "~", "~&", "~|", "~^", "^~"}, "num_bool_ops": {"&&", "||", "!"},
        "num_shifts": {"<<", ">>", "<<<", ">>>"}, "num_comparators": {"==", "!=", "===", "!==", "<", ">", ">="}}
_REG_KINDS = {"reg", "logic", "integer", "int", "bit", "byte", "shortint", "longint"}


def module_hw_stats(m: Module, params: dict) -> dict:
    """Word-level hardware statistics of one module (own logic only, no children) - PLAN.md §5.1."""
    t = m.toks
    unresolved: list = []
    st = dict.fromkeys(HW_FEATURES, 0)
    const_names = {d.name for d in m.decls if d.kind in ("parameter", "localparam", "genvar")} | \
        {d.name for d in m.header_params}
    decl_of = {}                                         # name -> declaration (reg-like ones win)
    for d in m.decls:
        if d.kind.startswith("function_"):
            continue                                     # function / task locals are not module signals
        if d.kind in _REG_KINDS or d.name not in decl_of:
            decl_of[d.name] = d
    for name, d in m.port_decls.items():
        decl_of.setdefault(name, d)
        if d.kind in _REG_KINDS:
            decl_of[name] = d

    # ports
    for name in m.ports:
        d = m.port_decls.get(name)
        if d is None or d.direction not in DIRECTIONS:
            continue
        bits, _ = width(d, params, unresolved)
        st[f"{d.direction}_bits"] += bits
    # memories
    for d in m.decls:
        if d.kind in _REG_KINDS and d.unpacked:
            bits, elems = width(d, params, unresolved)
            st["memory_bits"] += bits * elems

    regions = [(a, b, True) for a, b in m.assigns] + [(a, b, True) for a, b in m.net_inits] + \
        [(b.span[0], b.span[1], False) for b in m.blocks if b.kind != "initial"] + \
        [(a, b, False) for a, b in m.func_spans]
    clocked_spans = [b.span for b in m.blocks if b.clocked]
    st["num_clocked_blocks"] = sum(1 for b in m.blocks if b.clocked)
    st["num_comb_blocks"] = sum(1 for b in m.blocks if not b.clocked and b.kind != "initial")
    st["num_assigns"] = len(m.assigns)
    st["num_instances"] = len(m.instances)
    assigned_clocked: set[str] = set()

    for a, b, rhs_only in regions:
        clocked = any(s[0] <= a and b <= s[1] for s in clocked_spans)
        _count_region(t, a, b, rhs_only, st, const_names, assigned_clocked if clocked else None)

    for name in assigned_clocked:
        d = decl_of.get(name)
        if d is None:
            continue
        bits, elems = width(d, params, unresolved)
        if d.unpacked and elems > 1:
            continue                                    # memory write, counted in memory_bits
        st["total_dff_bits"] += bits
        st["num_registers"] += 1
    st["unresolved_widths"] = len(unresolved)
    return st


def _count_region(t: list[Tok], a: int, b: int, rhs_only: bool, st: dict, const_names: set, assigned: set | None):
    """Count operators, comparators, muxes in tokens t[a:b]; collect left-hand sides of clocked assignments."""
    paren, seen_assign, ternary = 0, rhs_only, 0
    case_depth, lhs = 0, []
    skip_until = -1
    k = a
    while k < b:
        tok = t[k]
        tx = tok.text
        if k < skip_until:
            k += 1
            continue
        if tok.kind == "kw" and tx in ("for", "while", "repeat") and k + 1 < b and t[k + 1].text == "(":
            depth, j = 0, k + 1                          # loop headers are not hardware
            while j < b:
                depth += t[j].text == "("
                depth -= t[j].text == ")"
                j += 1
                if depth == 0:
                    break
            skip_until = j
            k = j
            continue
        if tx in ("@", "#") and tok.kind == "op":          # event / delay control
            j = k + 1
            if j < b and t[j].text == "(":
                depth = 0
                while j < b:
                    depth += t[j].text == "("
                    depth -= t[j].text == ")"
                    j += 1
                    if depth == 0:
                        break
            else:
                j += 1
            k = j
            continue
        if tx == "[" and tok.kind == "op":                 # index / part-select: hardware only if it uses a signal
            depth, j = 0, k
            while j < b:
                depth += t[j].text == "["
                depth -= t[j].text == "]"
                j += 1
                if depth == 0:
                    break
            inner = t[k + 1:j - 1]
            if any(x.kind == "id" and x.text not in const_names for x in inner):
                _count_region(t, k + 1, j - 1, True, st, const_names, None)
            k = j
            continue
        if tok.kind == "kw":
            if tx in ("case", "casez", "casex"):
                case_depth += 1
            elif tx == "endcase":
                case_depth -= 1
            elif tx == "if":
                st["num_mux_branches"] += 1
            elif tx == "default" and case_depth > 0 and not (k + 1 < b and t[k + 1].text == ":"):
                st["num_mux_branches"] += 1
            if tx in ("begin", "end", "else", "endcase", "case", "casez", "casex"):
                seen_assign, ternary, lhs = False, 0, []
                if tx in ("case", "casez", "casex"):
                    seen_assign = True                    # the case expression is not an assignment target
            k += 1
            continue
        if tok.kind == "op":
            if tx == "(":
                paren += 1
            elif tx == ")":
                paren -= 1
                if case_depth > 0 and paren == 0 and k > a and _opens_case(t, k):
                    seen_assign, lhs = False, []            # case (expr) closed: items follow
            elif tx == ";":
                seen_assign, ternary, lhs = False, 0, []
            elif tx == "?":
                st["num_mux_branches"] += 1
                ternary += 1
            elif tx == ":" and paren == 0:
                if ternary:
                    ternary -= 1
                elif case_depth > 0:
                    st["num_mux_branches"] += 1           # case item (incl. "default:")
                    seen_assign, lhs = False, []
            elif tx in ("=", "<=") and paren == 0 and not seen_assign:
                seen_assign = True
                if assigned is not None:
                    assigned.update(x.text.lstrip("\\") for x in lhs if x.kind == "id")
            elif tx == "<=":
                st["num_comparators"] += 1
            else:
                for feat, ops in _OPS.items():
                    if tx in ops:
                        st[feat] += 1
                        break
        if not seen_assign and paren == 0 and tok.kind == "id":
            lhs.append(tok)
        k += 1


def _opens_case(t, k):
    """True if the ``)`` at index k closes the ``case (expr)`` header."""
    depth = 0
    for j in range(k, -1, -1):
        depth += t[j].text == ")"
        depth -= t[j].text == "("
        if depth == 0:
            return j > 0 and t[j - 1].text in ("case", "casez", "casex")
    return False


class HardwareStats(Extractor):
    """Hardware quantities. ``backend="regex"``: word-level statistics on any code; ``"yosys"``:
    MasterRTL-style SOG features of synthesizable designs (falls back to regex values where possible).

    Raw values (use ``Standardized`` to mix with other features). Designs: ``hierarchy="flatten"``
    sums over the instance tree with parameter overrides (a module instantiated 8 times counts 8x;
    port bits from the top module only); ``"text"`` counts every module once.
    """
    prefix = "hw"

    def __init__(self, backend="regex", hierarchy="flatten", yosys_binary="auto", timeout_s=600,
                 liberty=None, alpha_fanout=0.1, cache_dir="cache/sog"):
        self.backend, self.hierarchy = backend, hierarchy
        self.yosys_binary, self.timeout_s, self.liberty, self.alpha_fanout = yosys_binary, timeout_s, liberty, alpha_fanout
        self.cache_dir = cache_dir
        self.last_notes: dict = {}

    def feature_names(self):
        if self.backend == "yosys":
            from .sog import sog_feature_names
            return [f"sog/{n}" for n in sog_feature_names(self.liberty is not None)] + ["sog/yosys_ok"]
        return [f"hw/{n}" for n in HW_FEATURES]

    # ---------------------------------------------------------------- regex backend
    def regex_stats(self, code: str, top: str | None = None) -> dict:
        """Design-level word-level statistics (dict) of a code text."""
        mods = parse_modules(code)
        by_name = {m.name: m for m in mods}
        if not mods:
            return dict.fromkeys(HW_FEATURES, 0)
        children = {c.child for m in mods for c in m.instances if c.child in by_name and c.child != m.name}
        tops = [top] if top in by_name else [m.name for m in mods if m.name not in children] or [mods[0].name]
        total = dict.fromkeys(HW_FEATURES, 0)
        ports = ("input_bits", "output_bits", "inout_bits")
        if self.hierarchy == "text":
            for m in mods:                                    # every module once, default parameters
                s = module_hw_stats(m, m.params())
                for k in HW_FEATURES:
                    if k not in ports:
                        total[k] += s[k]
            for tname in tops:
                s = module_hw_stats(by_name[tname], by_name[tname].params())
                for k in ("input_bits", "output_bits", "inout_bits"):
                    total[k] += s[k]
            return total
        memo = {}

        def rec(name, overrides, depth):
            key = (name, tuple(sorted(overrides.items())))
            if key in memo:
                return memo[key]
            m = by_name[name]
            params = m.params(overrides)
            s = module_hw_stats(m, params)
            acc = {k: v for k, v in s.items() if k not in ("input_bits", "output_bits", "inout_bits")}
            if depth < 32:
                for inst in m.instances:
                    if inst.child in by_name and inst.child != name:
                        child = by_name[inst.child]
                        ov = _overrides(inst, child, params)
                        sub = rec(inst.child, ov, depth + 1)
                        for k, v in sub.items():
                            acc[k] = acc.get(k, 0) + v
            memo[key] = acc
            return acc

        for tname in tops:
            m = by_name[tname]
            s = module_hw_stats(m, m.params())
            for k in ("input_bits", "output_bits", "inout_bits"):
                total[k] += s[k]
            for k, v in rec(tname, {}, 0).items():
                total[k] += v
        return total

    def extract(self, code: str) -> np.ndarray:
        if self.backend == "yosys":
            from .sog import sog_features_from_code
            return np.array(sog_features_from_code(code, self))
        s = self.regex_stats(code)
        return np.array([s[k] for k in HW_FEATURES], dtype=np.float64)

    def _from_design(self, design):
        if self.backend == "yosys":
            from .sog import sog_features_from_design
            return np.array(sog_features_from_design(design, self))
        s = self.regex_stats(design.text, design.top)
        return np.array([s[k] for k in HW_FEATURES], dtype=np.float64)


def _overrides(inst, child: Module, parent_params: dict) -> dict:
    """Parameter overrides of an instantiation, evaluated in the parent's parameters."""
    out = {}
    names = [d.name for d in child.header_params if d.kind != "localparam"] or \
        [d.name for d in child.decls if d.kind == "parameter"]
    for i, item in enumerate(inst.params):
        if len(item) >= 3 and item[0].text == "." and item[1].kind == "id":
            inner = item[3:-1] if item[2].text == "(" else []
            v = eval_expr(inner, parent_params)
            if v is not None:
                out[item[1].text] = v
        elif i < len(names):
            v = eval_expr(item, parent_params)
            if v is not None:
                out[names[i]] = v
    return out
