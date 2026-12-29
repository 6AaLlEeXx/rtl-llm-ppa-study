"""Shared Verilog parsing for the simple feature extractors (a regex lexer, not a full parser).

All three extractors read code through this module, so they agree on what a module, a port, a
declaration or a hardware expression is.

Main entry points::

    strip_comments(code)            -> code without // and /* */ comments (strings and line breaks kept)
    lex(code)                       -> [Tok(kind, text)]  kinds: kw id num op str sys dir attr other
    parse_modules(code)             -> [Module] with header names, ports, declarations, instances, blocks
    eval_expr(tokens, params)       -> int or None (safe constant arithmetic, $clog2)
    letters(i)                      -> a, b, ..., z, aa, ab, ...   (naming scheme of TokenFeatures)

Limitations: generate blocks with computed names, macros that hide declarations and SystemVerilog
interfaces / structs are only partly understood; callers count what they could not resolve.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- lexing

_STRIP = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.S)

KEYWORDS = set("""
always and assign automatic begin buf bufif0 bufif1 case casex casez cell cmos config deassign default
defparam design disable edge else end endcase endconfig endfunction endgenerate endmodule endprimitive
endspecify endtable endtask event for force forever fork function generate genvar highz0 highz1 if
ifnone incdir include initial inout input instance integer join large liblist library localparam
macromodule medium module nand negedge nmos nor noshowcancelled not notif0 notif1 or output parameter
pmos posedge primitive pull0 pull1 pulldown pullup pulsestyle_ondetect pulsestyle_onevent rcmos real
realtime reg release repeat rnmos rpmos rtran rtranif0 rtranif1 scalared showcancelled signed small
specify specparam strong0 strong1 supply0 supply1 table task time tran tranif0 tranif1 tri tri0 tri1
triand trior trireg unsigned use uwire vectored wait wand weak0 weak1 while wire wor xnor xor
logic bit byte int shortint longint always_ff always_comb always_latch unique priority
""".split())

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<str>"(?:\\.|[^"\\\n])*")
  | (?P<attr>\(\*(?!\s*\))[\s\S]*?\*\))
  | (?P<dir>`[A-Za-z_]\w*)
  | (?P<sys>\$[A-Za-z_][\w$]*)
  | (?P<num>(?:\d[\d_]*\s*)?'[sS]?[bBoOdDhH]\s*[0-9a-fA-FxXzZ?_]+ | '[01xXzZ] | \d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)
  | (?P<id>\\\S+ | [A-Za-z_][\w$]*)
  | (?P<op><<<|>>>|===|!==|<<|>>|<=|>=|==|!=|&&|\|\||~&|~\||~\^|\^~|\*\*|->|\+:|-:|::|[+\-*/%<>!~&|^?:=@\#.,;()\[\]{}])
  | (?P<other>.)
""", re.X)


@dataclass
class Tok:
    """One lexical token: ``kind`` in {kw, id, num, op, str, sys, dir, attr, other}."""
    kind: str
    text: str


def strip_comments(code: str) -> str:
    """Remove ``//`` and ``/* */`` comments; string literals and line breaks are kept."""
    def sub(m):
        t = m.group()
        return t if t.startswith('"') else "\n" * t.count("\n") + " "
    return _STRIP.sub(sub, code)


def lex(code: str) -> list[Tok]:
    """Tokenize (comment-free) Verilog. Whitespace is dropped; identifiers that are reserved words get kind ``kw``."""
    out = []
    for m in _TOKEN.finditer(code):
        kind = m.lastgroup
        if kind == "ws":
            continue
        text = m.group()
        if kind == "id" and text in KEYWORDS:
            kind = "kw"
        out.append(Tok(kind, text))
    return out


def letters(i: int) -> str:
    """Bijective base-26 name: 0 -> a, 25 -> z, 26 -> aa, 27 -> ab, ..."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(97 + r) + s
    return s


# --------------------------------------------------------------------------- constant evaluation

_NUM_BASED = re.compile(r"(\d[\d_]*)?\s*'[sS]?([bBoOdDhH])\s*([0-9a-fA-FxXzZ?_]+)")


def num_value(text: str) -> int | None:
    """Integer value of a Verilog number literal (None for x/z digits or reals)."""
    t = text.replace("_", "")
    m = _NUM_BASED.fullmatch(t)
    if m:
        digits = m.group(3)
        if re.search(r"[xXzZ?]", digits):
            return None
        return int(digits, {"b": 2, "o": 8, "d": 10, "h": 16}[m.group(2).lower()])
    if re.fullmatch(r"'[01]", t):
        return int(t[1])
    if re.fullmatch(r"\d+", t):
        return int(t)
    try:
        return int(float(t))
    except ValueError:
        return None


_SAFE_OPS = {"+", "-", "*", "/", "%", "**", "<<", ">>", "(", ")", "?", ":", "<", ">", "<=", ">=", "==", "!=",
             "&&", "||", "!", "&", "|", "^", "~"}


def eval_expr(toks: list[Tok], params: dict[str, int], depth: int = 0) -> int | None:
    """Evaluate a constant expression with parameter values; None if anything is unknown.

    Supports integer arithmetic, comparisons, the ternary operator and ``$clog2``.
    """
    if not toks or depth > 20:
        return None
    py = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind == "num":
            v = num_value(t.text)
            if v is None:
                return None
            py.append(str(v))
        elif t.kind in ("id", "dir"):                       # parameters, and `define macros as "`NAME"
            if t.text not in params or params[t.text] is None:
                return None
            py.append(str(params[t.text]))
        elif t.kind == "sys" and t.text == "$clog2":
            j, inner = _group(toks, i + 1)
            v = eval_expr(inner, params, depth + 1)
            if v is None:
                return None
            py.append(str(max(0, math.ceil(math.log2(v))) if v > 0 else 0))
            i = j
            continue
        elif t.kind == "op" and t.text in _SAFE_OPS:
            py.append({"/": "//", "&&": " and ", "||": " or ", "!": " not ", "?": " if ", ":": " else "}.get(t.text, t.text))
        else:
            return None
        i += 1
    expr = "".join(py)
    if "if" in expr:                                     # c ? a : b  ->  python needs (a if c else b)
        return _eval_ternary(toks, params, depth)
    try:
        v = eval(expr, {"__builtins__": {}}, {})        # only digits and operators reach here
        return int(v)
    except Exception:
        return None


def _eval_ternary(toks, params, depth):
    """Evaluate ``cond ? a : b`` (top-level only)."""
    d, q = 0, None
    for i, t in enumerate(toks):
        if t.text in "([{":
            d += 1
        elif t.text in ")]}":
            d -= 1
        elif t.text == "?" and d == 0 and q is None:
            q = i
        elif t.text == ":" and d == 0 and q is not None:
            c = eval_expr(toks[:q], params, depth + 1)
            if c is None:
                return None
            return eval_expr(toks[q + 1:i] if c else toks[i + 1:], params, depth + 1)
    return None


def _group(toks: list[Tok], i: int, open_: str = "(", close: str = ")") -> tuple[int, list[Tok]]:
    """Tokens inside the balanced group starting at ``toks[i] == open_``; returns (index after it, inner tokens)."""
    if i >= len(toks) or toks[i].text != open_:
        return i, []
    d = 0
    for j in range(i, len(toks)):
        if toks[j].text == open_:
            d += 1
        elif toks[j].text == close:
            d -= 1
            if d == 0:
                return j + 1, toks[i + 1:j]
    return len(toks), toks[i + 1:]


def split_top(toks: list[Tok], sep: str = ",") -> list[list[Tok]]:
    """Split a token list at ``sep`` outside of any (), [], {} nesting."""
    out, cur, d = [], [], 0
    for t in toks:
        if t.text in "([{":
            d += 1
        elif t.text in ")]}":
            d -= 1
        if t.text == sep and d == 0 and t.kind == "op":
            out.append(cur); cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    return out


# --------------------------------------------------------------------------- module structure

DECL_KW = {"input", "output", "inout", "wire", "reg", "logic", "integer", "real", "realtime", "time", "genvar",
           "tri", "tri0", "tri1", "triand", "trior", "trireg", "wand", "wor", "uwire", "supply0", "supply1",
           "parameter", "localparam", "bit", "byte", "int", "shortint", "longint", "event"}
DIRECTIONS = {"input", "output", "inout"}
_TYPE_WORDS = DECL_KW | {"signed", "unsigned", "vectored", "scalared", "automatic", "const", "var"}
GATE_PRIMITIVES = {"and", "nand", "or", "nor", "xor", "xnor", "buf", "not", "bufif0", "bufif1", "notif0", "notif1"}


@dataclass
class Decl:
    """A declared name: ``kind`` is the declaration keyword (wire, reg, input, parameter, ...)."""
    name: str
    kind: str
    packed: list[list[Tok]] = field(default_factory=list)     # [msb:lsb] token groups before the name
    unpacked: list[list[Tok]] = field(default_factory=list)   # dimensions after the name (memories)
    value: list[Tok] = field(default_factory=list)            # initializer / parameter default
    direction: str | None = None


@dataclass
class Instance:
    """``child #(params) name (connections)``."""
    child: str
    name: str
    params: list[list[Tok]]          # parameter-override items (named ".W(16)" or positional)
    conns: list[list[Tok]]           # connection items (named ".p(sig)" or positional)
    span: tuple[int, int]            # token span of the whole instantiation inside the module body


@dataclass
class Block:
    """An always / initial block: kind, clocked flag and token span of its body (after the event control)."""
    kind: str
    clocked: bool
    span: tuple[int, int]


@dataclass
class Module:
    """One ``module ... endmodule``.

    ``toks`` holds the module's tokens (``module`` .. ``endmodule``); ``body_start`` indexes the first
    body token (after the header ``;``). Spans in ``instances`` / ``blocks`` / ``assigns`` index ``toks``.
    """
    name: str
    toks: list[Tok]
    body_start: int
    header_params: list[Decl]
    ports: list[str]                                  # header port names in order
    port_decls: dict[str, Decl]                       # port name -> its direction / width declaration
    decls: list[Decl]                                 # body declarations (incl. non-ANSI port decls)
    functions: list[str]
    labels: list[str]
    instances: list[Instance]
    blocks: list[Block]
    assigns: list[tuple[int, int]]                    # spans of continuous-assign right-hand sides
    net_inits: list[tuple[int, int]]                  # spans of "wire x = expr" initializers
    func_spans: list[tuple[int, int]]                 # spans of function / task bodies
    n_lex: int = 0                                    # lexical tokens of the module
    defines: dict = field(default_factory=dict)       # `define values of the whole code text ("`NAME" -> int)

    def header_names(self) -> list[str]:
        """Parameters of ``#( ... )`` followed by the ports, in header order (duplicates removed)."""
        out = []
        for n in [d.name for d in self.header_params] + self.ports:
            if n not in out:
                out.append(n)
        return out

    def internal_names(self) -> list[str]:
        """Names defined inside the body (declarations, functions, tasks, labels, instances), in order."""
        header = set(self.header_names())
        out = []
        for n in [d.name for d in self.decls] + self.functions + self.labels + [i.name for i in self.instances]:
            if n and n not in header and n not in out:
                out.append(n)
        return out

    def params(self, overrides: dict[str, int] | None = None) -> dict[str, int | None]:
        """Parameter values: defaults evaluated in order (header, then body), with ``overrides`` applied."""
        vals: dict[str, int | None] = dict(self.defines)
        overrides = overrides or {}
        body_params = [d for d in self.decls if d.kind in ("parameter", "localparam")]
        for d in self.header_params + body_params:
            if d.name in overrides and d.kind != "localparam":
                vals[d.name] = overrides[d.name]
            else:
                vals[d.name] = eval_expr(d.value, vals) if d.value else None
        return vals


def _parse_decl_items(toks: list[Tok], kind: str, direction: str | None) -> list[Decl]:
    """Names declared by one declaration statement (tokens after the keyword, up to ``;``)."""
    out, packed = [], []
    i = 0
    # shared prefix: type words and packed ranges
    while i < len(toks) and (toks[i].kind == "kw" and toks[i].text in _TYPE_WORDS or toks[i].text == "["):
        if toks[i].text == "[":
            j, inner = _group(toks, i, "[", "]")
            packed.append(inner); i = j
        else:
            i += 1
    for item in split_top(toks[i:]):
        name, unpacked, value, k, item_packed = None, [], [], 0, list(packed)
        while k < len(item):
            t = item[k]
            if t.text == "[":
                j, inner = _group(item, k, "[", "]")
                (unpacked if name else item_packed).append(inner); k = j
                continue
            if t.text == "=" and name:
                value = item[k + 1:]
                break
            if t.kind == "id" and name is None:
                name = t.text.lstrip("\\")
            k += 1
        if name:
            out.append(Decl(name, kind, item_packed, unpacked, value, direction))
    return out


_DEFINE = re.compile(r"(?m)^[ \t]*`define[ \t]+([A-Za-z_]\w*)(?![(\w])[ \t]*(.*)$")


def macro_values(code: str) -> dict[str, int | None]:
    """Integer values of the object-like ``define`` macros of a text, as ``{"`NAME": value}``.

    Macros may use earlier macros; ``ifdef`` branches are not evaluated (the last definition wins);
    function-like macros are skipped.
    """
    vals: dict[str, int | None] = {}
    for name, body in _DEFINE.findall(strip_comments(code)):
        vals["`" + name] = eval_expr(lex(body.strip()), vals) if body.strip() else None
    return vals


def parse_modules(code: str) -> list[Module]:
    """Parse every module of a (comment-free or not) code text."""
    defines = macro_values(code)
    toks = lex(strip_comments(code))
    mods, i = [], 0
    while i < len(toks):
        if toks[i].kind == "kw" and toks[i].text in ("module", "macromodule"):
            j = i + 1
            while j < len(toks) and not (toks[j].kind == "kw" and toks[j].text == "endmodule"):
                j += 1
            m = _parse_module(toks[i:j + 1])
            if m is not None:
                m.defines = defines
                mods.append(m)
            i = j + 1
        else:
            i += 1
    return mods


def _parse_module(toks: list[Tok]) -> Module | None:
    """Parse one module's tokens (``module`` .. ``endmodule``)."""
    if len(toks) < 3 or toks[1].kind != "id":
        return None
    name = toks[1].text.lstrip("\\")
    i = 2
    header_params: list[Decl] = []
    if i < len(toks) and toks[i].text == "#":
        i, inner = _group(toks, i + 1)
        for item in split_top(inner):
            kind = "parameter"
            if item and item[0].text in ("parameter", "localparam"):
                kind = item[0].text
                item = item[1:]
            header_params += _parse_decl_items(item, kind, None)
    ports, port_decls = [], {}
    if i < len(toks) and toks[i].text == "(":
        i, inner = _group(toks, i)
        direction, kind, packed = None, None, []
        for item in split_top(inner):
            words = [t.text for t in item if t.kind == "kw"]
            dirs = [w for w in words if w in DIRECTIONS]
            if dirs:
                direction = dirs[0]
                kind = next((w for w in words if w in DECL_KW - DIRECTIONS), "wire")
            if direction:                                    # ANSI style (or continuation of it)
                ds = _parse_decl_items([t for t in item if t.text not in DIRECTIONS], direction, direction)
                for d in ds:
                    d.kind = kind or "wire"
                    if dirs:
                        packed = d.packed                    # "input [7:0] a, b": b inherits a's range
                    elif not d.packed:
                        d.packed = packed
                    ports.append(d.name); port_decls[d.name] = d
            else:                                            # non-ANSI: just names (or .x(y))
                ids = [t.text.lstrip("\\") for t in item if t.kind == "id"]
                if ids:
                    ports.append(ids[0])
    while i < len(toks) and toks[i].text != ";":
        i += 1
    body_start = i + 1
    m = Module(name, toks, body_start, header_params, ports, port_decls, [], [], [], [], [], [], [], [])
    _parse_body(m)
    m.n_lex = len(toks)
    return m


_STMT_END_KW = {"begin", "end", "else", "endcase", "endgenerate", "generate", "endfunction", "endtask", "join"}


def _parse_body(m: Module) -> None:
    """Fill declarations, instances, blocks, assigns, functions and labels of a module."""
    t = m.toks
    n = len(t) - 1                                            # last token is endmodule
    i = m.body_start
    while i < n:
        tok = t[i]
        tx = tok.text
        if tok.kind == "kw" and tx in ("function", "task"):
            # name: identifier before ';' or '('
            j = i + 1
            while j < n and t[j].text not in (";", "("):
                j += 1
            ids = [x.text for x in t[i + 1:j] if x.kind == "id"]
            if ids:
                m.functions.append(ids[-1].lstrip("\\"))
            end_kw = "endfunction" if tx == "function" else "endtask"
            k = j
            while k < n and t[k].text != end_kw:
                k += 1
            m.func_spans.append((j, k))
            _scan_decls(m, j, k, in_function=True)          # function / task locals: internal, never ports
            i = k + 1
            continue
        if tok.kind == "kw" and tx in DECL_KW:
            j = i
            while j < n and t[j].text != ";":
                j += 1
            direction = tx if tx in DIRECTIONS else None
            words = [x for x in t[i:j]]
            kind = tx
            if direction:
                k2 = next((x.text for x in words[1:] if x.kind == "kw" and x.text in DECL_KW - DIRECTIONS), None)
                kind = k2 or "wire"
            items = _parse_decl_items(t[i + 1:j], kind, direction)
            for d in items:
                if direction and d.name in m.ports:
                    m.port_decls[d.name] = d
                elif d.name in m.port_decls and not direction:   # "output x; reg x;": keep direction, add type
                    m.port_decls[d.name].kind = d.kind
                    m.port_decls[d.name].packed = m.port_decls[d.name].packed or d.packed
                m.decls.append(d)
                if d.value and kind in ("wire", "logic", "tri", "wand", "wor", "uwire"):
                    m.net_inits.append(_find_init_span(t, i, j, d.name))
            i = j + 1
            continue
        if tok.kind == "kw" and tx == "assign":
            j = i
            while j < n and t[j].text != ";":
                j += 1
            eq = next((k for k in range(i, j) if t[k].text == "="), None)
            if eq is not None:
                m.assigns.append((eq + 1, j))
            i = j + 1
            continue
        if tok.kind == "kw" and tx in ("always", "always_ff", "always_comb", "always_latch", "initial"):
            j = i + 1
            clocked = tx == "always_ff"
            if j < n and t[j].text == "@":
                j += 1
                if j < n and t[j].text == "(":
                    j2, inner = _group(t, j)
                    clocked = clocked or any(x.text in ("posedge", "negedge") for x in inner)
                    j = j2
                elif j < n:
                    j += 1                                    # @*  or  @name
            elif j < n and t[j].text == "#":                  # delay control
                j += 2
            end = _statement_end(t, j, n)
            m.blocks.append(Block(tx, clocked, (j, end)))
            _scan_labels(m, j, end)
            i = end
            continue
        # instantiation: TYPE [#(...)] NAME [range] ( ... ) {, NAME (...)} ;
        if (tok.kind == "id" or (tok.kind == "kw" and tx in GATE_PRIMITIVES)) and _at_stmt_start(t, i, m.body_start):
            j = i + 1
            params = []
            if j < n and t[j].text == "#":
                if j + 1 < n and t[j + 1].text == "(":
                    j, inner = _group(t, j + 1)
                    params = split_top(inner)
                else:
                    j += 2
            if j < n and (t[j].kind == "id" or (t[j].text == "(" and tok.kind == "kw")):
                start = i
                while j < n:
                    iname = ""
                    if t[j].kind == "id":
                        iname = t[j].text.lstrip("\\"); j += 1
                        while j < n and t[j].text == "[":
                            j, _ = _group(t, j, "[", "]")
                    if j < n and t[j].text == "(":
                        j2, inner = _group(t, j)
                        m.instances.append(Instance(tx.lstrip("\\"), iname, params, split_top(inner), (start, j2)))
                        j = j2
                    else:
                        break
                    if j < n and t[j].text == ",":
                        j += 1
                        continue
                    break
                while j < n and t[j].text != ";":
                    j += 1
                i = j + 1
                continue
        if tok.kind == "kw" and tx == "begin" and i + 2 < n and t[i + 1].text == ":" and t[i + 2].kind == "id":
            m.labels.append(t[i + 2].text.lstrip("\\"))
        i += 1


def _scan_decls(m: Module, a: int, b: int, in_function: bool) -> None:
    """Declarations between token indices a..b (function / task bodies): internal names only."""
    t = m.toks
    i = a
    while i < b:
        if t[i].kind == "kw" and t[i].text in DECL_KW:
            j = i
            while j < b and t[j].text not in (";", ")"):
                j += 1
            kind = t[i].text
            m.decls.extend(_parse_decl_items(t[i + 1:j], "function_" + kind if in_function else kind, None))
            i = j
        i += 1


def _scan_labels(m: Module, a: int, b: int) -> None:
    """Named blocks ``begin : name`` inside a span."""
    t = m.toks
    for i in range(a, b - 2):
        if t[i].text == "begin" and t[i + 1].text == ":" and t[i + 2].kind == "id":
            m.labels.append(t[i + 2].text.lstrip("\\"))


def _find_init_span(t, a, b, name) -> tuple[int, int]:
    """Span of the initializer expression of ``name`` in the declaration t[a:b]."""
    for k in range(a, b):
        if t[k].text.lstrip("\\") == name and k + 1 < b and t[k + 1].text == "=":
            e = k + 2
            d = 0
            while e < b:
                if t[e].text in "([{":
                    d += 1
                elif t[e].text in ")]}":
                    d -= 1
                elif t[e].text == "," and d == 0:
                    break
                e += 1
            return (k + 2, e)
    return (b, b)


def _at_stmt_start(t, i, body_start) -> bool:
    """True if token i can start a module item: after ``;``, after block keywords, after an attribute,
    or after a generate label ``begin : name``."""
    if i == body_start:
        return True
    p = t[i - 1]
    if (p.kind == "op" and p.text == ";") or (p.kind == "kw" and p.text in _STMT_END_KW) or p.kind == "attr":
        return True
    return i >= 3 and p.kind == "id" and t[i - 2].text == ":" and t[i - 3].text == "begin"


def _statement_end(t, j, n) -> int:
    """Index after the statement starting at j: a begin..end / case..endcase / fork..join block or up to ';'."""
    if j >= n:
        return n
    opener = {"begin": "end", "fork": "join", "case": "endcase", "casez": "endcase", "casex": "endcase"}
    if t[j].text in opener:
        d = 0
        for k in range(j, n):
            if t[k].text in ("begin", "fork", "case", "casez", "casex"):
                d += 1
            elif t[k].text in ("end", "join", "join_any", "join_none", "endcase"):
                d -= 1
                if d == 0:
                    return k + 1
        return n
    if t[j].text == "if":
        k, _ = _group(t, j + 1)
        k = _statement_end(t, k, n)
        if k < n and t[k].text == "else":
            k = _statement_end(t, k + 1, n)
        return k
    if t[j].text in ("for", "while", "repeat"):
        k, _ = _group(t, j + 1)
        return _statement_end(t, k, n)
    if t[j].text == "forever":
        return _statement_end(t, j + 1, n)
    if t[j].text in ("@", "#"):
        k = j + 1
        if k < n and t[k].text == "(":
            k, _ = _group(t, k)
        else:
            k += 1
        return _statement_end(t, k, n)
    d = 0
    for k in range(j, n):
        if t[k].text in "([{":
            d += 1
        elif t[k].text in ")]}":
            d -= 1
        elif t[k].text == ";" and d <= 0:
            return k + 1
    return n


def width(decl: Decl, params: dict, unresolved: list | None = None) -> tuple[int, int]:
    """``(packed_bits, unpacked_elements)`` of a declaration; unknown ranges count as 1 (appended to ``unresolved``)."""
    def dim(group):
        parts = split_top(group, ":")
        if len(parts) == 2:
            a, b = eval_expr(parts[0], params), eval_expr(parts[1], params)
            if a is not None and b is not None:
                return abs(a - b) + 1
        elif len(parts) == 1:                               # [N] (SystemVerilog size)
            v = eval_expr(parts[0], params)
            if v is not None:
                return max(v, 1)
        if unresolved is not None:
            unresolved.append(decl.name)
        return 1
    if decl.kind in ("integer", "int"):
        bits = 32
    elif decl.kind in ("time", "longint"):
        bits = 64
    elif decl.kind == "shortint":
        bits = 16
    elif decl.kind == "byte":
        bits = 8
    else:
        bits = 1
    for g in decl.packed:
        bits *= dim(g)
    elems = 1
    for g in decl.unpacked:
        elems *= dim(g)
    return bits, elems
