"""Code similarity of Verilog: token 5-gram Jaccard, MinHash / LSH search, near-duplicate groups.

Used by ``tools/leakage.py`` (target modules vs the training data) and by ``cli.py embed --circuitnet --dedup``
(near-copies inside CircuitNet). Explained in Russian with worked examples in docs/SIMMILARITY_SCORES.md.

Pipeline::

    text --modules()--> tokens per module --shingles()--> set of token 5-grams --jaccard()--> similarity 0..1
                                                               |
                                                               +--MinHasher--> 64-number signature --LSHIndex--> candidates

1. **Tokens** (``modules``). Every ``module ... endmodule`` block, comments removed, is cut into identifiers,
   numbers (``4'd0``, ``1'b1``) and single other characters (``<=`` becomes ``<``, ``=``). Whitespace and
   comments give no tokens, so formatting never changes a similarity.
2. **Shingles** (``shingles``). All runs of ``SHINGLE_LEN`` = 5 consecutive tokens. Order matters; one edited
   token changes at most 5 shingles.
3. **Jaccard** (``jaccard``). |A & B| / |A | B| of two shingle sets: 1.0 = the same code up to formatting.
   It measures copied *text*: renaming a signal everywhere lowers it a lot.
4. **MinHash** (``MinHasher``). For a random hash h, P[min h(A) = min h(B)] = J(A, B); ``N_PERM`` = 64 such
   minima form a signature whose share of equal positions estimates J (std ~0.05 at J = 0.8).
5. **LSH** (``LSHIndex``). The signature is cut into ``BANDS`` = 16 bands of ``ROWS`` = 4 numbers; two sets
   become candidates when one whole band is equal: probability 1 - (1 - J^4)^16 (0.9998 at J = 0.8, 0.99 at
   0.7, 0.89 at 0.6, 0.12 at 0.3). Every candidate is then checked with the exact Jaccard, so there are no
   false matches, only rare misses.
6. **Groups** (``dedup_groups``). Designs with similarity >= a threshold are joined, transitively (connected
   components: a duplicate of a duplicate joins the same group), and one design per group is kept: by default
   the best-written copy (``structure_score``: comments, indentation, line length), ties by id.

Known limitations (documented, not silent; none occurs in CircuitNet or RTL-Dataset):

* ``//`` or ``/*`` inside a string literal is taken for a comment start (the comment regex does not know
  strings), so the rest of that line is ignored;
* shingles are hashed with 32-bit crc32 for MinHash; a few collisions among hundreds of thousands of
  shingles only nudge the signatures, never the exact Jaccard, which compares the shingle strings.

Everything is deterministic: crc32 instead of Python's salted ``hash``, a fixed MinHash seed.
"""
from __future__ import annotations

import re
import zlib
from collections import defaultdict
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------------------------- constants
SHINGLE_LEN = 5             # tokens per shingle
MIN_TOKENS = 30             # default: modules shorter than this are ignored (tiny modules match by chance)
N_PERM = 64                 # MinHash functions = signature length
BANDS = 16                  # LSH bands; BANDS * ROWS = N_PERM
ROWS = N_PERM // BANDS      # signature numbers per band
P = (1 << 61) - 1           # Mersenne prime modulus of the MinHash functions (a * h + b) mod P

COMMENT_SHARE_FULL = 0.3    # structure_score: a comment in 30 % of the lines earns the full point
MAX_LINE_CHARS = 100        # structure_score: longer lines count as badly formatted

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)                       # line and block comments
_MODULE = re.compile(r"^[ \t]*(?:macro)?module\s+[A-Za-z_].*?\bendmodule\b",   # at a line start, so "module"
                     re.S | re.M)                                         # in prose does not open a block
_TOKEN = re.compile(r"[A-Za-z_][\w$]*"          # identifier
                    r"|\d[\w.']*"               # number with size / base: 8, 4'd0, 32'hFF, 1.5
                    r"|\S")                     # any other single character
_LINE_OPENS = re.compile(r"\s*(?:macro)?module\b")                      # structure_score: a module starts
_LINE_CLOSES = re.compile(r"\bendmodule\b")                             # ... and ends
_LINE_EDGE = re.compile(r"\s*(?:(?:macro)?module|endmodule)\b")         # the module / endmodule lines themselves


# ---------------------------------------------------------------------------------------------- tokens and Jaccard
def modules(text: str, min_tokens: int) -> list[tuple[str, list[str]]]:
    """``(name, tokens)`` of every ``module ... endmodule`` in ``text`` with at least ``min_tokens`` tokens.

    Comments are removed first. The name is the second token: the regex requires ``module <name>``
    (or ``macromodule <name>``), so it always exists.
    """
    out = []
    for m in _MODULE.finditer(_COMMENT.sub(" ", text)):
        toks = _TOKEN.findall(m.group(0))
        if len(toks) >= min_tokens:
            out.append((toks[1], toks))
    return out


def design_tokens(text: str, min_tokens: int = MIN_TOKENS) -> list[str]:
    """All tokens of a design's modules (each at least ``min_tokens`` long), in order: what a design is compared by."""
    return [t for _, toks in modules(text, min_tokens) for t in toks]


def shingles(tokens: list[str]) -> set[str]:
    """Set of token ``SHINGLE_LEN``-grams, each joined by spaces (one shingle of all tokens if shorter)."""
    return {" ".join(tokens[i:i + SHINGLE_LEN]) for i in range(max(1, len(tokens) - SHINGLE_LEN + 1))}


def jaccard(a: set, b: set) -> float:
    """|a & b| / |a | b| (0 for two empty sets)."""
    inter = len(a & b)
    return inter / max(len(a) + len(b) - inter, 1)


# ---------------------------------------------------------------------------------------------- MinHash and LSH
class MinHasher:
    """MinHash signatures of shingle sets: ``N_PERM`` hash functions h_i(x) = (a_i x + b_i) mod P, fixed by ``seed``."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        # a < 2^31 and 32-bit shingle hashes keep a*h + b below 2^64: no silent uint64 overflow
        self.a = rng.integers(1, 1 << 31, N_PERM, dtype=np.uint64)
        self.b = rng.integers(0, P, N_PERM, dtype=np.uint64)

    shingles = staticmethod(shingles)       # kept for callers that used MinHasher.shingles

    def signature(self, sh: set[str]) -> np.ndarray:
        """[N_PERM] uint64: for every hash function, its minimum over the set (``sh`` is never empty: see ``shingles``)."""
        h = np.array([zlib.crc32(s.encode()) for s in sh], dtype=np.uint64)[:, None]
        return ((h * self.a + self.b) % P).min(0)


def _band_keys(sig: np.ndarray) -> list[tuple[int, bytes]]:
    """The ``BANDS`` bucket keys of a signature: (band number, the band's ``ROWS`` numbers as bytes)."""
    return [(b, sig[b * ROWS:(b + 1) * ROWS].tobytes()) for b in range(BANDS)]


class LSHIndex:
    """Shingle sets indexed for similarity search: exact copies by key, near copies by LSH bands.

    Attributes:
        sets: the shingle set of every indexed sequence, by number (``len(sets)`` = how many are indexed).
        exact: all tokens joined by spaces -> number of the first sequence with exactly these tokens.
        buckets: band key -> numbers of the sequences with that band.
    """

    def __init__(self):
        self.mh = MinHasher()
        self.sets: list[set[str]] = []
        self.exact: dict[str, int] = {}
        self.buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    def add(self, tokens: list[str]) -> int:
        """Index one token sequence; returns its number."""
        k = len(self.sets)
        self.exact.setdefault(" ".join(tokens), k)
        sh = shingles(tokens)
        self.sets.append(sh)
        for key in _band_keys(self.mh.signature(sh)):
            self.buckets[key].append(k)
        return k

    def best(self, tokens: list[str]) -> tuple[float, int]:
        """``(similarity, number)`` of the most similar indexed sequence; ``(0.0, -1)`` if none is found.

        An exact copy returns ``(1.0, first such number)`` at once; otherwise the highest exact Jaccard among
        the LSH candidates (ties: the higher number).
        """
        if (k := self.exact.get(" ".join(tokens))) is not None:
            return 1.0, k
        return max(self._scored(tokens), default=(0.0, -1))

    def matches(self, tokens: list[str], threshold: float) -> list[int]:
        """Numbers of the indexed sequences with similarity >= ``threshold`` (LSH candidates, checked exactly)."""
        return [k for sim, k in self._scored(tokens) if sim >= threshold]

    def _scored(self, tokens: list[str]) -> list[tuple[float, int]]:
        """``(exact Jaccard similarity, number)`` of every candidate: an indexed sequence sharing at least one band."""
        sh = shingles(tokens)
        candidates = {k for key in _band_keys(self.mh.signature(sh)) for k in self.buckets.get(key, ())}
        return [(jaccard(sh, self.sets[k]), k) for k in candidates]


# ---------------------------------------------------------------------------------------------- which copy to keep
def _module_lines(text: str) -> list[str]:
    """Non-empty source lines from a ``module`` line through its ``endmodule`` line (licence headers excluded)."""
    lines, inside = [], False
    for line in text.splitlines():
        if _LINE_OPENS.match(line):
            inside = True
        if inside and line.strip():
            lines.append(line)
        if _LINE_CLOSES.search(line):
            inside = False
    return lines


def _has_comment(line: str) -> bool:
    """A line comment, a block comment start, or a ``*`` continuation line of a block comment."""
    return "//" in line or "/*" in line or line.lstrip().startswith("*")


def structure_score(text: str) -> float:
    """How readable a copy of the code is, 0..4 (higher = better); used to pick which duplicate to keep.

    Our heuristic, over the lines inside ``module ... endmodule`` (``_module_lines``). Sum of four shares:

    * lines with a comment, full point from ``COMMENT_SHARE_FULL`` = 30 % of lines;
    * indented lines of the body (the ``module`` / ``endmodule`` lines themselves excluded);
    * lines of at most ``MAX_LINE_CHARS`` = 100 characters;
    * lines without trailing whitespace.

    A cleanly written, commented file scores close to 4; the same code squeezed onto long lines scores low.
    """
    lines = _module_lines(text)
    if not lines:
        return 0.0
    body = [l for l in lines if not _LINE_EDGE.match(l)] or lines
    comments = sum(_has_comment(l) for l in lines) / len(lines)
    return (min(comments / COMMENT_SHARE_FULL, 1.0)
            + sum(l[:1] in " \t" for l in body) / len(body)
            + sum(len(l) <= MAX_LINE_CHARS for l in lines) / len(lines)
            + sum(l == l.rstrip() for l in lines) / len(lines))


def id_order(design_id: str):
    """Sort key: CircuitNet ids by their number ("114_qdiv" before "1043_qdiv"), other names alphabetically."""
    head = design_id.split("_", 1)[0]
    return (0, int(head), design_id) if head.isdigit() else (1, 0, design_id)


def keep_order(texts: dict[str, str], keep: str = "structure") -> Callable[[str], tuple]:
    """Sort key over ids for ``dedup_groups``: the first id of a group in this order is kept.

    ``"structure"``: the highest ``structure_score`` (rounded to 6 decimals, so float noise never decides),
    ties by ``id_order``; ``"lowest_id"``: ``id_order`` alone.

    Raises:
        ValueError: another ``keep``.
    """
    if keep == "lowest_id":
        return id_order
    if keep != "structure":
        raise ValueError(f"keep must be 'structure' or 'lowest_id', got {keep!r}")
    score = {i: round(structure_score(t), 6) for i, t in texts.items()}
    return lambda i: (-score[i], id_order(i))


# ---------------------------------------------------------------------------------------------- groups
class _UnionFind:
    """Disjoint sets over 0..n-1 (path halving)."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        """Put x's set under y's root."""
        self.parent[self.find(x)] = self.find(y)


def dedup_groups(texts: dict[str, str], threshold: float = 0.8, min_tokens: int = MIN_TOKENS,
                 order: Callable[[str], tuple] | None = None) -> tuple[dict[str, int], list[str]]:
    """Group near-duplicate designs; one design per group is kept.

    Designs are visited in ``order``; each is joined with every earlier design it matches (Jaccard of all its
    module tokens >= ``threshold``, found through ``LSHIndex``), so a group is a connected component of the
    "similar" graph. The first design of a group in ``order`` is kept, and groups are numbered by when their
    kept design comes.

    Args:
        texts: design id -> Verilog text.
        threshold: designs with code similarity >= this are duplicates (1.0 = only exact copies).
        min_tokens: modules shorter than this are ignored; a design without any module stays alone.
        order: sort key over ids deciding which design of a group is kept (the first); default:
            ``keep_order(texts, "structure")``, i.e. the best-written copy.

    Returns:
        ``(group, kept)``: ``group`` maps every id to its group number; ``kept`` lists the kept ids.
    """
    ids = sorted(texts, key=order or keep_order(texts))
    sets = _UnionFind(len(ids))
    index, position = LSHIndex(), {}                   # position: index number -> position in ids
    for k, i in enumerate(ids):
        toks = design_tokens(texts[i], min_tokens)
        if not toks:
            continue
        for m in index.matches(toks, threshold):
            sets.union(position[m], k)
        position[index.add(toks)] = k
    roots, group, kept = {}, {}, []
    for k, i in enumerate(ids):
        r = sets.find(k)
        if r not in roots:                             # the first member in ``order`` represents the group
            roots[r] = len(roots)
            kept.append(i)
        group[i] = roots[r]
    return group, kept
