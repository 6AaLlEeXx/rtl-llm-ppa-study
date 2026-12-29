"""``KeywordCounts``: raw counts of 37 curated Verilog keywords (PLAN.md §3)."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .base import KEYWORDS, Extractor
from .verilog_lex import lex, strip_comments


class KeywordCounts(Extractor):
    """Raw counts of 37 curated Verilog keywords (comments stripped). No normalization.

    ``extract_design`` counts on the concatenated design text.
    """
    prefix = "kw"

    def feature_names(self):
        return [f"kw/{k}" for k in KEYWORDS]

    def extract(self, code: str) -> np.ndarray:
        c = Counter(t.text for t in lex(strip_comments(code)) if t.kind == "kw")
        return np.array([c[k] for k in KEYWORDS], dtype=np.float64)
