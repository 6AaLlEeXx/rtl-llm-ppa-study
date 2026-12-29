"""Classical RTL feature extractors (baselines for the LLM embeddings); see README.md and PLAN.md.

    KeywordCounts   raw counts of 37 curated Verilog keywords
    TokenFeatures   LSA-style: identifier-normalized code -> BPE token frequencies -> z-score -> PCA (+ log size)
    HardwareStats   hardware quantities: word-level regex statistics, or MasterRTL-style SOG features via Yosys
    Concat, Standardized   combine extractors / put raw counts on a common scale
"""
from .combinators import Concat, Standardized  # noqa: F401
from .hardware_stats import HardwareStats  # noqa: F401
from .keyword_counts import KeywordCounts  # noqa: F401
from .token_features import TokenFeatures  # noqa: F401
