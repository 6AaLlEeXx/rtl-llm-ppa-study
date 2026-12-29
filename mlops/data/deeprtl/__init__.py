"""DeepRTL-specific data handling: which category a row belongs to, which rows are used, in what order.

    categories.py   the six DeepRTL instructions -> (category, direction); the module / line a row is about
    selection.py    ``data.deeprtl``: per-category fractions or mix shares, curriculum order, replay

The rest of the data pipeline (filters, leak removal, leak-safe split, report) works for any source and
lives one folder up (mlops/data/). A source is treated as DeepRTL when it is the ``deeprtl`` registry
entry, or a local copy that names it (``{"registry": "deeprtl", "path": ...}``).
"""
from .categories import CATEGORIES, DIRECTIONS, INSTRUCTIONS, classify, code_line, module_text  # noqa: F401
from .selection import DEFAULTS, settings, stages, sample_train, used_categories  # noqa: F401

DEEPRTL_HF_ID = "liuyi2000/deeprtl_finetuning_dataset"


def is_deeprtl(src) -> bool:
    """True for the ``deeprtl`` registry entry and for configs that build on it."""
    if isinstance(src, str):
        return src == "deeprtl"
    return src.get("registry") == "deeprtl" or src.get("hf_id") == DEEPRTL_HF_ID
