"""Training data: dataset registry, prompt formats, the cleaning/split/tokenize pipeline, batching.

    registry.py   built-in datasets (see docs/DATASETS.md)
    prompts.py    prompt styles (Alpaca / chat template) and embedding prompt presets
    pipeline.py   load -> clean -> dedup -> split (text level, model independent) -> tokenize
    batching.py   length-grouped batches and the collator that marks target tokens
"""
from .batching import Collator, length_grouped_batches, pack_by_tokens  # noqa: F401
from .pipeline import build_datasets, build_text_splits  # noqa: F401
from .registry import DATASET_REGISTRY  # noqa: F401
