"""Loading the model: registry of supported checkpoints, LoRA/QLoRA/full fine-tuning, checkpoints.

    registry.py   short model names, model family, family -> code package
    model.py      load_model(), save_trainable(), structural helpers
"""
from .model import (Loaded, count_parameters, find_blocks, forward_logits, load_model,  # noqa: F401
                    save_trainable)
from .registry import MODEL_REGISTRY, family_package, resolve_model  # noqa: F401
