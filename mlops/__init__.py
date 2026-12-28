"""Everything that makes and serves the models: data, training, model loading, model families, configs.

    configs/    JSON presets (default.json lists every setting; others "extends" it)
    data/       training texts: dataset registry, prompts, splits, batching
    training/   the fine-tuning loop: trainer, optimisers and schedules, metrics, token matching
    loading/    loading a model with its trained weights (LoRA / DoRA / full), the model registry
    encoders/   model families (diffusion_rtl = LLaDA, causal_lm = LLaMA / RTLCoder) and simple_features

These folders used to sit at the repository root; ``import data`` / ``loading`` / ``training`` / ``encoders``
(and every submodule, and pickles that refer to them) still work and give the same module objects
(``compat.redirect_old_packages``). Config presets are still found by name: ``cli.py train llada_instruct.json``.
"""
from compat import redirect_old_packages

redirect_old_packages({name: f"{__name__}.{name}" for name in ("data", "training", "loading", "encoders")})
