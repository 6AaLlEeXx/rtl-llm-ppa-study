# Dream model code (for the toy Dream model only)

`configuration_dream.py`, `modeling_dream.py` and `generation_utils.py` are the Dream architecture's
model code (Copyright 2024 The Dream team, HKUNLP Group and the HuggingFace Inc. team; Apache License 2.0,
see `LICENSE`), as distributed in the `dllm` project (github.com/ZHZisZZ/dllm,
`dllm/pipelines/dream/models/`). It is the same code that DiffuCoder and Dream-Coder ship as their remote
code: `is_causal=False` hard-coded, the attention mask passed to attention as given.

One difference matters: dllm's `DreamModel.forward` converts the attention mask itself (a `[B, T]` mask to the
pairwise bool form, and any 4D mask with `.to(torch.bool)`), while the code on Hugging Face passes the mask to
the network unchanged. `tests/fixtures/make_fixtures.py dream` therefore writes two toy models with the same
tiny random weights: `toy/dream` with that conversion block removed (as on Hugging Face) and `toy/dream_dllm`
with the code verbatim. The tests check that our mask handling (`mlops/loading/dream.py`) is correct for both.
They need transformers >= 4.46 (`requirements-dream.txt`); with the LLaDA pin (4.38.2) those tests are skipped.
