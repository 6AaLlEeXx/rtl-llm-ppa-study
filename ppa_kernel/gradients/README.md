# ppa_kernel/gradients/ — the differentiable model and its gradients

f(x) = W · (e(x) − μ) / σ + b: a linear probe on a differentiable embedding, with a new LoRA inside the LLM.

| file | contents |
|---|---|
| `diff_embed.py` | `DiffEmbedder`: the `Embedder`'s chunk vectors with the autograd graph kept, combined into the design vector as `cli.py embed` does; `check_supported` (direct mode only: no generated text, no random views) |
| `linear_probe.py` | `LinearProbe` (buffers μ, σ; parameters W, b), `fit_probe` (closed-form ridge on standardised embeddings), `LinearProbeTrainer` |
| `ntk_lora.py` | `NtkLora`: the new LoRA "ntk" on top of the trained adapter, in blocks up to the read layer; B = 0, A seeded on CPU; only B trains (float32) |
| `raw_grad.py` | `RawGrad.design_grads`: gradients of every (probe, output) w.r.t. every B, one forward per chunk and batched backward passes (`ntk.backward_batch`); checks: B = 0, recomputed vectors equal the stored ones, every piece gets a gradient, all finite. `design_features` applies the transform; `pair_kernel` computes one [d, d] block directly |

Gradients of the probe itself are not computed here: they are closed-form (`kernels/probe.py`).
