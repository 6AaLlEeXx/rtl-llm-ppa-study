# ppa_kernel/kernels/ — from features to kernels

| file | contents |
|---|---|
| `rows.py` | `RowStore`: one fold's stored rows of one seed, memory-mapped, read one column range at a time; `exact_float32` (TF32 off); `device_of` |
| `lora.py` | `lora_kernels`: the LoRA kernel block by block (exact integers for ternary features), plain and with every block at unit mean diagonal over the training rows; Nyström columns only when asked |
| `probe.py` | `probe_kernel`: δ_kl (⟨T(z), T(z′)⟩ + 1), closed form |
| `variants.py` | `FoldKernels` (the stored kernels of a fold), `KernelSettings`, the variants `probe` / `probe_ntk` / `lora_ntk` / `entk` registered with `@variant` |
