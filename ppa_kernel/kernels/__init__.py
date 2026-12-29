"""Kernels from gradient features: LoRA part per block (``lora.py``) from stored rows (``rows.py``), the probe
part in closed form (``probe.py``), and the variants a run reports (``variants.py``)."""
from .lora import block_kernel, lora_kernels  # noqa: F401
from .probe import probe_kernel  # noqa: F401
from .rows import RowStore, device_of, exact_float32  # noqa: F401
from .variants import VARIANTS, FoldKernels, KernelSettings, kernel_parts, variant, variant_kernel  # noqa: F401
