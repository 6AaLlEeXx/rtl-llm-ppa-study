"""Embeddings: turning Verilog chunks and whole multi-file designs into vectors.

    core/       one chunk of code -> one vector (both model families)
      embedder.py   Embedder: picks one part per step, batches
      input/        step 1: prompt layout and token roles (no model)
      reading/      steps 2-3: hidden states out of the network, pooling, named outputs
    rtl/        Verilog designs -> text, chunks and chunk weights (no model)
      chunking.py   design folders -> concatenated text -> module-aware chunks
      yosys.py      synthesis-based chunk importance weights
    pipelines/  the commands: data in, files out
      designs.py    ``cli.py embed`` (RTL-Dataset-style design folders)
      circuitnet.py ``cli.py embed --circuitnet`` (CircuitNet 3.0 + PPA labels, packages)
      experiment.py ``cli.py experiments no_reasoning``
"""
from .core.embedder import Embedder  # noqa: F401
from .pipelines.designs import embed_designs  # noqa: F401
