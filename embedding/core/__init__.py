"""One chunk of code -> one vector: ``Embedder`` and its parts (see embedding/README.md).

    embedder.py   Embedder: wires the steps together
    family.py     what a model family must provide (mlops/encoders/<family>/readout.py), capability check
    stats.py      counters written to meta.json
    input/        step 1: the input of one chunk     roles.py  layout.py
    reading/      steps 2-3: hidden states -> vectors hidden.py  reading.py  pooling.py  outputs.py

The files used to sit directly in this folder; their old import paths (``embedding.core.roles``,
``embedding.core.hidden``, ...) still work and give the same module objects (``compat.redirect_old_modules``).
"""
from compat import redirect_old_modules

redirect_old_modules(__name__, {                 # old module name -> where it lives now
    "roles": "input.roles",
    "layout": "input.layout",
    "hidden": "reading.hidden",
    "pooling": "reading.pooling",
    "outputs": "reading.outputs",
})
