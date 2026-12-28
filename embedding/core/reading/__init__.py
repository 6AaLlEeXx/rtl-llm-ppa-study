"""Steps 3-4 of an embedding: hidden states out of the network (``hidden.py``), one read of the written
input (``reading.py``), pooling by token role (``pooling.py``) and the named vectors returned (``outputs.py``).

``Reader`` / ``RobustReader`` are re-exported here, so ``from embedding.core.reading import Reader`` works
as before the move."""
from .reading import Reader, RobustReader  # noqa: F401
