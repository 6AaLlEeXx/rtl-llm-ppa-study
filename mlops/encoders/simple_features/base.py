"""Shared base of the simple feature extractors: the ``Extractor`` interface and design loading.

Every extractor has the same interface::

    ext.feature_names() -> list[str]
    ext.extract(code)          -> np.ndarray   one code string (one module or several)
    ext.extract_design(folder) -> np.ndarray   a design folder, read exactly like the embedding pipeline
    ext.fit(...) / ext.save(path) / Extractor.load(path)      (where something is fitted)
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

# 37 curated keywords (PLAN.md §3)
KEYWORDS = ["module", "endmodule", "input", "output", "inout", "parameter", "localparam",
            "wire", "reg", "integer", "genvar", "signed",
            "assign", "always", "initial", "begin", "end",
            "if", "else", "case", "casez", "casex", "endcase", "default", "for", "while",
            "posedge", "negedge",
            "generate", "endgenerate", "function", "endfunction", "task", "endtask",
            "logic", "always_ff", "always_comb"]


def read_design(folder, exclude=("latch_map.v",)):
    """Load a design folder exactly as the embedding pipeline does (``embedding.rtl.chunking.load_design``)."""
    from embedding.rtl.chunking import load_design
    return load_design(Path(folder), list(exclude))


class Extractor:
    """Base class: ``extract_design`` reads the folder and calls ``_from_design`` (default: ``extract`` on the text)."""
    prefix = "x"
    exclude = ("latch_map.v",)

    def feature_names(self) -> list[str]:
        raise NotImplementedError

    def extract(self, code: str) -> np.ndarray:
        raise NotImplementedError

    def extract_design(self, folder) -> np.ndarray:
        return self._from_design(read_design(folder, self.exclude))

    def _from_design(self, design) -> np.ndarray:
        return self.extract(design.text)

    def fit(self, *args, **kwargs):
        return self

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return _Unpickler(f).load()


class _Unpickler(pickle.Unpickler):
    """Also reads files saved before the package moved: from ``simple_features`` to ``encoders.simple_features``,
    and from there to ``mlops.encoders.simple_features`` (a pickle stores its classes' module paths)."""

    def find_class(self, module, name):
        if module == "simple_features" or module.startswith("simple_features."):
            module = "mlops.encoders." + module
        elif module == "encoders" or module.startswith("encoders."):
            module = "mlops." + module
        return super().find_class(module, name)
