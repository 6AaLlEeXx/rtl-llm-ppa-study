"""``Concat`` and ``Standardized``: combine extractors and put raw counts on a common scale."""
from __future__ import annotations

import numpy as np

from .base import Extractor, read_design


class Concat(Extractor):
    """Concatenate extractors; each part keeps its own design-level rule. Names keep their prefixes."""

    def __init__(self, parts):
        self.parts = list(parts)

    def feature_names(self):
        return [n for p in self.parts for n in p.feature_names()]

    def fit(self, *args, **kwargs):
        for p in self.parts:
            if isinstance(p, Standardized):
                p.fit(*args, **kwargs)
        return self

    def extract(self, code):
        return np.concatenate([p.extract(code) for p in self.parts])

    def extract_design(self, folder):
        design = read_design(folder)
        return np.concatenate([p._from_design(design) for p in self.parts])


class Standardized(Extractor):
    """Optional ``log1p`` + z-score around another extractor, fitted on designs or code strings."""

    def __init__(self, inner: Extractor, log: bool = True):
        self.inner, self.log = inner, log
        self.mu = self.sigma = None

    def feature_names(self):
        return [f"std({n})" for n in self.inner.feature_names()]

    def _pre(self, x):
        return np.log1p(np.maximum(x, 0)) if self.log else x

    def fit(self, codes=None, designs=None, **_):
        """Fit on a list of code strings and / or design folders."""
        X = [self.inner.extract(c) for c in (codes or [])] + [self.inner.extract_design(d) for d in (designs or [])]
        X = self._pre(np.array(X, dtype=np.float64))
        self.mu = np.nanmean(X, 0)
        self.sigma = np.nanstd(X, 0)
        self.sigma[~(self.sigma > 1e-12)] = 1.0
        return self

    def _apply(self, x):
        if self.mu is None:
            raise RuntimeError("Standardized is not fitted")
        return (self._pre(x) - self.mu) / self.sigma

    def extract(self, code):
        return self._apply(self.inner.extract(code))

    def _from_design(self, design):
        return self._apply(self.inner._from_design(design))
