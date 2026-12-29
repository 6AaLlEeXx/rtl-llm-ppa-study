"""``TokenFeatures``: LSA-style token features over identifier-normalized code (PLAN.md §4).

Rename what the code defines (header names -> a, b, ...; internal names -> I_a, ...; modules -> m1, ...),
count numbers as NUMBER and drop them, BPE-tokenize the rest (renamed names are atomic tokens),
take frequencies of [keywords | NUMBER | top-k tokens] over the module's lexical tokens, z-score,
PCA, append log size. Designs: per module, then a weighted average.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import numpy as np

from .base import KEYWORDS, Extractor
from .verilog_lex import letters, parse_modules, strip_comments


_SCHEME = re.compile(r"^(?:[a-z]+|I_[a-z]+|m\d+)$")


def normalize_design(code: str, keep_words: bool = False) -> list[dict]:
    """Identifier-normalize every module of a design (PLAN.md §4.1, steps 1-4).

    Header names -> a, b, ...; internal names -> I_a, I_b, ...; defined modules -> m1, m2, ...
    (per design); named ports of defined children -> the child's letters; everything not defined in
    the code keeps its name. Numbers are counted and removed; whitespace disappears because the
    result is a token list.

    Returns:
        One compact dict per module: ``atomic`` (Counter of renamed names, each an atomic token),
        ``text`` (all other words joined by spaces, the BPE input), ``kw`` (keyword Counter),
        ``n_number``, ``n_lex`` (lexical tokens incl. numbers), ``kept`` (identifiers kept verbatim),
        ``name``; plus ``words`` [(text, atomic)] in order when ``keep_words``.
    """
    mods = parse_modules(code)
    mmap = {m.name: f"m{i + 1}" for i, m in enumerate(mods)}
    header = {m.name: {n: letters(i) for i, n in enumerate(m.header_names())} for m in mods}
    out = []
    for m in mods:
        hmap = header[m.name]
        imap = {n: "I_" + letters(i) for i, n in enumerate(m.internal_names())}
        port_at = {}                                        # token index -> child's letter for ".p(" of defined children
        for inst in m.instances:
            if inst.child in header:
                a, b = inst.span
                for k in range(a, b - 1):
                    if m.toks[k].text == "." and m.toks[k + 1].kind == "id":
                        nm = m.toks[k + 1].text.lstrip("\\")
                        if nm in header[inst.child]:
                            port_at[k + 1] = header[inst.child][nm]
        words, kw, n_number, kept = [], Counter(), 0, 0
        for k, t in enumerate(m.toks):
            if t.kind == "num":
                n_number += 1
                continue
            if t.kind == "kw":
                kw[t.text] += 1
                words.append((t.text, False))
                continue
            if t.kind != "id":
                words.append((re.sub(r"\s+", "_", t.text), False))   # strings: no spaces inside a word
                continue
            nm = t.text.lstrip("\\")
            if k in port_at:
                words.append((port_at[k], True))
            elif k > 0 and m.toks[k - 1].text == ".":       # port of an undefined child / hierarchical ref
                words.append((nm, False)); kept += 1
            elif k == 1:                                    # the module's own name
                words.append((mmap[m.name], True))
            elif nm in hmap:
                words.append((hmap[nm], True))
            elif nm in imap:
                words.append((imap[nm], True))
            elif nm in mmap:
                words.append((mmap[nm], True))
            else:
                words.append((nm, False)); kept += 1
        rec = {"name": m.name, "atomic": Counter(w for w, a in words if a),
               "text": " ".join(w for w, a in words if not a), "kw": kw, "n_number": n_number,
               "n_lex": m.n_lex, "kept": kept}
        if keep_words:
            rec["words"] = words
        out.append(rec)
    return out


def extract_code(text: str) -> str | None:
    """The Verilog part of a text: from the first ``module`` to the last ``endmodule`` (None if absent)."""
    a = re.search(r"\b(?:macro)?module\b", text)
    b = text.rfind("endmodule")
    if not a or b < a.start():
        return None
    return text[a.start(): b + len("endmodule")]


def count_modules(code: str) -> int:
    """Number of ``module`` definitions (fast, comment-aware)."""
    return len(re.findall(r"(?m)^\s*(?:macro)?module\s+[A-Za-z_\\]", strip_comments(code)))


def _bin_of(n: int, edges: list[int]) -> int:
    """Index of the module-count bin: edges [1,2,3,5,9] -> bins 1, 2, 3-4, 5-8, 9+."""
    b = 0
    for i, e in enumerate(edges):
        if n >= e:
            b = i
    return b


def _normalize_worker(code):
    return normalize_design(code)


class TokenFeatures(Extractor):
    """LSA-style token features over identifier-normalized code (PLAN.md §4).

    Per module: frequencies of [36 keywords | NUMBER | top-k tokens] over the number of lexical
    tokens N -> z-score -> PCA (variance fraction) -> append log N. Designs: per module, then a
    weighted average (``module_weights``: mean | tokens | yosys).
    """
    prefix = "tok"

    def __init__(self, vocab_size=8000, top_k=512, variance=0.95, n_components=None, module_weights="mean",
                 log_size=True, seed=0, yosys_binary="auto", yosys_timeout_s=600):
        self.vocab_size, self.top_k, self.variance, self.n_components = vocab_size, top_k, variance, n_components
        self.module_weights, self.log_size, self.seed = module_weights, log_size, seed
        self.yosys_binary, self.yosys_timeout_s = yosys_binary, yosys_timeout_s
        self.tokenizer_json = None          # serialized `tokenizers` BPE
        self.vocab: list[str] = []          # top-k feature tokens: "N:<renamed name>" (atomic) or "T:<BPE token>"
        self.mu = self.sigma = self.components = self.pca_mean = self.explained = None
        self.fit_info: dict = {}
        self._tok = None

    # ---------------------------------------------------------------- helpers
    @property
    def tok(self):
        if self._tok is None and self.tokenizer_json:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_str(self.tokenizer_json)
        return self._tok

    def __getstate__(self):
        d = dict(self.__dict__); d["_tok"] = None
        return d

    def input_names(self) -> list[str]:
        """Names of the frequency features before standardization / PCA."""
        return [f"kw/{k}" for k in KEYWORDS] + ["NUMBER"] + \
            [("name:" if v.startswith("N:") else "tok:") + v[2:] for v in self.vocab]

    def feature_names(self):
        d = self.components.shape[1] if self.components is not None else 0
        return [f"tok/pc_{i}" for i in range(d)] + (["tok/log_size"] if self.log_size else [])

    def _unit_counts(self, mods: list[dict]) -> list[Counter]:
        """Feature-token counts of each normalized module: renamed names as atomic "N:<name>" tokens,
        all other words BPE-encoded as "T:<token>"."""
        enc = self.tok.encode_batch([m["text"] or "[EMPTY]" for m in mods])
        out = []
        for m, e in zip(mods, enc):
            c = Counter({"N:" + k: v for k, v in m["atomic"].items()})
            c.update("T:" + t for t in e.tokens if t != "[EMPTY]")
            out.append(c)
        return out

    def _freq_rows(self, mods: list[dict]) -> np.ndarray:
        """[n_modules, 36 + 1 + k] frequencies over N lexical tokens."""
        index = {v: i for i, v in enumerate(self.vocab)}
        rows = np.zeros((len(mods), len(KEYWORDS) + 1 + len(self.vocab)))
        off = len(KEYWORDS) + 1
        for r, (m, counts) in enumerate(zip(mods, self._unit_counts(mods))):
            for j, k in enumerate(KEYWORDS):
                rows[r, j] = m["kw"][k]
            rows[r, len(KEYWORDS)] = m["n_number"]
            for t, c in counts.items():
                i = index.get(t)
                if i is not None:
                    rows[r, off + i] = c
            rows[r] /= max(m["n_lex"], 1)
        return rows

    # ---------------------------------------------------------------- fitting
    def fit(self, texts: list[str], max_modules=300000, bins=(1, 2, 3, 5, 9), min_bin_share=0.1, num_proc=8,
            progress=True):
        """Fit BPE, top-k, mean / std and PCA on code texts (each text = one file / code side, PLAN.md §4.2).

        Texts are binned by their number of modules and sampled so every bin gets at least
        ``min_bin_share`` of the training modules where available (the rest follows the natural
        distribution), up to ``max_modules`` modules in total.
        """
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        rng = np.random.default_rng(self.seed)
        bins = list(bins)
        counts = np.array([count_modules(t) for t in texts])
        keep = counts > 0
        texts = [t for t, k in zip(texts, keep) if k]
        counts = counts[keep]
        if not texts:
            raise ValueError("TokenFeatures.fit: none of the texts contains a Verilog module")
        b_of = np.array([_bin_of(int(c), bins) for c in counts])
        avail = np.array([counts[b_of == b].sum() for b in range(len(bins))], dtype=float)
        budget = min(max_modules, avail.sum())
        natural = avail / max(avail.sum(), 1)
        quota = np.minimum(avail, np.maximum(min_bin_share * budget, natural * budget))
        if quota.sum() > budget:                         # shrink the bins that are above their minimum
            floor = np.minimum(avail, min_bin_share * budget)
            extra = quota - floor
            scale = max(budget - floor.sum(), 0) / max(extra.sum(), 1e-9)
            quota = floor + extra * min(scale, 1.0)
        chosen = []
        for b in range(len(bins)):
            idx = np.flatnonzero(b_of == b)
            rng.shuffle(idx)
            got = 0
            for i in idx:
                if got >= quota[b]:
                    break
                chosen.append(i); got += counts[i]
        chosen.sort()
        sel = [texts[i] for i in chosen]
        if progress:
            print(f"[features] fitting on {len(sel):,} texts with {int(counts[chosen].sum()):,} modules "
                  f"(of {len(texts):,} texts / {int(counts.sum()):,} modules)")

        if num_proc > 1 and len(sel) > 200:
            from multiprocessing import Pool
            with Pool(num_proc) as pool:
                per_text = pool.map(_normalize_worker, sel, chunksize=64)
        else:
            per_text = [normalize_design(t) for t in sel]
        mods = [m for ms in per_text for m in ms]
        realized = Counter(_bin_of(len(ms), bins) for ms in per_text for _ in ms)

        # BPE on the non-atomic words
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        trainer = trainers.BpeTrainer(vocab_size=self.vocab_size, min_frequency=2,
                                      special_tokens=["[UNK]", "[EMPTY]"], show_progress=False)
        tok.train_from_iterator((m["text"] for m in mods), trainer)
        self.tokenizer_json, self._tok = tok.to_str(), None

        # top-k feature tokens by total training frequency
        total = Counter()
        for i in range(0, len(mods), 4096):
            for counts in self._unit_counts(mods[i:i + 4096]):
                total.update(counts)
        self.vocab = [t for t, _ in total.most_common(self.top_k)]

        # mean / std, then PCA via the covariance of the standardized rows (streamed in batches)
        d = len(KEYWORDS) + 1 + len(self.vocab)
        s1, s2, n = np.zeros(d), np.zeros(d), 0
        batches = [(i, min(i + 4096, len(mods))) for i in range(0, len(mods), 4096)]
        for a, b in batches:
            F = self._freq_rows(mods[a:b]); s1 += F.sum(0); s2 += (F ** 2).sum(0); n += len(F)
        self.mu = s1 / n
        self.sigma = np.sqrt(np.maximum(s2 / n - self.mu ** 2, 0))
        self.sigma[self.sigma < 1e-12] = 1.0
        C = np.zeros((d, d))
        for a, b in batches:
            Z = (self._freq_rows(mods[a:b]) - self.mu) / self.sigma
            C += Z.T @ Z
        C /= max(n - 1, 1)
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals, evecs = np.clip(evals[order], 0, None), evecs[:, order]
        ratio = np.cumsum(evals) / max(evals.sum(), 1e-12)
        k = self.n_components or int(np.searchsorted(ratio, self.variance) + 1)
        k = min(k, d)
        self.components, self.explained = evecs[:, :k], evals[:k] / max(evals.sum(), 1e-12)
        self.fit_info = {"texts": len(sel), "modules": len(mods), "input_dim": d, "pca_dim": k,
                         "variance_kept": float(ratio[k - 1]), "module_count_bins": bins,
                         "modules_per_bin": {str(b): int(realized.get(i, 0)) for i, b in enumerate(bins)},
                         "kept_identifier_rate": float(sum(m["kept"] for m in mods) / max(sum(m["n_lex"] for m in mods), 1)),
                         "data_hash": hashlib.md5("".join(sel[:2000]).encode()).hexdigest()[:12]}
        if progress:
            print(f"[features] TokenFeatures: {d} inputs -> {k} principal components "
                  f"({ratio[k - 1]:.3f} of the variance); modules per bin {self.fit_info['modules_per_bin']}")
        return self

    # ---------------------------------------------------------------- transform
    def transform_modules(self, mods: list[dict]) -> np.ndarray:
        """[n_modules, pca_dim (+1)] vectors of normalized modules."""
        if self.components is None:
            raise RuntimeError("TokenFeatures is not fitted (run fit or load a fitted file)")
        Z = (self._freq_rows(mods) - self.mu) / self.sigma
        P = Z @ self.components
        if self.log_size:
            P = np.concatenate([P, np.log([[max(m["n_lex"], 1)] for m in mods])], 1)
        return P

    def _aggregate(self, mods, P, design=None) -> np.ndarray:
        if len(P) == 0:
            return np.full(len(self.feature_names()), np.nan)
        w = np.ones(len(P))
        if self.module_weights == "tokens":
            w = np.array([m["n_lex"] for m in mods], dtype=float)
        elif self.module_weights == "yosys" and design is not None:
            w = self._yosys_weights(mods, design)
        return (w[:, None] * P).sum(0) / max(w.sum(), 1e-12)

    def _yosys_weights(self, mods, design):
        from embedding.rtl.yosys import find_yosys, module_contributions, run_yosys
        try:
            binary = find_yosys(self.yosys_binary)
            stats = run_yosys(design.rtl_dir, design.files, design.top, binary, self.yosys_timeout_s)
            contrib = module_contributions(stats, "cells")
            w = np.array([contrib.get(m["name"], 0.0) for m in mods])
            return w if w.sum() > 0 else np.ones(len(mods))
        except Exception as e:                       # noqa: BLE001 - fall back, but never silently
            print(f"[tokens] yosys failed for {getattr(design, 'name', '?')} ({type(e).__name__}: {str(e)[:120]}); "
                  "module_weights = yosys falls back to equal module weights for this design")
            return np.ones(len(mods))

    def extract(self, code: str) -> np.ndarray:
        mods = normalize_design(code)
        return self._aggregate(mods, self.transform_modules(mods) if mods else np.zeros((0, 1)))

    def _from_design(self, design):
        mods = normalize_design(design.text)
        return self._aggregate(mods, self.transform_modules(mods) if mods else np.zeros((0, 1)), design)

    def explain(self, n_top=8) -> list[list[tuple[str, float]]]:
        """For each principal component, the input features with the largest loadings."""
        names = self.input_names()
        out = []
        for j in range(self.components.shape[1]):
            c = self.components[:, j]
            idx = np.argsort(-np.abs(c))[:n_top]
            out.append([(names[i], float(c[i])) for i in idx])
        return out
