"""Turning Verilog into vectors with a (fine-tuned) language model.

The big picture
---------------
A language model reads text and keeps one hidden vector per token in every
layer. An embedding is a fixed-size summary of those vectors. We make the
summary *task-aware* by asking the model a question about the code and reading
the vectors at the place where it has to answer:

    [prompt head] [Verilog code] [prompt tail] [answer opening] [ANSWER POSITION(S)]

so the answer positions must encode "the area / power / timing / function of
this design" to answer well. Or, with ``embedding.raw_code``, the model reads
only the code (``[BOS] code``) and the code tokens are pooled. For a batch of
code chunks:

1. Build the input (layout.py: ``Layout.build``). Every token gets a *role*
   (roles.py): PROMPT, CODE or SLOT (answer). Roles decide what gets pooled.
2. Run the model once and grab the hidden states of the chosen layers
   (hidden.py: ``capture_hidden``; reading.py: ``Reader``).
3. Pool tokens of the chosen roles into one vector per layer (pooling.py),
   normalise, and average or concatenate across layers (outputs.py: ``"main"``).

Where the code is (each file starts with its own explanation)::

    embedder.py           Embedder: checks the configuration, picks the parts below, batches, returns vectors
    family.py             what a model family must provide (mlops/encoders/<family>/readout.py) and its capabilities
    stats.py              counters for meta.json
    input/layout.py       step 1   prompt templates and the input of one chunk (tokenizer only, no model)
    input/roles.py                 token roles
    reading/hidden.py     step 2   layer selection, one forward pass stopped after the deepest layer
    reading/reading.py    step 2   Reader (one read) / RobustReader (masked views averaged)
    reading/pooling.py    step 3   pooling strategies, registered by name
    reading/outputs.py    step 3   the returned vectors ("main"), normalised

Optional extensions (all off by default, see the config):

* **Raw code** (``embedding.raw_code``): no chat wrapper, no prompt, no answer slots - only BOS and the
  code, pooled with ``code_mean`` / ``code_max`` / ``all_mean`` / ``last_token`` (the last code token, the
  standard decoder embedding) or ``masked_mean`` with robust vectors.
  The ``embedding.prompt`` settings are not used.
* **Property fields** (``embedding.answer_fields``, LLaDA only): instead of one answer, the
  model answers several labelled fields - ``Function: [ans] Area: [ans] Power:
  [ans] ...`` - and the vector is either the mean over all field answers
  (``pooling: "mean"``) or the per-field means concatenated (``"concat"``,
  one sub-vector per property).
* **Robust vectors** (``embedding.robust``, LLaDA only): the input is embedded
  ``num_views`` times, each time with a random fraction ``mask_temperature`` of
  the chosen part (``maskable``: prefix / code / full) replaced by [MASK]; the
  vectors are averaged. ``pool_over`` decides whether each view pools only the
  answer positions or the answer positions plus the masked positions; the pooling
  ``masked_mean`` pools only the masked positions.

The model family decides only *where the answer sits*; that code lives in
``mlops/encoders/diffusion_rtl/readout.py`` (k [MASK] answer slots) and
``mlops/encoders/causal_lm/readout.py`` (last token). Both families receive exactly the same
text up to the answer opening.

Text layout (``wrap_head/wrap_tail`` come from the prompt style - Alpaca or chat
template - and ``head/tail/answer`` from the prompt preset, see mlops/data/prompts.py)::

    prompt:    [BOS] wrap_head head ```verilog CODE``` tail wrap_tail answer      + family part
    deeprtl:   [BOS] wrap_head head CODE wrap_tail answer                          + family part
    raw_code:  [BOS] CODE

(``embedding.mode``, ``embedding.reasoning`` and ``embedding.comments`` - reasoning written before the
read and in-code comments - were removed; old configs that leave them off still load.)
"""
from __future__ import annotations

import numpy as np
import torch

from mlops.data.prompts import resolve_style
from mlops.loading import family_package, find_blocks, load_model

from .family import check_capabilities
from .reading.hidden import resolve_layers
from .input.layout import Layout
from .reading.outputs import Outputs
from .reading.reading import Reader, RobustReader
from .stats import EmbedStats

RAW_POOLINGS = ("code_mean", "code_max", "all_mean", "last_token", "masked_mean")


def check_settings(ecfg: dict) -> None:
    """Stop on settings that would run but give a meaningless vector (raw code, ``masked_mean``).

    Raises:
        ValueError: what was found and how to fix it.
    """
    pooling, robust = ecfg["pooling"], ecfg["robust"]
    if "masked_mean" in pooling and not robust["enabled"]:
        raise ValueError("pooling 'masked_mean' averages the positions a robust view masked; "
                         "set embedding.robust.enabled=true or choose another pooling")
    if not ecfg.get("raw_code"):
        return
    bad = [p for p in pooling if p not in RAW_POOLINGS]
    if bad:
        raise ValueError(f"embedding.raw_code reads only BOS + code, so there is no answer to pool; pooling {bad} "
                         f"is not possible - use one of {list(RAW_POOLINGS)}")
    if ecfg["answer_fields"]["enabled"]:
        raise ValueError("embedding.raw_code has no answer, so no property fields; set answer_fields.enabled=false")
    if robust["enabled"] and robust["maskable"] == "prefix":
        raise ValueError("embedding.raw_code has no prompt before the code, so robust.maskable='prefix' would mask "
                         "nothing; use robust.maskable='code'")
    p = ecfg["prompt"]
    set_parts = [k for k in ("head", "tail", "answer") if p.get(k) is not None]
    if set_parts:
        raise ValueError(f"embedding.raw_code uses no prompt, but embedding.prompt.{'/'.join(set_parts)} is set; "
                         "remove it or set raw_code=false")


class Embedder:
    """Embed Verilog with the strategy in ``cfg["embedding"]`` (see the module docstring).

    Typical use::

        emb = Embedder(load_config("llada_instruct.json"), checkpoint="runs/llada-instruct-lora/final")
        X = emb.embed_texts([verilog_a, verilog_b])        # [2, D], L2-normalised

    The constructor checks the configuration and picks one part per step: ``layout`` (the input),
    ``reader`` (how it is read) and ``outputs`` (which vectors are returned). The family-specific part
    comes from ``readout`` (``mlops/encoders/diffusion_rtl/readout.py`` or ``mlops/encoders/causal_lm/readout.py``).
    """

    def __init__(self, cfg: dict, checkpoint: str | None = None, loaded=None):
        """Load (or reuse) the model and set up the parts.

        Args:
            cfg: resolved config.
            checkpoint: trained weights folder, or None for the pre-trained model;
                ignored when ``loaded`` is given.
            loaded: an already loaded ``mlops.loading.Loaded`` model to reuse.

        Raises:
            ValueError: contradictory settings (``check_settings``), or a feature the model family does
                not support (robust vectors / property fields on a causal LM).
        """
        self.cfg, self.ecfg = cfg, cfg["embedding"]
        check_settings(self.ecfg)
        self.lm = loaded or load_model(cfg, training=False, checkpoint_dir=checkpoint)
        self.model, self.tok, self.mask_id, self.device = self.lm.model, self.lm.tokenizer, self.lm.mask_id, self.lm.device
        self.readout = family_package(self.lm.family).readout       # family-specific answer position
        self.layers = resolve_layers(self.ecfg["layers"], len(find_blocks(self.model)[1]))
        style = cfg["prompt_style"] if cfg["prompt_style"] != "auto" else self.lm.prompt_style   # e.g. RTLCoder: plain
        self.style = resolve_style(style, self.lm.instruct, self.tok)

        e = self.ecfg
        self.stats = EmbedStats()
        self.layout = Layout(cfg, self.tok, self.style, self.readout, self.mask_id, self.device, self.stats)
        n_fields = len(self.layout.fields)
        self.reader = (RobustReader(self.model, self.layers, e, n_fields, self.mask_id, cfg["seed"])
                       if e["robust"]["enabled"] else Reader(self.model, self.layers, e, n_fields))
        self.outputs = Outputs(e["normalize"])
        # every part says which family capabilities it needs; one check for all of them
        fields = {"fields": "property fields"} if e["answer_fields"]["enabled"] else {}
        check_capabilities(self.readout, {**fields, **self.reader.needs, **self.outputs.needs})

    # ------------------------------------------------------------------ step 1: the input (layout.py)
    def _ids(self, text: str) -> list[int]:
        """Token ids of ``text`` without special tokens (``Layout.ids``)."""
        return self.layout.ids(text)

    def overhead_tokens(self) -> int:
        """Most tokens added to a chunk of code (``Layout.overhead_tokens``)."""
        return self.layout.overhead_tokens()

    def build(self, code_ids: list[int]) -> tuple[list[int], list[int]]:
        """Input ids and roles for one chunk of code (``Layout.build``)."""
        return self.layout.build(code_ids)

    def pad(self, items, left: bool = False):
        """Pad built items into [B, T] tensors on the model's device (``Layout.pad``)."""
        return self.layout.pad(items, left)

    # ------------------------------------------------------------------ outputs (outputs.py)
    def output_names(self) -> list[str]:
        """Names of the vectors returned for every item: ``"main"``, the embedding of this configuration."""
        return self.outputs.names()

    # ------------------------------------------------------------------ steps 2-3 on one batch
    @torch.no_grad()
    def _embed_batch(self, items) -> dict[str, torch.Tensor]:
        """Embed one batch of built items: pad, read (steps 2-3), name the outputs.

        Args:
            items: list of ``(ids, roles)`` from ``build``.

        Returns:
            Dict output name -> [B, D'] vectors (see ``output_names``).
        """
        ids, roles = self.layout.pad(items)
        final = self.reader.read(ids, roles)
        self.stats.batches += 1
        return self.outputs.assemble(final)

    # ------------------------------------------------------------------ public batch API
    def embed_code_ids_multi(self, codes: list[list[int]], progress: bool = False) -> dict[str, np.ndarray]:
        """Embed many token-id sequences and return every output (see ``output_names``).

        Items are sorted by length and packed into batches of at most
        ``embedding.max_tokens_per_batch`` tokens; results are returned in the original order.

        Args:
            codes: list of code token-id lists (one per chunk).
            progress: print a progress counter.

        Returns:
            Dict output name -> [N, D'] float32 array.
        """
        items = [self.build(c) for c in codes]
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        out = {name: [None] * len(items) for name in self.output_names()}
        budget = self.ecfg["max_tokens_per_batch"]
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and len(items[order[end]][0]) * (end - start + 1) <= budget:
                end += 1
            vecs = {k: v.cpu().numpy() for k, v in self._embed_batch([items[i] for i in order[start:end]]).items()}
            for name, arr in vecs.items():
                for j, i in enumerate(order[start:end]):
                    out[name][i] = arr[j]
            if progress:
                print(f"\r[embed] {end}/{len(order)}", end="", flush=True)
            start = end
        if progress:
            print()
        return {name: np.stack(v).astype(np.float32) for name, v in out.items()}

    def embed_code_ids(self, codes: list[list[int]], progress: bool = False) -> np.ndarray:
        """Embed many token-id sequences; the main batch API (only the ``"main"`` output).

        Args:
            codes: list of code token-id lists (one per chunk).
            progress: print a progress counter.

        Returns:
            [N, D'] float32 array, one row per sequence, in input order.
        """
        return self.embed_code_ids_multi(codes, progress)["main"]

    def embed_texts(self, codes: list[str], max_code_tokens: int | None = None) -> np.ndarray:
        """Embed Verilog strings.

        Args:
            codes: list of Verilog source strings.
            max_code_tokens: truncate each code to this many tokens (None = no limit;
                long designs should go through ``embed_designs`` and chunking instead).

        Returns:
            [N, D'] float32 array, one row per string.
        """
        ids = [self._ids(c)[:max_code_tokens] if max_code_tokens else self._ids(c) for c in codes]
        return self.embed_code_ids(ids)
