"""Step 1 of an embedding: the input sequence of one chunk of code (token ids + a role per token).

``Layout`` needs only the tokenizer and the config, never the model, so it can be built and tested
on its own. It tokenizes the fixed text around the code once and then builds every chunk's input::

    prompt:     [BOS] wrap_head head ```verilog CODE``` tail wrap_tail answer        + family part
    unfenced:   [BOS] wrap_head head CODE tail wrap_tail answer                      + family part
    raw_code:   [BOS] CODE

``wrap_head/wrap_tail`` come from the prompt style (Alpaca or chat template) and ``head/tail/answer``
from the prompt preset (mlops/data/prompts.py). Presets with ``fence: false`` (``deeprtl``,
``deeprtl_boiler``) put the code unfenced after ``head`` and a blank line, exactly as the fine-tuning
rows were formatted. An ``answer`` containing ``{module}`` (``deeprtl_boiler``: "The module `{module}`
implements") gets the name of the chunk's first ``module`` per chunk; a chunk without a module header
gets the opening without the name ("The module implements"), and is counted in the stats.

The *family part* - where the answer sits - is added by the model family's readout (``extend_input``):
LLaDA appends [MASK] answer slots, a causal LM marks its last token. With ``embedding.raw_code`` there
is no prompt, no answer and no family part: only BOS and the code (pool it with ``code_mean``,
``code_max``, ``all_mean``, ``last_token`` or, with robust vectors, ``masked_mean``).
"""
from __future__ import annotations

import re

import torch

from mlops.data.prompts import code_block, embed_prompt, wrap

from .roles import CODE, FIELD_BASE, PAD, PROMPT, SLOT

_MODULE = re.compile(r"\bmodule\s+([A-Za-z_][\w$]*)")
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
MAX_NAME_TOKENS = 48            # longer module names are left out of the opening (keeps overhead bounded)


def module_name(code: str) -> str | None:
    """Name of the first ``module`` declared in ``code`` (comments ignored), or None."""
    m = _MODULE.search(_COMMENTS.sub(" ", code))
    return m.group(1) if m else None


class Layout:
    """The input layout of an embedding configuration (``cfg["embedding"]``).

    Attributes set from the config (read by the family readouts):
        raw: ``embedding.raw_code`` - BOS + code only.
        before / after: token ids before and after the code (fixed for every chunk; with a ``{module}``
            opening ``after`` is built per chunk).
        k: answer slots per answer (``readout.answer_slots``; 0 for causal LMs and for raw code).
        fields: tokenized property-field labels ("\\nFunction:", ...), [] when fields are off.
        tok, mask_id, device: tokenizer, [MASK] id (diffusion models) and where ``pad`` puts tensors.
    """

    def __init__(self, cfg: dict, tokenizer, style: str, readout, mask_id: int | None, device, stats=None):
        """Tokenize the fixed text around the code.

        Args:
            cfg: resolved config (``embedding`` section).
            tokenizer: the model's tokenizer.
            style: resolved prompt style (``mlops.data.prompts.resolve_style``).
            readout: the family readout (decides ``k`` and adds the family part in ``build``).
            mask_id: [MASK] id (diffusion models) or None.
            device: torch device for ``pad``.
            stats: optional ``EmbedStats`` that counts built chunks and openings without a module name.
        """
        self.cfg, self.ecfg = cfg, cfg["embedding"]
        self.tok, self.mask_id, self.device, self.readout, self.stats = tokenizer, mask_id, device, readout, stats
        self.raw = bool(self.ecfg.get("raw_code", False))
        self._build_templates(style)

    def ids(self, text: str) -> list[int]:
        """Token ids of ``text`` without special tokens ([] for an empty string)."""
        return self.tok(text, add_special_tokens=False)["input_ids"] if text else []

    def _build_templates(self, style: str) -> None:
        """Pre-tokenize the fixed text around the code (it is the same for every chunk).

        Sets ``before`` (BOS + style head + prompt head + code fence), ``after`` (closing fence + prompt
        tail + style tail + answer opening), ``k`` (answer slots) and ``fields`` (tokenized field labels).
        """
        fcfg = self.ecfg["answer_fields"]
        if self.raw:                                   # BOS + code: no wrapper, prompt, answer or slots
            self.before = [self.tok.bos_token_id] if self.tok.bos_token_id is not None else []
            self.after, self.k, self.fields, self.opening = [], 0, [], None
            return
        p = embed_prompt(self.ecfg["prompt"])
        w_head, w_tail, add_bos = wrap(style, self.tok)
        bos = [self.tok.bos_token_id] if add_bos and self.tok.bos_token_id is not None else []

        if not p["fence"]:                             # DeepRTL style: instruction, blank line, raw code
            user_before = p["head"] + "\n\n" if p["head"] else ""
            user_after = "\n\n" + p["tail"] if p["tail"] else ""
        elif p["head"] or p["tail"]:                   # code as a fenced block between the instructions
            pre_code, post_code = code_block("").split("")    # a private-use character marks the code
            user_before = (p["head"] + "\n\n" if p["head"] else "") + pre_code
            user_after = post_code + ("\n\n" + p["tail"] if p["tail"] else "")
        else:                                          # "code_only" preset: the bare code
            user_before, user_after = "", ""

        self.k = self.readout.answer_slots(self.ecfg)
        # property fields: tokenized labels "\nFunction:", "\nArea:", ... appended after the answer opening
        self.fields = [self.ids(f"\n{name}:") for name in fcfg["names"]] if fcfg["enabled"] else []
        self.before = bos + self.ids(w_head + user_before)
        if "{module}" in p["answer"]:                  # opening with the chunk's module name: built per chunk
            self.opening, self.after_text, self._after = p["answer"], user_after + w_tail, {}
            self.after = self.after_for(None)          # the shortest form (overhead_tokens adds the name)
        else:
            self.opening = None
            self.after = self.ids(user_after + w_tail + p["answer"])

    def after_for(self, name: str | None) -> list[int]:
        """``after`` with the ``{module}`` opening filled in (``name`` None: the opening without the name)."""
        if name not in self._after:
            text = (self.opening.replace("{module}", name) if name is not None
                    else self.opening.replace(" `{module}`", "").replace("{module}", ""))
            self._after[name] = self.ids(self.after_text + text)
        return self._after[name]

    def overhead_tokens(self) -> int:
        """Most tokens added to a chunk of code: prompt, answer opening (with a module name of at most
        ``MAX_NAME_TOKENS`` tokens) and answer slots.

        ``rtl.chunk_tokens + overhead_tokens()`` must fit the model's context (checked in ``embed_designs``).
        """
        n_answer = sum(len(f) + self.k for f in self.fields) if self.fields else self.k
        name = MAX_NAME_TOKENS + 4 if self.opening is not None else 0   # the name and its backticks
        return len(self.before) + len(self.after) + name + n_answer

    # ------------------------------------------------------------------ the parts of one input
    def answer_part(self, slot_id: int, k: int) -> tuple[list[int], list[int]]:
        """Answer slots that follow the answer opening (diffusion models).

        Args:
            slot_id: token used for the slots ([MASK]).
            k: slots per answer.

        Returns:
            ``(ids, roles)``: ``[slot_id] * k`` with role SLOT, or, with property
            fields, ``label_f + [slot_id] * k`` per field with role FIELD_BASE + f.
        """
        if not self.fields:
            return [slot_id] * k, [SLOT] * k
        ids, roles = [], []
        for f, label in enumerate(self.fields):
            ids += label + [slot_id] * k
            roles += [PROMPT] * len(label) + [FIELD_BASE + f] * k
        return ids, roles

    def _after_chunk(self, code_ids: list[int]) -> list[int]:
        """``after`` for one chunk: the fixed one, or the opening with the chunk's module name."""
        if self.opening is None:
            return self.after
        name = module_name(self.tok.decode(code_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        if name is not None and len(self.ids(name)) > MAX_NAME_TOKENS:
            name = None
        if name is None and self.stats is not None:
            self.stats.openings_without_module += 1
        return self.after_for(name)

    def build(self, code_ids: list[int]) -> tuple[list[int], list[int]]:
        """Input ids and roles for one chunk of code.

        Args:
            code_ids: token ids of the code.

        Returns:
            ``(ids, roles)`` lists: shared text + code + text up to the answer opening, then the
            family's answer part (``readout.extend_input``); with ``raw_code`` only BOS + code.
        """
        if self.stats is not None:
            self.stats.chunks += 1
        if self.raw:
            return self.before + list(code_ids), [PROMPT] * len(self.before) + [CODE] * len(code_ids)
        after = self._after_chunk(code_ids)
        ids = self.before + list(code_ids) + after
        roles = [PROMPT] * len(self.before) + [CODE] * len(code_ids) + [PROMPT] * len(after)
        return self.readout.extend_input(self, ids, roles)

    def pad(self, items, left: bool = False):
        """Pad a list of ``(ids, roles)`` into tensors on the model's device.

        Args:
            items: list of ``(ids, roles)`` lists of equal length per item.
            left: pad on the left.

        Returns:
            ``(ids, roles)`` [B, T] long tensors; padding has the pad token id and role PAD.
        """
        T = max(len(i) for i, _ in items)
        ids = torch.full((len(items), T), self.tok.pad_token_id, dtype=torch.long)
        roles = torch.full((len(items), T), PAD, dtype=torch.long)
        for b, (i, r) in enumerate(items):
            sl = slice(T - len(i), T) if left else slice(0, len(i))
            ids[b, sl], roles[b, sl] = torch.tensor(i), torch.tensor(r)
        return ids.to(self.device), roles.to(self.device)
