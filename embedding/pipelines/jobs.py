"""The variants the embedding experiment runs (pure data: no model, no files).

``no_reasoning_jobs``: 01-16 vary the prompt, pooling, layers, property fields and robust vectors;
17-21 read the raw code (``[BOS] code``, no prompt); 22-29 use the fine-tuning format (``deeprtl``:
DeepRTL's instruction + unfenced code), each without and with the description's usual opening
("The module `<name>` implements", ``deeprtl_boiler``); 30 reads the raw code's last token; 31-32 use a control prompt (a poem about the module). A ``Job`` is
one embedding run that writes one
result folder. Used by experiment.py; ``cli.py experiments no_reasoning --list`` prints them.

Job names (and so result folders) never change, so a rerun skips what is already done.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Job:
    """One ``embed_designs`` run and the result folders it writes.

    Attributes:
        name: job id (used for ``--variants`` selection and progress messages).
        description: what the job computes.
        overrides: overrides of the ``embedding`` config section (dotted keys).
        results: embedder output name -> (result folder relative to the
            experiment root, description of that result).
        needs: family capabilities required (embedding/core/family.py), e.g. ``["masking"]``.
    """
    name: str
    description: str
    overrides: dict
    results: dict = field(default_factory=dict)
    needs: list = field(default_factory=list)

    def __post_init__(self):
        """A job without explicit results writes its main output to a folder named after the job."""
        if not self.results:
            self.results = {"main": (self.name, self.description)}


# --------------------------------------------------------------------------- job lists

def no_reasoning_jobs() -> list[Job]:
    """All embedding variants (the name "no_reasoning" is kept for the command line and result folders)."""
    mask, fields = ["masking"], ["fields"]
    return [
        Job("01_answer_ppa", "default: PPA prompt, mean of the answer positions, layer at 75% depth", {}),
        Job("02_answer_function_prompt", "functional-description prompt instead of PPA", {"prompt.preset": "function"}),
        Job("03_answer_one_word", "PromptEOL 'in one word' prompt, 1 answer slot",
            {"prompt.preset": "one_word", "num_answer_slots": 1}),
        Job("04_answer_code_only", "no instructions, bare code", {"prompt.preset": "code_only"}),
        Job("05_code_mean", "PPA prompt, mean over code tokens", {"pooling": ["code_mean"]}),
        Job("06_code_max", "PPA prompt, max over code tokens", {"pooling": ["code_max"]}),
        Job("07_all_mean", "PPA prompt, mean over all tokens", {"pooling": ["all_mean"]}),
        Job("08_code_mean_mid_layer", "mean over code tokens at the middle layer (classic baseline)",
            {"pooling": ["code_mean"], "layers": [0.5]}),
        Job("09_multilayer", "answer + code mean, averaged over layers at 50/75/100% depth",
            {"pooling": ["answer", "code_mean"], "layers": [0.5, 0.75, 1.0]}),
        Job("10_fields_mean", "property fields (Function/Area/Power/Timing/Congestion), mean over all field answers",
            {"answer_fields.enabled": True, "answer_fields.pooling": "mean"}, needs=fields),
        Job("11_fields_concat", "property fields, one sub-vector per field, concatenated in field order",
            {"answer_fields.enabled": True, "answer_fields.pooling": "concat"}, needs=fields),
        Job("12_robust_code_answer", "robust vectors: code randomly masked, answer positions pooled, averaged over views",
            {"robust.enabled": True, "robust.maskable": "code", "robust.pool_over": "answer"}, needs=mask),
        Job("13_robust_code_masked_and_answer", "robust vectors: code randomly masked, masked + answer positions pooled",
            {"robust.enabled": True, "robust.maskable": "code", "robust.pool_over": "masked_and_answer"}, needs=mask),
        Job("14_robust_full_answer", "robust vectors: prompt and code randomly masked, answer positions pooled",
            {"robust.enabled": True, "robust.maskable": "full", "robust.pool_over": "answer"}, needs=mask),
        Job("15_robust_fields_concat", "property fields (concat) + robust vectors on the code",
            {"answer_fields.enabled": True, "answer_fields.pooling": "concat",
             "robust.enabled": True, "robust.maskable": "code", "robust.pool_over": "answer"}, needs=mask + fields),
        Job("16_answer_code_mean", "answer + code mean concatenated, one layer at 75% depth "
            "(answer slot + bidirectionally contextualised code tokens)",
            {"pooling": ["answer", "code_mean"]}),
        *raw_code_jobs(),
        *deeprtl_jobs(),
        Job("30_raw_code_last_token", "raw code, no prompt: the last code token (the usual decoder embedding: "
            "for a causal model the only token that has read the whole design)",
            {"raw_code": True, "pooling": ["last_token"]}),
        Job("31_answer_poem", "control prompt 'Write an inspiring poem about this module:': mean of the answer "
            "positions (does the task wording matter?)", {"prompt.preset": "poem"}),
        Job("32_code_mean_poem", "control prompt (poem): mean over code tokens", {"prompt.preset": "poem",
                                                                                  "pooling": ["code_mean"]}),
    ]


def raw_code_jobs() -> list[Job]:
    """17-21: only BOS + the code (``embedding.raw_code``): no chat wrapper, prompt or answer slots."""
    raw, robust = {"raw_code": True}, {"raw_code": True, "robust.enabled": True, "robust.maskable": "code"}
    return [
        Job("17_raw_code_mean", "raw code, no prompt: mean over code tokens, layer at 75% depth",
            {**raw, "pooling": ["code_mean"]}),
        Job("18_raw_code_max", "raw code, no prompt: max over code tokens", {**raw, "pooling": ["code_max"]}),
        Job("19_raw_code_mean_mid_layer", "raw code, no prompt: mean over code tokens at the middle layer",
            {**raw, "pooling": ["code_mean"], "layers": [0.5]}),
        Job("20_raw_robust_masked_mean", "raw code, robust views: mean over the masked code positions "
            "(the denoising states the model is trained on)", {**robust, "pooling": ["masked_mean"]}, needs=["masking"]),
        Job("21_raw_robust_code_mean", "raw code, robust views: mean over all code positions, masked ones included",
            {**robust, "pooling": ["code_mean"]}, needs=["masking"]),
    ]


def deeprtl_jobs() -> list[Job]:
    """22-29: the fine-tuning format; every variant without (``deeprtl``) and with (``deeprtl_boiler``) the
    description's opening "The module `<name>` implements" before the answer slots."""
    robust = {"robust.enabled": True, "robust.maskable": "code"}
    variants = [
        ("answer", "mean of the answer positions", {}, []),
        ("code_mean", "mean over code tokens", {"pooling": ["code_mean"]}, []),
        ("robust_masked_and_answer", "robust views: masked code + answer positions",
         {**robust, "pooling": ["answer"], "robust.pool_over": "masked_and_answer"}, ["masking"]),
        ("robust_masked_mean", "robust views: mean over the masked code positions",
         {**robust, "pooling": ["masked_mean"]}, ["masking"]),
    ]
    jobs, n = [], 22
    for name, desc, ov, needs in variants:
        for preset, tag, opening in (("deeprtl", "no_boiler", "no answer opening"),
                                     ("deeprtl_boiler", "boiler", "opening 'The module `<name>` implements'")):
            jobs.append(Job(f"{n}_deeprtl_{tag}_{name}", f"fine-tuning format ({opening}): {desc}",
                            {"prompt.preset": preset, **ov}, needs=needs))
            n += 1
    return jobs
