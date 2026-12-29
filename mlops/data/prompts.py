"""Prompt formats, shared by training data and embeddings, and by LLaDA and the LLaMA baseline.

Every input is "a user message, then the start of the model's answer". How the
user message is wrapped depends on ``style``:

    alpaca   Below is an instruction that describes a task. ...
             ### Instruction:
             <user message>

             ### Response:
             <answer>
    chat     the model's own chat template (instruct models)
    plain    <user message>\n\n<answer>

``style = "auto"`` picks ``chat`` for instruct models and ``alpaca`` for base
models. Base LLMs saw the Alpaca format countless times during pre-training,
so it gives them a clear "this is the task / this is the answer" structure;
instruct models were tuned on their chat template and work best with it.

Embedding prompts have three parts, ``head`` + code + ``tail`` for the user
message and ``answer`` to open the response; named presets live in
``EMBED_PRESETS`` (``deeprtl`` / ``deeprtl_boiler`` reproduce the fine-tuning format).
"""
from __future__ import annotations

ALPACA_HEAD = ("Below is an instruction that describes a task. Write a response that "
               "appropriately completes the request.\n\n### Instruction:\n")
ALPACA_TAIL = "\n\n### Response:\n"

# The instruction of DeepRTL's code -> functional description rows (our fine-tuning data).
DEEPRTL_INSTRUCTION = "Generate a simple yet accurate functional description for the given Verilog code."

# Named embedding prompts. Selected with embedding.prompt.preset; head / tail / answer can be
# overridden in the config (e.g. embedding.prompt.answer). ``fence`` (default true) wraps the code in a
# ```verilog block; ``false`` puts it after the head and a blank line, as in the training data.
EMBED_PRESETS = {
    # Physical-design view (default): function + PPA + congestion.
    "ppa": {
        "head": "You are an expert VLSI physical-design engineer who can estimate implementation "
                "results directly from RTL. Study this Verilog design:",
        "tail": "From the RTL above, infer what the design functionally does and predict its "
                "post-implementation characteristics: area, power, critical-path timing, routing "
                "congestion and resource usage. Be as accurate as possible.",
        "answer": "Predicted post-implementation characteristics of this design:",
    },
    # Functional view: what the hardware does and how it is built.
    "function": {
        "head": "You are an expert digital hardware designer. Study this Verilog design:",
        "tail": "From the RTL above, describe precisely what the design does: its function, its "
                "interfaces, its architecture (pipelines, state machines, memories) and its main "
                "datapath operations.",
        "answer": "Functional summary of this design:",
    },
    # PromptEOL-style compression prompt (Jiang et al., 2023): ask for a single word so
    # the whole meaning must be packed into the next position(s).
    "one_word": {
        "head": "This Verilog design:",
        "tail": "Describe its function and its implementation profile (area, power, timing, "
                "congestion) in one word.",
        "answer": "In one word:",
    },
    # Control: a request about the same design that has nothing to do with its function or implementation.
    # If its vectors predict PPA as well as ``ppa`` / ``function``, the prompt's wording does not matter.
    "poem": {"head": "Write an inspiring poem about this module:", "tail": "", "answer": ""},
    # No instructions at all - just the code (ablation).
    "code_only": {"head": "", "tail": "", "answer": ""},
    # The fine-tuning format (DeepRTL code -> description rows): the instruction, a blank line and the
    # code, unfenced, exactly as in training; the answer would be the functional description.
    "deeprtl": {"head": DEEPRTL_INSTRUCTION, "tail": "", "answer": "", "fence": False},
    # The same, with the description's usual opening as the answer opening, so the answer slots fall on
    # the content words; {module} is the chunk's module name (embedding/core/input/layout.py).
    "deeprtl_boiler": {"head": DEEPRTL_INSTRUCTION, "tail": "", "answer": "The module `{module}` implements",
                       "fence": False},
}

# Placeholder for the user message when splitting a chat template; see chat_wrapper.
_PLACEHOLDER = "USER"


def chat_wrapper(tokenizer) -> tuple[str, str]:
    """Split the model's chat template into the text before / after the user message.

    Chat templates are Jinja programs; the only portable way to learn what they
    put around a message is to render one. We render a single-turn conversation
    whose user message is a placeholder and cut the result at the placeholder:

        "<BOS><|start_header_id|>user<|end_header_id|>\\n\\n" + PLACEHOLDER + "<|eot_id|>...assistant...\\n\\n"
         \\_____________________ head ___________________/                  \\__________ tail _________/

    so ``head + message + tail`` is exactly what the template would produce
    for ``message``, ending where the assistant's answer begins. The
    placeholder is wrapped in U+E000, a Unicode *private-use* character that
    never occurs in real text or in a template, so the split is unambiguous.
    (The "squares" you may see around USER are how editors draw U+E000.)
    """
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": _PLACEHOLDER}],
                                             add_generation_prompt=True, tokenize=False)
    head, tail = rendered.split(_PLACEHOLDER)
    return head, tail


def template_turn_end(tokenizer) -> str | None:
    """The first token the chat template puts right after an assistant message (None without a template).

    Example: ChatML (Qwen, DiffuCoder) renders ``...<|im_start|>assistant\nANSWER<|im_end|>\n`` -> ``<|im_end|>``.
    """
    if not getattr(tokenizer, "chat_template", None):
        return None
    text = tokenizer.apply_chat_template([{"role": "user", "content": "U"}, {"role": "assistant", "content": "ANSWER"}],
                                         tokenize=False)
    after = tokenizer(text.split("ANSWER", 1)[1], add_special_tokens=False)["input_ids"][:1]
    return tokenizer.convert_ids_to_tokens(after[0]) if after else None


def resolve_style(style: str, instruct: bool, tokenizer) -> str:
    """Turn the configured prompt style into a concrete one.

    Args:
        style: ``prompt_style`` from the config: "auto", "alpaca", "chat" or "plain".
        instruct: whether the model is chat-tuned.
        tokenizer: used to check that a chat template exists.

    Returns:
        "chat" for instruct models with a chat template and "alpaca" otherwise
        when ``style`` is "auto"; the style itself otherwise.

    Raises:
        ValueError: for an unknown style.

    Used by: the data pipeline (training text) and the embedder (embedding prompts).
    """
    if style == "auto":
        return "chat" if instruct and getattr(tokenizer, "chat_template", None) else "alpaca"
    if style not in ("alpaca", "chat", "plain"):
        raise ValueError(f"Unknown prompt style {style!r} (auto | alpaca | chat | plain)")
    return style


def wrap(style: str, tokenizer) -> tuple[str, str, bool]:
    """Text that goes around a user message in the given prompt style.

    Args:
        style: "alpaca", "chat" or "plain" (already resolved).
        tokenizer: needed for "chat" (see ``chat_wrapper``).

    Returns:
        ``(head, tail, add_bos)`` such that ``head + user_message + tail`` ends
        exactly where the model's answer begins. ``add_bos`` is False for "chat"
        because chat templates insert their own BOS token.

    Example (alpaca):
        head = "Below is an instruction ... ### Instruction:" + a newline,
        tail = two newlines + "### Response:" + a newline, add_bos = True.
    """
    if style == "chat":
        head, tail = chat_wrapper(tokenizer)
        return head, tail, False
    if style == "alpaca":
        return ALPACA_HEAD, ALPACA_TAIL, True
    return "", "\n\n", True


def embed_prompt(pcfg: dict) -> dict:
    """The embedding prompt: a preset with optional per-field overrides.

    Args:
        pcfg: ``embedding.prompt`` from the config: ``preset`` (a key of
            ``EMBED_PRESETS``) and optional ``head`` / ``tail`` / ``answer``
            strings that replace the preset's.

    Returns:
        Dict with ``head`` (text before the code), ``tail`` (text after it),
        ``answer`` (the opening of the model's answer) and ``fence`` (code in a
        ```verilog block or not).
    """
    out = {"fence": True, **EMBED_PRESETS[pcfg.get("preset", "ppa")]}
    out.update({k: pcfg[k] for k in ("head", "tail", "answer") if pcfg.get(k) is not None})
    return out


def code_block(code_marker: str) -> str:
    """Format code as a fenced Verilog block inside the user message.

    Args:
        code_marker: the code, or a placeholder the caller later splits on.

    Returns:
        The code between a "```verilog" line and a closing "```" line.
    """
    return f"```verilog\n{code_marker}\n```"
