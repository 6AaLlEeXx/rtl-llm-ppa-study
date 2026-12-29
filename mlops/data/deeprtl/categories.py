"""What a DeepRTL row is: its category, its direction and the code it is about.

DeepRTL (``liuyi2000/deeprtl_finetuning_dataset``) has three parts, each in both directions, and every
row's instruction is one of exactly six sentences::

    category     direction   instruction
    functional   code2text   Generate a simple yet accurate functional description for the given Verilog code.
    functional   text2code   Based on the functional description and defined module head, complete the Verilog code.
    specs        code2text   Generate a detailed logical functional description for the given Verilog code.
    specs        text2code   Based on the given detailed logical functional description and defined module head, ...
    line_level   code2text   Generate a simple description for the given single-line Verilog code.
    line_level   text2code   Generate a single-line Verilog code based on the given description.

The registry formats a row as ``prompt = "{instruction}\\n\\n{input}"``, so the instruction is the prompt's
first paragraph. A row with any other instruction stops the run (``UnknownInstruction``): a new dataset
version must be looked at, not silently sorted into a category.

The code a row is about:

* ``functional`` / ``specs`` rows: the module. code2text rows hold it in the prompt; text2code rows hold the
  module header in the prompt and the body in the response, so prompt + response contains the whole
  ``module ... endmodule``. ``module_text`` returns it (``None`` if the row has no complete module).
* ``line_level`` rows: one line of code (the prompt's input for code2text, the response for text2code);
  ``code_line`` returns it.
"""
from __future__ import annotations

import re

CATEGORIES = ("line_level", "functional", "specs")
DIRECTIONS = ("code2text", "text2code")

INSTRUCTIONS = {
    "Generate a simple yet accurate functional description for the given Verilog code.": ("functional", "code2text"),
    "Based on the functional description and defined module head, complete the Verilog code.": ("functional", "text2code"),
    "Generate a detailed logical functional description for the given Verilog code.": ("specs", "code2text"),
    "Based on the given detailed logical functional description and defined module head, complete the Verilog code.":
        ("specs", "text2code"),
    "Generate a simple description for the given single-line Verilog code.": ("line_level", "code2text"),
    "Generate a single-line Verilog code based on the given description.": ("line_level", "text2code"),
}

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# a declaration: the name is followed by "#(", "(" or ";" (the instructions themselves say "module head, complete")
_MODULE = re.compile(r"\b(?:macro)?module\s+[A-Za-z_][\w$]*\s*[#(;].*?\bendmodule\b", re.S)


class UnknownInstruction(SystemExit):
    """A DeepRTL row whose instruction is none of the six known ones."""


def classify(prompt: str) -> tuple[str, str]:
    """``(category, direction)`` of a DeepRTL row from its prompt (``"{instruction}\\n\\n{input}"``).

    Raises:
        UnknownInstruction: the first paragraph is not one of ``INSTRUCTIONS``.
    """
    instruction = prompt.split("\n\n", 1)[0].strip()
    try:
        return INSTRUCTIONS[instruction]
    except KeyError:
        raise UnknownInstruction(
            f"[data] DeepRTL row with an unknown instruction {instruction[:120]!r}; the six known ones are listed in "
            "mlops/data/deeprtl/categories.py. A new dataset version must be checked before it is sorted into a "
            "category: add it to INSTRUCTIONS there, or set data.deeprtl = null to use every DeepRTL row without "
            "categories.") from None


def task_input(prompt: str) -> str:
    """The row's input: the prompt without its instruction paragraph."""
    parts = prompt.split("\n\n", 1)
    return parts[1] if len(parts) == 2 else ""


def module_text(prompt: str, response: str) -> str | None:
    """The first complete ``module ... endmodule`` in prompt + response (comments removed), or None.

    ``module <name>`` must be followed by ``#``, ``(`` or ``;``: DeepRTL's text2code instructions contain the
    words "module head, complete", which a plain search takes for a module declaration.
    """
    m = _MODULE.search(_COMMENT.sub(" ", prompt + "\n" + response))
    return m.group(0) if m else None


def code_line(prompt: str, response: str, direction: str) -> str:
    """The single line of code of a ``line_level`` row."""
    return (task_input(prompt) if direction == "code2text" else response).strip()
