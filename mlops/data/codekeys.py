"""What code every training row is about, so rows of the same (or nearly the same) code can be kept together.

Each row gets a *group key* and, where it has one, its code:

    m:<hash>   a row with code: the hash of the code without comments and whitespace, so both directions and
               both description types of one module share the key
    l:<line>   a DeepRTL ``line_level`` row: its line of code, comments removed and whitespace collapsed
    r:<hash>   a row without code: the row itself

The code of a row (``row_code``):

* DeepRTL ``functional`` / ``specs`` rows - read from where the dataset puts it, not searched for:
  code2text: the prompt's input; text2code: the module header after the last ``"Verilog code:\n"`` of the
  prompt, then the response. Both give the same text up to whitespace. (Searching for ``module ... endmodule``
  misses ~2 % of the rows: escaped or ``$`` names, a ``module header`` placeholder, code cut before ``endmodule``.)
  A text2code prompt without the marker stops the run: the format assumption no longer holds.
* any other row: prompt + response from its first module declaration on (None when there is none).

``prompt_code_span`` gives where that code sits in the prompt (characters), for ``objective.loss_scope =
"code&response"``: code2text - the input after the instruction; text2code - the module header after the
marker; any other row - from its first module declaration to its last ``endmodule`` in the prompt.

``code_units`` gives what the similarity search compares: the tokens of every ``module ... endmodule`` in the
code, or of the whole code when it has no complete module (embedding/rtl/similarity.py: identifiers, numbers
and single characters; comments and whitespace ignored). ``module_lines`` gives the normalised lines of the
code, which line rows are matched against.
"""
from __future__ import annotations

import re

from embedding.rtl.similarity import code_tokens, modules

from .deeprtl.categories import _COMMENT, _MODULE, CATEGORIES, code_line, task_input
from .textrules import normalized_key

CODE_MARKER = "Verilog code:\n"          # DeepRTL text2code prompts: the module header follows the last one


class RowFormatError(SystemExit):
    """A DeepRTL row that does not have the format the code is read from."""


def normalize_line(line: str) -> str:
    """A line of code without comments, with runs of whitespace collapsed to one space."""
    return " ".join(_COMMENT.sub(" ", line).split())


def row_code(prompt: str, response: str, category: str, direction: str) -> str | None:
    """The code a row is about (see the module docstring); None for line rows and rows without code."""
    if category == "line_level":
        return None
    if category in CATEGORIES:                               # DeepRTL functional / specs
        if direction == "code2text":
            code = task_input(prompt)
        else:
            at = prompt.rfind(CODE_MARKER)
            if at < 0:
                raise RowFormatError(
                    f"[data] DeepRTL text2code row without {CODE_MARKER!r} before the module header: "
                    f"{prompt[:160]!r}... The module a row is about is read after this marker "
                    "(mlops/data/codekeys.py); the dataset format has changed and must be checked.")
            code = prompt[at + len(CODE_MARKER):] + "\n" + response
        return code if code.strip() else None
    text = _COMMENT.sub(" ", prompt + "\n" + response)
    m = _MODULE.search(text)
    return text[m.start():] if m else None


_DECLARATION = re.compile(r"\b(?:macro)?module\s+[A-Za-z_][\w$]*\s*[#(;]")
_ENDMODULE = re.compile(r"\bendmodule\b")


def prompt_code_span(prompt: str, response: str, category: str, direction: str) -> tuple[int, int] | None:
    """``(start, end)`` character offsets of the module code in ``prompt``, or None when the prompt has none.

    Read like ``row_code``: DeepRTL rows by position (code2text: the input after the instruction paragraph;
    text2code: the module header after the last ``"Verilog code:\n"``), other rows from their first module
    declaration to their last ``endmodule`` (or the prompt's end), comments not counted as code. ``line_level``
    rows have a single line, not module code: None.
    """
    if category == "line_level":
        return None
    if category in CATEGORIES:
        if direction == "code2text":
            at = prompt.find("\n\n")
            start = at + 2 if at >= 0 else len(prompt)
        else:
            at = prompt.rfind(CODE_MARKER)
            if at < 0:
                raise RowFormatError(
                    f"[data] DeepRTL text2code row without {CODE_MARKER!r} before the module header: "
                    f"{prompt[:160]!r}... (mlops/data/codekeys.py); the dataset format has changed and must be checked.")
            start = at + len(CODE_MARKER)
        return (start, len(prompt)) if prompt[start:].strip() else None
    blank = _COMMENT.sub(lambda m: " " * len(m.group(0)), prompt)        # same offsets, comments blanked
    m = _DECLARATION.search(blank)
    if m is None:
        return None
    ends = [e.end() for e in _ENDMODULE.finditer(blank, m.start())]
    return m.start(), (ends[-1] if ends else len(prompt))


def row_key(prompt: str, response: str, category: str, direction: str) -> tuple[str, str | None]:
    """``(group key, code or None)`` of one row (see the module docstring)."""
    if category == "line_level":
        return "l:" + normalize_line(code_line(prompt, response, direction)), None
    code = row_code(prompt, response, category, direction)
    if code is None:
        return "r:" + normalized_key(prompt + "\x00" + response), None
    if category in CATEGORIES:
        return "m:" + normalized_key(code), code
    return "m:" + normalized_key(_MODULE.search(code).group(0)), code      # other sources: the first module


def code_units(code: str) -> list[list[str]]:
    """Token lists the similarity search compares: every module of the code, or the whole code if it has none."""
    found = [toks for _, toks in modules(code, 0)]
    return found or [code_tokens(code)]


def module_lines(code: str) -> set[str]:
    """The non-empty normalised lines of a code text."""
    return {n for n in (normalize_line(x) for x in code.split("\n")) if n}
