"""Role of every input token; pooling selects tokens by role.

    PAD            padding
    PROMPT         instruction text around the code (with ``embedding.raw_code``: only BOS)
    CODE           the Verilog being embedded
    SLOT           answer position(s): LLaDA's [MASK] slots / LLaMA's last token
    FIELD_BASE+f   answer position(s) of property field f ("Area:", "Power:", ...) when
                   embedding.answer_fields is enabled

The values 3-5 belonged to the removed reasoning and in-code comment features and are not reused.
"""
PAD, PROMPT, CODE, SLOT = -1, 0, 1, 2
FIELD_BASE = 10
