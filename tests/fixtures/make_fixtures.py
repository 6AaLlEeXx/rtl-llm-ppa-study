"""Build the committed test fixtures (run once; the outputs are in git, so tests never download).

    python tests/fixtures/make_fixtures.py

Writes, next to this file:

* ``toy/diffusion`` and ``toy/causal``: a byte-level BPE tokenizer trained on the fixture designs plus
  tiny randomly initialised LLaMA-architecture models (4 blocks, 32 dims). The "diffusion" one has
  a ``<|mdm_mask|>`` token and a chat template; it stands in for LLaDA (the pipeline code does not
  care that the attention is causal), the "causal" one for LLaMA / RTLCoder.
* ``data.jsonl``: DeepRTL-format rows made from the designs' modules, with exact duplicates,
  testbenches and standard cells (to test the filters).
* ``circuitnet/``: a CircuitNet 3.0-shaped folder (RTL + feature.json + power) with 5 designs, two of
  them copies of the same code.

Rerunning gives other random weights, so the golden vectors must be regenerated afterwards
(``python -m pytest tests --update-golden``, see tests/README.md).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
CHAT = ("{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
        "{{ m['content'] }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}"
        "<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
SPECIALS = ["<|startoftext|>", "<|endoftext|>", "<|mdm_mask|>", "<|pad|>", "<|start_header_id|>",
            "<|end_header_id|>", "<|eot_id|>"]


def verilog_texts() -> list[str]:
    return [p.read_text() for p in sorted((HERE / "designs").rglob("*.v"))]


def build_models(texts: list[str]) -> None:
    prose = ["Describe the function, area, power and timing of this Verilog design in one word.",
             "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
             "### Instruction: ### Response: Answer: Function: Area: Power: Timing: Congestion: Interfaces: Storage:"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts * 3 + prose * 3, trainers.BpeTrainer(
        vocab_size=700, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    for name, chat in (("diffusion", CHAT), ("causal", None)):
        out = HERE / "toy" / name
        out.mkdir(parents=True, exist_ok=True)
        ft = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<|startoftext|>", eos_token="<|endoftext|>",
                                     pad_token="<|pad|>", **({"mask_token": "<|mdm_mask|>"} if chat else {}))
        if chat:
            ft.chat_template = chat
        ft.save_pretrained(out)
        torch.manual_seed(0 if chat else 1)
        cfg = LlamaConfig(vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
                          bos_token_id=0, eos_token_id=1, pad_token_id=3)
        LlamaForCausalLM(cfg).save_pretrained(out, safe_serialization=True)


def build_data(texts: list[str]) -> None:
    rng = random.Random(0)
    mods = [m for t in texts for m in re.findall(r"module\s+\w+.*?endmodule", t, re.S)]
    mods = sorted(set(mods))
    rows = []
    for i in range(60):                                       # renamed variants: distinct rows
        m = mods[i % len(mods)]
        name = re.match(r"module\s+(\w+)", m).group(1)
        m = m.replace(name, f"{name}_v{i}", 1)
        desc = f"The module {name}_v{i} implements {name.replace('_', ' ')} logic."
        if rng.random() < 0.5:
            rows.append({"instruction": "Generate a functional description for the given Verilog code.", "input": m, "output": desc})
        else:
            head, body = m.split(";", 1)
            rows.append({"instruction": "Complete the Verilog code from its description and module head.",
                         "input": f"Description: {desc} Verilog code: {head};", "output": body})
    rows += rows[:6]                                          # exact duplicates
    rows += [{"instruction": "Generate a description.", "input": "module tb(); reg a; initial begin a = 0; #10 $finish; end endmodule",
              "output": "A testbench."}] * 3
    rows += [{"instruction": "Generate a description.", "input": f"module sky130_fd_sc_hd__and{i} (X, A, B); output X; input A, B; endmodule",
              "output": f"An AND cell {i}."} for i in range(4)]
    with open(HERE / "data.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def build_circuitnet(texts: list[str]) -> None:
    root = HERE / "circuitnet"
    designs = [("101", "counter", texts_by("counter.v")), ("102", "fifo", texts_by("fifo.v")),
               ("103", "uart_tx", texts_by("uart_tx.v")), ("104", "mac", texts_by("mac.v")),
               ("205", "counter", texts_by("counter.v"))]       # 205 = a copy of 101's code
    for k, (i, top, rtl) in enumerate(designs):
        rtl_dir = root / ("dataset_augment/RTL" if k % 2 else "dataset/RTL")
        rtl_dir.mkdir(parents=True, exist_ok=True)
        (rtl_dir / f"{i}.{top}.clk.v").write_text(rtl)
        final = root / "dataset/Final" / f"{i}_{top}"
        final.mkdir(parents=True, exist_ok=True)
        cells = {f"r{j}": {"cellName": "DFFHQX1", "slack": f"{-0.1 * (k + j):.3f}", "AT": f"{1.0 + 0.2 * j:.2f}"} for j in range(3)}
        cells.update({f"c{j}": {"cellName": "INVX1"} for j in range(5 + k)})
        cells["r3"] = {"cellName": "DFFHQX1", "slack": "N/A"}
        (final / "feature.json").write_text(json.dumps(cells))
        (final / "power_summary.txt").write_text(f"Total Power:   {1.5 + 0.25 * k:.8f}\n")


def texts_by(file_name: str) -> str:
    return next(p.read_text() for p in (HERE / "designs").rglob(file_name))


if __name__ == "__main__":
    texts = verilog_texts()
    build_models(texts)
    build_data(texts)
    build_circuitnet(texts)
    print("fixtures written to", HERE)
