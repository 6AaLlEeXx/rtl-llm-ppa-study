"""Model checks: verify on the real weights the assumptions the code makes about a model (``cli.py doctor --model``).

A wrong assumption about a model rarely crashes: a mis-aligned loss still goes down, a mask that is not
applied still gives vectors. So before a model is trained or embedded with, these checks run once on its
real pre-trained weights in this environment, and a *stamp* records that they passed. ``load_model`` refuses
a model without a passing stamp for exactly these weights, transformers / torch / peft versions, dtype,
quantization, [MASK] id and shift (``model.require_contract = false`` overrides it, and is then recorded in the
run's config).

Checks (each passes, fails or warns; any failure means no stamp):

tokens        [MASK] / pad / EOS / BOS ids: the mask token is one, agrees with the model config, differs from
              pad and EOS, and has a trained embedding (norm close to the typical one); the output vocabulary
              covers the tokenizer.
position      diffusion: single-token cloze on code: whether token i is predicted at position i or i-1, read
              from the raw logits; must agree with the registry ``shift`` by a clear margin. Causal: the next
              token is predicted at the previous position.
loss          the training / evaluation objective on code (after the logit re-alignment): the bound must be below
              half a uniform guess and at least 20 % of the masked tokens recovered (random or mis-aligned
              predictions are not; the ``position`` check is the sharp test of the alignment).
direction     diffusion attention sees the right context (changing a later token changes earlier outputs);
              causal attention does not.
padding       the outputs of a sequence do not change when it is right-padded next to a longer one (left
              padding is reported: the pipeline pads on the right).
accounting    the collator and the loss count exactly the response tokens as targets, never padding,
              the prompt or position 0.
adapter       LoRA attaches to every linear layer of every block, changes the output, survives save -> reload
              unchanged, and the base model is unchanged after removing it.
bos           the BOS convention: the probes' cloze loss with and without the BOS token (the tokenizer's, or
              the one it names but we do not use, as for Dream). The convention in use must not be clearly
              worse: Dream's tokenizer names <|beginoftext|> although the models were trained without it.
activations   reported only: the largest token norm at the embedding layers vs the median. Large LMs carry a few
              "massive activations" (Sun et al. 2024), usually on the first token; without a BOS (Dream family)
              that is a code token, and it dominates a mean-pooled vector (``embedding.token_norm =
              "layernorm"`` evens them out).
chat          instruct models: the chat template wraps a prompt; the end-of-turn token vs EOS is reported.
pair          the autoregressive partner tokenizes code and prompts identically and wraps them in the same
              chat text (else the comparison is not like for like).
vectors       mean-pooled hidden states of fixed inputs, stored in the stamp: ``--compare`` another stamp (e.g.
              made with transformers 4.38.2) to show that an upgrade leaves the vectors unchanged.

Stamps live in ``~/.cache/diffusionrtl/contracts/`` (``DRTL_CONTRACTS`` overrides it).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PASS, WARN, FAIL = "pass", "warn", "fail"

PROBES = [
    "module counter #(parameter W = 8) (\n    input  wire         clk,\n    input  wire         rst,\n"
    "    input  wire         en,\n    output reg  [W-1:0] q\n);\n    always @(posedge clk) begin\n"
    "        if (rst) q <= {W{1'b0}};\n        else if (en) q <= q + 1'b1;\n    end\nendmodule\n",
    "module mux4 (\n    input  wire [1:0] sel,\n    input  wire [7:0] a, b, c, d,\n    output reg  [7:0] y\n);\n"
    "    always @(*) begin\n        case (sel)\n            2'd0: y = a;\n            2'd1: y = b;\n"
    "            2'd2: y = c;\n            default: y = d;\n        endcase\n    end\nendmodule\n",
    "module fifo_ctrl (\n    input  wire clk, rst, push, pop,\n    output wire full, empty\n);\n"
    "    reg [3:0] count;\n    assign full  = (count == 4'd15);\n    assign empty = (count == 4'd0);\n"
    "    always @(posedge clk) begin\n        if (rst) count <= 4'd0;\n"
    "        else if (push && !pop && !full) count <= count + 4'd1;\n"
    "        else if (pop && !push && !empty) count <= count - 4'd1;\n    end\nendmodule\n",
    "The quick brown fox jumps over the lazy dog. A register stores one bit of state, and a counter adds one "
    "to its value on every rising edge of the clock unless it is reset.",
]
PROMPT, RESPONSE = ("Generate a simple yet accurate functional description for the given Verilog code.\n\n" + PROBES[0],
                    "The module counter is a W-bit up counter with synchronous reset and enable.")


# stamps
def stamp_dir() -> Path:
    return Path(os.environ.get("DRTL_CONTRACTS", Path.home() / ".cache" / "diffusionrtl" / "contracts"))


def contract_key(cfg: dict, spec: dict, weights_dir: str | None, mask_id, shift) -> dict:
    """What a stamp is valid for: the base weights, the libraries, the numeric setup and the model facts."""
    import peft
    import transformers
    from .weights import weights_stamp
    return {"model": spec["hf_id"], "weights": weights_stamp(weights_dir) if weights_dir else None,
            "transformers": transformers.__version__, "torch": torch.__version__.split("+")[0],
            "peft": peft.__version__, "dtype": cfg["model"]["dtype"],
            "quantization": cfg["finetune"]["quantization"], "mask_token_id": mask_id, "shift": shift,
            "family": spec["family"]}


def key_hash(key: dict) -> str:
    return hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def require_contract(cfg: dict, spec: dict, weights_dir, mask_id, shift) -> None:
    """Stop unless these base weights passed the model checks in this environment."""
    key = contract_key(cfg, spec, weights_dir, mask_id, shift)
    path = stamp_dir() / f"{key_hash(key)}.json"
    if path.exists() and json.loads(path.read_text()).get("passed"):
        return
    raise SystemExit(
        f"[model] {cfg['model']['name']} has not passed the model checks with these weights and this environment "
        f"(transformers {key['transformers']}, torch {key['torch']}, {key['dtype']}, quantization "
        f"{key['quantization']}). Run\n    python cli.py doctor --model {cfg['model']['name']}"
        + (f" --path {cfg['model']['path']}" if cfg["model"].get("path") else "")
        + "\nonce (a few minutes on the GPU); it verifies the [MASK] token, where predictions sit, the loss, the "
        "attention mask and padding, and LoRA save / reload on the real weights. To run without it, set "
        "model.require_contract=false (recorded in the run config).")


# helpers
def _ids(tok, text: str, bos: bool = True) -> list[int]:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return ([tok.bos_token_id] if bos and tok.bos_token_id is not None else []) + ids


@torch.no_grad()
def _logits(model, ids, mask=None) -> torch.Tensor:
    from .model import forward_logits
    return forward_logits(model, ids, mask).float()


def _batch(seqs: list[list[int]], pad: int, device, left: bool = False):
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    att = torch.zeros(len(seqs), T, dtype=torch.long)
    for b, s in enumerate(seqs):
        sl = slice(T - len(s), T) if left else slice(0, len(s))
        ids[b, sl], att[b, sl] = torch.tensor(s), 1
    return ids.to(device), att.to(device)


class Results:
    """Check outcomes in order: ``(name, status, detail)``."""

    def __init__(self, echo=print):
        self.rows, self.echo = [], echo

    def add(self, name: str, status: str, detail: str) -> None:
        self.rows.append({"check": name, "status": status, "detail": detail})
        mark = {"pass": "OK", "warn": "!", "fail": "FAIL"}[status]
        self.echo(f" {mark}  {name:11s} {detail}")

    @property
    def passed(self) -> bool:
        return all(r["status"] != FAIL for r in self.rows)


def _guard(res: Results, name: str):
    """Decorator-like helper: a crashing check is a failed check (with the error)."""
    class G:
        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is not None and not issubclass(et, KeyboardInterrupt):
                res.add(name, FAIL, f"{et.__name__}: {str(ev)[:200]}")
                return True
    return G()


# checks
def check_tokens(res: Results, lm) -> None:
    tok, model, mid = lm.tokenizer, lm.model, lm.mask_id
    out_dim = model.get_output_embeddings().weight.shape[0] if model.get_output_embeddings() is not None else None
    detail = (f"mask {mid} {tok.convert_ids_to_tokens(mid) if mid is not None else '-'}, pad {tok.pad_token_id}, "
              f"eos {tok.eos_token_id} {tok.eos_token!r}, bos {tok.bos_token_id}, vocab {len(tok)} / outputs {out_dim}")
    if out_dim is not None and out_dim < len(tok):
        res.add("tokens", FAIL, detail + ": the model has fewer outputs than the tokenizer has tokens")
        return
    if lm.family != "diffusion":
        res.add("tokens", PASS, detail)
        return
    if mid in (tok.pad_token_id, tok.eos_token_id):
        res.add("tokens", FAIL, detail + ": the [MASK] id is also the pad / EOS id")
        return
    emb = model.get_input_embeddings().weight.float()
    norms = emb.norm(dim=-1)
    ratio = (norms[mid] / norms[: len(tok)].median()).item()
    if not 0.05 < ratio < 20:
        res.add("tokens", FAIL, detail + f": the [MASK] embedding norm is {ratio:.3g} x the median (untrained?)")
        return
    res.add("tokens", PASS, detail + f", [MASK] embedding norm {ratio:.2f} x median")


@torch.no_grad()
def cloze_scores(lm, positions_per_probe: int = 12) -> tuple[float, float, int]:
    """Mean log-probability of a single masked token read at position i and at i-1 (raw logits)."""
    from .dream import raw_outputs
    tok, model, device = lm.tokenizer, lm.model, lm.device
    at_i, at_prev, n = 0.0, 0.0, 0
    with raw_outputs(model):
        for text in PROBES:
            ids = _ids(tok, text)
            L = len(ids)
            for p in torch.linspace(3, L - 3, positions_per_probe).long().unique().tolist():
                x = torch.tensor([ids], device=device)
                if lm.family == "diffusion":
                    x[0, p] = lm.mask_id
                lp = F.log_softmax(_logits(model, x)[0], -1)
                at_i += lp[p, ids[p]].item()
                at_prev += lp[p - 1, ids[p]].item()
                n += 1
    return at_i / n, at_prev / n, n


@torch.no_grad()
def mean_logp(lm, with_bos: int | None, positions_per_probe: int = 12) -> float:
    """Mean log-probability of single held-out tokens in the probes (cloze for diffusion, next token for causal,
    at the model's re-aligned positions), each probe prefixed with ``with_bos`` (a token id) or nothing."""
    tok, model, device = lm.tokenizer, lm.model, lm.device
    total, n = 0.0, 0
    for text in PROBES:
        body = tok(text, add_special_tokens=False)["input_ids"]
        ids = ([with_bos] if with_bos is not None else []) + body
        off = len(ids) - len(body)
        for p in torch.linspace(3, len(body) - 3, positions_per_probe).long().unique().tolist():
            q = p + off                                        # the same token in both variants
            x = torch.tensor([ids], device=device)
            if lm.family == "diffusion":
                x[0, q] = lm.mask_id
                lp = F.log_softmax(_logits(model, x)[0, q], -1)
            else:
                lp = F.log_softmax(_logits(model, x)[0, q - 1], -1)
            total += lp[ids[q]].item()
            n += 1
    return total / n


def check_bos(res: Results, lm) -> None:
    tok = lm.tokenizer
    used, unused = tok.bos_token_id, getattr(tok, "unused_bos_id", None)
    if used is None and unused is None:
        res.add("bos", PASS, "the tokenizer has no BOS token")
        return
    other = unused if used is None else None
    mine, alt = mean_logp(lm, used), mean_logp(lm, other)
    name = tok.convert_ids_to_tokens(used if used is not None else unused)
    how = f"with {name}" if used is not None else f"without {name} (the tokenizer names it; not used)"
    detail = f"mean log p {mine:.3f} {how}, {alt:.3f} the other way"
    if alt > mine + 0.25:
        res.add("bos", FAIL, detail + ": the model does clearly better with the other BOS convention; check the "
                "registry's \"bos\" entry for this model")
    elif alt > mine + 0.05:
        res.add("bos", WARN, detail + ": slightly better the other way")
    else:
        res.add("bos", PASS, detail)


@torch.no_grad()
def check_activations(res: Results, lm, layers) -> None:
    from embedding.core.reading.hidden import capture_hidden, resolve_layers

    from .model import find_blocks
    idx = resolve_layers(list(layers), len(find_blocks(lm.model)[1]))
    worst = (0.0, None, None)
    for text in PROBES[:3]:
        ids = torch.tensor([_ids(lm.tokenizer, text)], device=lm.device)
        h = capture_hidden(lm.model, ids, torch.ones_like(ids), idx)
        for layer in idx:
            norms = h[layer][0].float().norm(dim=-1)
            r, pos = (norms.max() / norms.median()).item(), int(norms.argmax())
            if r > worst[0]:
                worst = (r, layer, f"{pos}:{lm.tokenizer.convert_ids_to_tokens(int(ids[0, pos]))!r}")
    r, layer, where = worst
    detail = f"largest token norm {r:.0f} x the median (layer {layer}, token {where})"
    if r > 50:
        res.add("activations", WARN, detail + ": a few tokens dominate mean pooling; consider "
                "embedding.token_norm=\"layernorm\" (report only)")
    else:
        res.add("activations", PASS, detail)


def check_position(res: Results, lm, expected_shift: int) -> int | None:
    a, b, n = cloze_scores(lm)
    if lm.family != "diffusion":
        ok = b > a + 1.0
        res.add("position", PASS if ok else FAIL,
                f"next token from the previous position: mean log p {b:.2f} vs {a:.2f} at the token itself ({n} probes)")
        return None
    measured = 0 if a > b else 1
    margin = abs(a - b)
    detail = f"mean log p of a masked token: {a:.2f} at its own position, {b:.2f} one before ({n} probes)"
    if margin < 1.0:
        res.add("position", FAIL, detail + ": no clear prediction position (margin < 1 nat)")
        return None
    if measured != expected_shift:
        res.add("position", FAIL, detail + f": predicts at shift {measured}, but the code assumes {expected_shift}")
        return measured
    res.add("position", PASS, detail + f" -> shift {measured}, as assumed")
    return measured


@torch.no_grad()
def check_loss(res: Results, lm, objective) -> None:
    from mlops.data.batching import Collator
    tok = lm.tokenizer
    rows = [{"input_ids": _ids(tok, t) + [tok.eos_token_id], "prompt_len": 1} for t in PROBES[:3]]
    batch = Collator(tok, "full", "attention_mask")(rows)
    batch = {k: v.to(lm.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    ocfg = {"eps": 1e-3, "masking": "exact", "t_sampling": "stratified", "eval_masks": "complementary"}
    m = objective.evaluate(lm.model, [batch], ocfg, lm.mask_id, 8, seed=0)
    nll = m.get("nll_bound", m.get("nll"))
    uniform = math.log(len(tok))
    detail = f"per-token loss {nll:.2f} nats (uniform guess {uniform:.1f}), accuracy {m['acc']:.2f}"
    if nll > 0.5 * uniform or m["acc"] < 0.2:
        res.add("loss", FAIL, detail + ": the model does not recover the targets - the loss is mis-aligned "
                "(wrong shift / mask id) or the weights are not a trained model")
        return
    res.add("loss", PASS, detail)


@torch.no_grad()
def check_direction(res: Results, lm) -> None:
    tok, model = lm.tokenizer, lm.model
    ids = _ids(tok, PROBES[1])[:40]
    other = next(t for t in ids[1:] + list(range(10, 1000)) if t != ids[-1] and t != lm.mask_id)
    x = torch.tensor([ids, ids[:-1] + [other]], device=lm.device)        # differ only in the last token
    lg = _logits(model, x)
    change = ((lg[0, :10] - lg[1, :10]).abs().max() / lg[0, :10].abs().max()).item()
    if lm.family == "diffusion":
        ok = change > 1e-4
        res.add("direction", PASS if ok else FAIL, f"early outputs change by {change:.2e} when the last token changes"
                + ("" if ok else ": the model attends causally, not bidirectionally"))
    else:
        ok = change < 1e-3
        res.add("direction", PASS if ok else FAIL, f"early outputs change by {change:.2e} when the last token changes"
                + ("" if ok else ": a causal model sees later tokens"))


@torch.no_grad()
def check_padding(res: Results, lm) -> None:
    tok, model = lm.tokenizer, lm.model
    a, b = _ids(tok, PROBES[1])[:30], _ids(tok, PROBES[2])[:60]
    if lm.family == "diffusion":
        a = a[:-3] + [lm.mask_id] * 3                         # with [MASK] tokens, as in training and embedding
    alone = _logits(model, torch.tensor([a], device=lm.device))[0]
    scale = alone.abs().max().item()
    out = {}
    for left in (False, True):
        ids, att = _batch([a, b], tok.pad_token_id, lm.device, left=left)
        lg = _logits(model, ids, att)[0]
        real = lg[-len(a):] if left else lg[: len(a)]
        # from the second token on: a shift-1 model's first logits are a copy of the position before it
        out["left" if left else "right"] = ((real[1:] - alone[1:]).abs().max() / scale).item()
    ok = out["right"] < 2e-2
    res.add("padding", PASS if ok else FAIL, f"relative change with right padding {out['right']:.1e}, left {out['left']:.1e}"
            + ("" if ok else ": the outputs depend on the padding - the attention mask is not applied"))
    if ok and out["left"] >= 2e-2:
        res.add("padding", WARN, "left padding changes the outputs (positions are not counted over real tokens); "
                "the pipeline pads on the right")


def check_accounting(res: Results, lm, objective) -> None:
    from mlops.data.batching import Collator
    tok = lm.tokenizer
    p, r = _ids(tok, "Describe:\n" + PROBES[1][:60]), tok(RESPONSE, add_special_tokens=False)["input_ids"]
    rows = [{"input_ids": p + r + [tok.eos_token_id], "prompt_len": len(p)},
            {"input_ids": (p + r)[:20], "prompt_len": 10}]
    b = Collator(tok, "response", "attention_mask")(rows)
    m = b["maskable"]
    want = [len(r) + 1, 10]
    ok = [int(m[0].sum()), int(m[1].sum())] == want and not m[:, 0].any() and not (m & (b["attention_mask"] == 0)).any()
    batch = {k: v.to(lm.device) if torch.is_tensor(v) else v for k, v in b.items()}
    ocfg = {"eps": 1e-3, "masking": "exact", "t_sampling": "stratified", "complementary_masks": True}
    _, stats = objective.compute_loss(lm.model, batch, ocfg, lm.mask_id) if lm.family == "diffusion" else \
        objective.compute_loss(lm.model, batch, ocfg)
    ok = ok and stats["tokens"] == sum(want) and stats["loss_tokens"] == sum(want)
    res.add("accounting", PASS if ok else FAIL, f"targets per row {[int(x) for x in m.sum(1)]} (response + EOS: {want}), "
            f"loss tokens {stats['loss_tokens']}")


def check_adapter(res: Results, lm, tmp: Path) -> None:
    """LoRA attach / effect / save / reload / removal on the loaded base model (changes it: run last)."""
    from peft import LoraConfig, PeftModel, get_peft_model

    from .model import find_blocks, lora_target_regex
    model = lm.model
    ids = torch.tensor([_ids(lm.tokenizer, PROBES[0])[:48]], device=lm.device)
    base = _logits(model, ids)
    n_blocks = len(find_blocks(model)[1])
    regex = lora_target_regex(model)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=regex, lora_dropout=0.0))
    names = [n for n, _ in peft_model.named_modules() if n.endswith("lora_A")]
    g = torch.Generator().manual_seed(0)
    for n, prm in peft_model.named_parameters():
        if "lora_B" in n:
            prm.data = (torch.randn(prm.shape, generator=g) * 0.05).to(prm.dtype).to(prm.device)
    peft_model.eval()
    with_adapter = _logits(peft_model, ids)
    effect = ((with_adapter - base).abs().max() / base.abs().max()).item()
    peft_model.save_pretrained(str(tmp))
    restored_base = peft_model.unload()
    back = ((_logits(restored_base, ids) - base).abs().max() / base.abs().max()).item()
    reloaded = PeftModel.from_pretrained(restored_base, str(tmp)).eval()
    again = ((_logits(reloaded, ids) - with_adapter).abs().max() / with_adapter.abs().max()).item()
    per_block = len(names) / n_blocks
    ok = len(names) > 0 and len(names) % n_blocks == 0 and effect > 1e-3 and back < 1e-3 and again < 1e-3
    res.add("adapter", PASS if ok else FAIL, f"LoRA on {len(names)} layers ({per_block:g} per block x {n_blocks}); "
            f"effect {effect:.1e}; base after removal {back:.1e}; reloaded vs saved {again:.1e}")


def check_chat(res: Results, lm) -> None:
    from mlops.data.prompts import resolve_style, wrap
    tok = lm.tokenizer
    if not lm.instruct:
        res.add("chat", PASS, "base model: Alpaca-style prompts (no chat template needed)")
        return
    style = resolve_style("auto", True, tok)
    head, tail, _ = wrap(style, tok)
    from mlops.data.prompts import template_turn_end
    turn_end = template_turn_end(tok)
    end_id = getattr(tok, "response_end_id", None)
    end = tok.convert_ids_to_tokens(end_id) if end_id is not None else tok.eos_token
    fill_id = getattr(tok, "response_fill_id", None)
    fill = tok.convert_ids_to_tokens(fill_id) if fill_id is not None else tok.eos_token
    detail = (f"style {style}; user text wrapped as {head[-40:]!r} ... {tail[:40]!r}; end of turn {turn_end!r}; "
              f"responses end with {end!r} (EOS {tok.eos_token!r}), fill {fill!r}")
    if turn_end is not None and turn_end != end:
        res.add("chat", WARN, detail + ": responses are trained to end with EOS, not the end-of-turn token. Right "
                "for the Dream / Dream-Coder SFT (response + EOS); for a model tuned with its template, set end_token "
                "in the registry")
    else:
        res.add("chat", PASS, detail)


def check_pair(res: Results, lm, partner_name: str, cfg: dict | None = None) -> None:
    from mlops.data.prompts import resolve_style, wrap

    from .model import load_tokenizer, tokenizer_of
    from .registry import resolve_model
    spec = resolve_model(partner_name)
    # the partner's local copy (baseline.path) when the config names one
    other = tokenizer_of(cfg, partner_name) if cfg is not None else load_tokenizer(spec["hf_id"], spec)
    tok = lm.tokenizer
    texts = PROBES + [PROMPT, RESPONSE]
    same = all(tok(t, add_special_tokens=False)["input_ids"] == other(t, add_special_tokens=False)["input_ids"] for t in texts)
    style_a, style_b = resolve_style("auto", lm.instruct, tok), resolve_style("auto", spec["instruct"], other)
    wa, wb = wrap(style_a, tok)[:2], wrap(style_b, other)[:2]
    if not same:
        res.add("pair", WARN, f"{partner_name} tokenizes the probe texts differently: the two models see different "
                "token sequences (fine for different families, worth stating in a paper)")
    if wa != wb:
        res.add("pair", WARN, f"{partner_name} wraps prompts differently ({style_a}: {wa[0][-50:]!r} vs {style_b}: "
                f"{wb[0][-50:]!r}); set the same prompt_style or system prompt for a like-for-like comparison")
    if same and wa == wb:
        res.add("pair", PASS, f"{partner_name}: identical tokens and prompt wrapping")


@torch.no_grad()
def probe_vectors(lm, layers=(0.5, 1.0)) -> dict:
    """Mean-pooled hidden states of the probes at a few depths (for ``--compare``)."""
    from embedding.core.reading.hidden import capture_hidden, resolve_layers

    from .model import find_blocks
    n = len(find_blocks(lm.model)[1])
    idx = resolve_layers(list(layers), n)
    out = {}
    for k, text in enumerate(PROBES):
        ids = torch.tensor([_ids(lm.tokenizer, text)], device=lm.device)
        h = capture_hidden(lm.model, ids, torch.ones_like(ids), idx)
        for layer in idx:
            out[f"probe{k}_layer{layer}"] = [round(v, 5) for v in h[layer][0].float().mean(0).tolist()]
    return out


def compare_vectors(res: Results, mine: dict, other_path: Path) -> None:
    other = json.loads(Path(other_path).read_text())
    theirs = other.get("vectors", {})
    common = sorted(set(mine) & set(theirs))
    if not common:
        res.add("vectors", FAIL, f"{other_path} has no comparable vectors")
        return
    cos = [F.cosine_similarity(torch.tensor(mine[k]), torch.tensor(theirs[k]), dim=0).item() for k in common]
    worst = min(cos)
    ok = worst > 0.999
    res.add("vectors", PASS if ok else FAIL, f"vs {other_path.name} ({other.get('key', {}).get('transformers')}): "
            f"lowest cosine {worst:.5f} over {len(common)} vectors" + ("" if ok else ": the vectors changed"))


# run
def run_checks(cfg: dict, compare: str | None = None, echo=print) -> tuple[bool, Path | None, list]:
    """Load the base model (no adapter, no stamp needed), run every check, write the stamp if all pass.

    Returns ``(passed, stamp path or None, results)``.
    """
    import tempfile

    from .model import load_model
    from .registry import family_package, resolve_model
    t0 = time.time()
    spec = resolve_model(cfg["model"]["name"])
    lm = load_model(cfg, training=False, checkpoint_dir=None, verify=False)
    if not hasattr(lm, "shift"):
        raise RuntimeError("load_model returned no shift")
    expected = spec.get("shift") if spec.get("shift") is not None else lm.shift
    objective = family_package(lm.family).objective
    res = Results(echo)
    echo(f"model checks: {cfg['model']['name']} ({lm.family}, shift {lm.shift}, mask {lm.mask_id}) on {lm.device}")
    with _guard(res, "tokens"):
        check_tokens(res, lm)
    with _guard(res, "position"):
        check_position(res, lm, expected)
    with _guard(res, "loss"):
        check_loss(res, lm, objective)
    with _guard(res, "direction"):
        check_direction(res, lm)
    with _guard(res, "padding"):
        check_padding(res, lm)
    with _guard(res, "accounting"):
        check_accounting(res, lm, objective)
    with _guard(res, "bos"):
        check_bos(res, lm)
    with _guard(res, "activations"):
        check_activations(res, lm, cfg.get("embedding", {}).get("layers") or [0.75])
    with _guard(res, "chat"):
        check_chat(res, lm)
    if spec.get("baseline"):
        with _guard(res, "pair"):
            check_pair(res, lm, spec["baseline"], cfg)
    vectors = {}
    with _guard(res, "vectors"):
        vectors = probe_vectors(lm)
        if compare:
            compare_vectors(res, vectors, Path(compare))
    with _guard(res, "adapter"), tempfile.TemporaryDirectory() as tmp:
        check_adapter(res, lm, Path(tmp))
    key = contract_key(cfg, spec, lm.weights_dir, lm.mask_id, lm.shift)
    record = {"passed": res.passed, "key": key, "checks": res.rows, "vectors": vectors,
              "seconds": round(time.time() - t0, 1), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = None
    if res.passed:
        path = stamp_dir() / f"{key_hash(key)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1))
    return res.passed, path, res.rows
