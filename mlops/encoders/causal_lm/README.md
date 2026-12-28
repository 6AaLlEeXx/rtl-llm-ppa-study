# mlops/encoders/causal_lm/ — causal language models (LLaMA-3 baseline, RTLCoder)

Autoregressive models behind the same interface: the LLaMA-3 baseline, which runs **the same
experiment** as LLaDA from the same config file, and inference-only models such as RTLCoder
(`model.name=rtlcoder`), which are only embedded.
This folder holds only what is specific to causal language models, behind the same interface as
`mlops/encoders/diffusion_rtl/`.

| file | contents |
|---|---|
| `objective.py` | `compute_loss` (next-token CE on the same target tokens), `evaluate` (exact `nll`, `ppl`, `acc`), `PRIMARY_METRIC = "nll"` |
| `readout.py` | last-token answer position |

## Features

- **Automatic partner model** (`baseline.model: "auto"`): LLaDA-8B-Base gets Meta-Llama-3-8B, and LLaDA-8B-Instruct and LLaDA-1.5 get Meta-Llama-3-8B-Instruct.
- **Matched objective.** It predicts exactly the tokens LLaDA reconstructs (`loss_scope`), normalised the same way: mean per sequence, then mean over sequences.
- **Matched loss tokens.** LLaMA gets a loss on every target, while LLaDA only gets one on the masked ones. With `training.match_arm_token_count` (default on), the LLaDA run therefore uses about twice the gradient accumulation; this run is unchanged. `loss_tokens_total` in both runs' metrics shows the match. `mlops/encoders/causal_lm/objective.py` provides `loss_positions`, the reference count.
- **Everything else identical:**
  - data rows and split, prompts and style;
  - LoRA, optimizer, schedule, steps, and the batch size (unless LLaDA's is matched, see above);
  - layers, pooling, chunking, Yosys weights.
- **Readout.** The last input token is the answer position (PromptEOL). With `embedding.raw_code` there is no answer: the code tokens are pooled (`code_mean`, `code_max`, `all_mean`, the classic mean-pooling baseline) or the last code token is read (`last_token`, experiment variant 30: the only token that has read the whole design, the usual decoder embedding). Text after the code cannot change the code tokens' states, so in the DeepRTL format the code mean is the same with and without the answer opening (variants 24 = 25).
- **Not available here** (LLaDA only), and the experiment marks these variants as skipped:
  - **Property fields.** A causal model would read all field labels in one pass, with no values between them, so each label's state would be corrupted by the earlier labels.
  - **Robust vectors** (and so `masked_mean`). A causal LM has no `[MASK]` token.
- **Separate outputs**: `runs/<run_name>-llama3/` and `embeddings/<run_name>-llama3/<config>/`.

## Examples

```bash
python cli.py train llada_instruct.json --model llama
python cli.py embed llada_instruct.json --model llama
python cli.py embed embed_one_word.json --model llama        # any embedding variant without [MASK] works
python cli.py train llada_instruct.json --model llama baseline.model=llama-3-8b   # force a partner
python cli.py experiments no_reasoning --model llama                     # all variants, best baseline run (robust / fields skipped)
```

From Python:

```python
from config import load_config, baseline_config
from embedding import Embedder
from mlops.encoders.causal_lm import objective

cfg = baseline_config(load_config("llada_instruct.json"))   # model -> llama-3-8b-instruct
emb = Embedder(cfg)                                          # checkpoint "auto": runs/llada-instruct-lora-llama3/final
X = emb.embed_texts([verilog_a, verilog_b])

loss, stats = objective.compute_loss(model, batch, cfg["objective"])   # batch from data.Collator
objective.evaluate(model, [batch], cfg["objective"])                   # {'nll': ..., 'ppl': ..., 'acc': ...}
```

## Notes

- The LLaMA-3 weights are gated. Accept the licence on the
  [model page](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) and run `huggingface-cli login`.
- LLaMA-3 is used rather than 3.1 because 3.1's rope scaling needs `transformers >= 4.43`, while LLaDA's code is pinned to 4.38.2.
- LLaMA's `nll` and `ppl` are exact, whereas LLaDA reports upper bounds. A LLaDA bound below the baseline therefore means LLaDA's true likelihood is better still.
