"""``python cli.py vram [config] [overrides] [--model llama]``: how many tokens per micro-batch fit on this GPU.

Loads the model of a training config exactly as ``train`` does (LoRA / quantization / activation checkpointing,
the same objective and loss scope), then runs one forward + backward pass on synthetic micro-batches of
growing size and records the peak GPU memory of each. The worst case for every budget is measured in two
shapes: rows of ``data.max_length`` tokens (few long rows) and rows of 256 tokens (many short ones). It prints
a table and the largest budget whose peak stays below ``1 - margin`` of the GPU's memory, ready to pass as
``training.max_tokens_per_micro_batch``:

    python cli.py vram                                   # default config
    python cli.py vram dream_coder_base.json --model llama
    python cli.py vram --budgets 4096,8192,16384,32768 --margin 0.1 objective.complementary_masks=true
    python cli.py vram --eval                            # evaluation passes: training.eval_max_tokens_per_micro_batch

``--eval`` measures the evaluation instead: forward passes only, as the validation runs them (full logits,
two masking samples), for ``training.eval_max_tokens_per_micro_batch``; without a backward pass it usually fits
a larger budget.

Nothing is trained or written. The optimizer takes one step at the first budget so that its state (AdamW
moments of the trainable weights) is counted in every later peak. Without a CUDA GPU the passes still run
(a check of the setup) but no memory is measured.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHORT = 256


def synthetic_rows(n_rows: int, length: int, vocab: range, prompt_len: int, seed: int) -> list[dict]:
    """``n_rows`` rows of ``length`` random ordinary tokens, the first ``prompt_len`` of them the prompt."""
    import torch
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(vocab.start, vocab.stop, (n_rows, length), generator=g)
    return [{"input_ids": r.tolist(), "prompt_len": prompt_len} for r in ids]


def measure(cfg: dict, budgets: list[int], echo=print, eval_mode: bool = False) -> list[dict]:
    """Peak memory of one training micro-batch per budget and shape (see the module docstring).

    Returns:
        ``[{"budget", "shape", "rows", "length", "peak_gb" (None without CUDA), "ok"}]``; measuring stops at
        the first budget that runs out of memory.
    """
    import torch

    from mlops.data import Collator
    from mlops.loading import family_package, load_model
    from mlops.training.optim import build_optimizer
    lm = load_model(cfg, training=True)
    objective = family_package(lm.family).objective
    ocfg, tcfg = cfg["objective"], cfg["training"]
    collate = Collator(lm.tokenizer, ocfg["loss_scope"], ocfg["pad_policy"])
    optimizer = build_optimizer(lm.model, tcfg)
    vocab = range(10, min(len(lm.tokenizer), 30000))              # ordinary tokens, no specials
    cuda = lm.device.type == "cuda"
    max_length = cfg["data"]["max_length"]
    out, stepped = [], False
    for budget in budgets:
        for shape, length in (("long", max_length), ("short", min(SHORT, max_length))):
            n = max(1, budget // length)
            rows = synthetic_rows(n, length, vocab, prompt_len=min(16, length // 4), seed=budget)
            batch = {k: v.to(lm.device) if torch.is_tensor(v) else v for k, v in collate(rows).items()}
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            try:
                if eval_mode:                                     # as validation.evaluate runs it
                    lm.model.eval()
                    with torch.no_grad(), torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=cuda):
                        objective.evaluate(lm.model, [batch], ocfg, lm.mask_id, 2, seed=0)
                    lm.model.train()
                else:
                    with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=cuda):
                        loss, _ = objective.compute_loss(lm.model, batch, ocfg, lm.mask_id)
                    loss.backward()
                    if not stepped:                               # allocate the optimizer state once
                        optimizer.step()
                        stepped = True
                    optimizer.zero_grad(set_to_none=True)
                peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
                ok = True
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                peak, ok = None, False
            del batch
            out.append({"budget": budget, "shape": shape, "rows": n, "length": length, "peak_gb": peak, "ok": ok})
            echo(f"  {budget:>7} tokens  {shape:5s} {n:>4} x {length:<5} "
                 + ("out of memory" if not ok else (f"peak {peak:6.1f} GB" if peak is not None else "ran (no CUDA)")))
            if not ok:
                return out
    return out


def recommend(results: list[dict], total_gb: float | None, margin: float) -> int | None:
    """The largest budget whose every shape ran with a peak below (1 - margin) x the GPU memory."""
    if total_gb is None:
        return None
    best = None
    for budget in sorted({r["budget"] for r in results}):
        rows = [r for r in results if r["budget"] == budget]
        if len(rows) == 2 and all(r["ok"] and r["peak_gb"] is not None and r["peak_gb"] <= (1 - margin) * total_gb
                                  for r in rows):
            best = budget
        else:
            break
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cli.py vram", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="training config (path or name in mlops/configs/); default: default.json")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. objective.complementary_masks=true")
    ap.add_argument("--model", choices=["llada", "llama"], default="llada",
                    help="llama: the config's autoregressive partner (as cli.py train --model llama)")
    ap.add_argument("--budgets", help="comma-separated token budgets (default: max_length x 1, 2, 4, ... 32)")
    ap.add_argument("--margin", type=float, default=0.15, help="share of GPU memory to keep free (default 0.15)")
    ap.add_argument("--eval", action="store_true",
                    help="measure evaluation passes (no backward) for training.eval_max_tokens_per_micro_batch")
    args = ap.parse_args(argv)
    if args.config and "=" in args.config:                       # the first positional was an override
        args.overrides.insert(0, args.config)
        args.config = None
    import torch

    from config import baseline_config, load_config
    cfg = load_config(args.config, args.overrides)
    if args.model == "llama":
        cfg = baseline_config(cfg)
    max_length = cfg["data"]["max_length"]
    budgets = ([int(b) for b in args.budgets.split(",")] if args.budgets
               else [max_length * k for k in (1, 2, 4, 8, 16, 32)])
    if not budgets or min(budgets) < 8:
        raise SystemExit("--budgets: integers >= 8")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else None
    print(f"vram check ({'evaluation' if args.eval else 'training'}): {cfg['model']['name']}, max_length {max_length}, loss_scope {cfg['objective']['loss_scope']}, "
          f"complementary_masks {cfg['objective'].get('complementary_masks')}, "
          + (f"GPU {torch.cuda.get_device_name(0)} {total:.0f} GB" if total else "no CUDA GPU: memory not measured"))
    results = measure(cfg, sorted(budgets), eval_mode=args.eval)
    best = recommend(results, total, args.margin)
    key = "eval_max_tokens_per_micro_batch" if args.eval else "max_tokens_per_micro_batch"
    if best is not None:
        print(f"\nlargest budget within {1 - args.margin:.0%} of {total:.0f} GB: {best} tokens\n"
              f"    python cli.py train {args.config or ''} training.{key}={best}".replace("  ", " "))
    elif total is not None:
        print(f"\nno tested budget fits within {1 - args.margin:.0%} of {total:.0f} GB; try smaller --budgets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
