"""``python cli.py smoke``: a short end-to-end run of every command on the real model.

Runs each step as its own ``cli.py`` process, with tiny settings, and prints OK / FAIL per step with
its time and log file. It stops at the first failure and points to the log. Everything goes to
separate folders (``runs/smoke*``, ``embeddings/smoke/``, ``features/smoke/``), so real runs are
never touched.

Steps (LLaDA; with ``--model llama`` or ``--model both`` also the LLaMA-3 baseline):

    0. doctor      the model checks on the real weights (``cli.py doctor --model``; train / embed require them)
    1. train       4 optimizer steps on 300 DeepRTL rows (LoRA, eval, checkpoint)
    2. embed       one design (FIR_filter) with the trained weights
    3. experiment  no_reasoning, variants 01 and 16, on that design
    4. experiment  no_reasoning, variants 17, 20, 23 and 27 (raw code, raw-code robust views, the
                   fine-tuning format with its opening, plain and robust; robust ones LLaDA only)
    5. experiment  --simple: all four feature extractors on that design (TokenFeatures fitted on 300 rows
                   of the config's data sources)
    6. plot        the training metrics

An inference-only model (e.g. ``rtlcoder.json``) skips steps 1 and 6 and embeds with its own weights.

The first run downloads the model weights (~16 GB per model), DeepRTL and RTL-Dataset; after that a
smoke run takes about 5-15 minutes on an RTX 5090.

    python cli.py smoke                         # LLaDA (mlops/configs/llada_instruct.json)
    python cli.py smoke --model both            # LLaDA and its LLaMA-3 partner
    python cli.py smoke llada_qlora.json        # any config; its model / finetune settings are used
    python cli.py smoke rtlcoder.json           # RTLCoder: embed + experiments only
    python cli.py smoke --design uart_top --keep
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(ROOT / "cli.py")]


def _tiny(run_name: str) -> list[str]:
    """Overrides that make training tiny (but exercise every part of the loop)."""
    return [f"run_name={run_name}", "data.subsample=300", "data.max_length=1024", "data.val_fraction=0.05",
            "training.max_steps=4", "training.warmup_steps=1", "training.micro_batch_size=1",
            "training.grad_accum_steps=2", "training.log_every=1", "training.eval_every=2",
            "training.save_every=2", "training.eval_max_batches=2", "training.eval_mc_samples=1",
            "training.final_eval_mc_samples=1", "training.match_estimate_batches=32"]


def steps(config: str, model: str, design: str, out: Path, diffusion: bool = True,
          trainable: bool = True) -> list[tuple[str, list[str]]]:
    """The command lines of one model (the LLaMA run gets "-llama3" from ``baseline_config``).

    ``diffusion``: the model is a diffusion LM (kept for the callers; the experiment skips what a causal
    LM cannot run by itself); ``trainable``: False for an inference-only model (no train step, its own
    weights are embedded).
    """
    run = "smoke"
    fam = [] if model == "llada" else ["--model", "llama"]
    tag = model if trainable else "inference"
    tiny = _tiny(run)
    emb = out / tag
    out_steps = [(f"{tag}: train", CLI + ["train", config, *tiny, *fam])] if trainable else []
    out_steps += [
        (f"{tag}: embed", CLI + ["embed", config, f"run_name={run}", *fam, "--only", design, "--out", str(emb / "embed")]),
        (f"{tag}: experiments no_reasoning", CLI + ["experiments", "no_reasoning", config, f"run_name={run}", *fam,
                                                  "--variants", "01,16", "--only", design, "--out", str(emb / "no_reasoning"), "--force"]),
        (f"{tag}: experiments raw / DeepRTL format", CLI + [
            "experiments", "no_reasoning", config, f"run_name={run}", *fam, "--variants", "17,20,23,27",
            "--only", design, "--out", str(emb / "no_reasoning_new"), "--force"]),
    ]
    return out_steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cli.py smoke", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="llada_instruct.json", help="config to test (default: llada_instruct.json)")
    ap.add_argument("--model", choices=["llada", "llama", "both"], default="llada")
    ap.add_argument("--design", default="FIR_filter", help="RTL-Dataset design to embed (default FIR_filter)")
    ap.add_argument("--keep", action="store_true", help="keep the outputs of a previous smoke run (default: start clean)")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from config import baseline_config, load_config
    from mlops.loading import resolve_model
    cfg = load_config(args.config, ["run_name=smoke"])
    spec = resolve_model(cfg["model"]["name"])
    if spec["inference_only"] and args.model != "llada":
        raise SystemExit(f"{cfg['model']['name']} is inference-only and has no baseline: drop --model")
    runs = Path(cfg["output_dir"])
    out = Path(cfg["embeddings_dir"]) / "smoke"
    feats = Path(cfg["simple_features"]["out_dir"]) / "smoke"
    logs = runs / "smoke-logs"
    if not args.keep:
        for p in (runs / "smoke", runs / baseline_config(cfg)["run_name"], out, feats, logs):
            shutil.rmtree(p, ignore_errors=True)
    logs.mkdir(parents=True, exist_ok=True)

    todo = []
    families = ["llada", "llama"] if args.model == "both" else [args.model]
    for fam in families:
        mcfg = (cfg if fam == "llada" else baseline_config(cfg))["model"]
        todo.append((f"{fam}: model checks", CLI + ["doctor", "--model", mcfg["name"], "--config", args.config]
                     + (["--path", mcfg["path"]] if mcfg.get("path") else [])))
        todo += steps(args.config, fam, args.design, out, diffusion=fam == "llada" and spec["family"] == "diffusion",
                      trainable=not spec["inference_only"])
    todo.append(("simple features", CLI + [
        "experiments", "--simple", args.config, "data.subsample=300",
        "simple_features.tokens.train_sources=" + json.dumps(cfg["data"]["sources"]), "simple_features.tokens.max_modules=300",
        "simple_features.tokens.vocab_size=500", "simple_features.tokens.top_k=64", "simple_features.tokens.num_proc=1",
        f"simple_features.tokens.path={feats / 'token_features.pkl'}", "--refit",
        "--only", args.design, "--out", str(out / "simple")]))
    plot_runs = [str(runs / "smoke")] + ([str(runs / baseline_config(cfg)["run_name"])] if "llama" in families else [])
    if "llada" not in families:
        plot_runs = plot_runs[1:]
    if spec["inference_only"]:
        plot_runs = []                   # nothing was trained
    else:
        todo.append(("plot metrics", [sys.executable, str(ROOT / "plot_metrics.py"), *plot_runs, "--x", "tokens",
                                      "--out", str(out / "smoke_metrics.png")]))

    print(f"LLaDA-RTL smoke test: {len(todo)} steps, config {args.config}, model {args.model}, design {args.design}")
    print(f"logs in {logs}\n")
    t_all = time.time()
    for i, (name, cmd) in enumerate(todo, 1):
        log = logs / f"{i:02d}_{name.replace(': ', '_').replace(' ', '_')}.log"
        print(f"[{i}/{len(todo)}] {name:34s} ...", end=" ", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            f.write("$ " + " ".join(cmd) + "\n\n"); f.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        dt = time.time() - t0
        if rc != 0:
            print(f"FAIL  ({dt:.0f}s)")
            tail = log.read_text(errors="ignore").strip().splitlines()[-12:]
            print("\n    last lines of " + str(log) + ":\n      " + "\n      ".join(tail))
            print("\nFAIL: smoke test failed. Full log: the file above. For setup problems run `python cli.py doctor`.")
            return 1
        print(f"OK  ({dt:.0f}s)")
    print(f"\nOK: all {len(todo)} steps passed in {(time.time() - t_all) / 60:.1f} min.")
    print(f"  training runs: {', '.join(plot_runs) or 'none (inference-only model)'}")
    if spec["inference_only"]:
        print(f"  embeddings and experiments: {out}")
        print(f"  The setup works. Next: python cli.py experiments no_reasoning {args.config}   (see docs/Ru/)")
    else:
        print(f"  embeddings and experiments: {out}   (metrics plot: {out / 'smoke_metrics.png'})")
        print("  The setup works. Next: python cli.py train llada_instruct.json   (the real run; see docs/Ru/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
