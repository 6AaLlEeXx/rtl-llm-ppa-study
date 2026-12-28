"""Command-line interface: train, embed and run embedding experiments, for LLaDA or the LLaMA baseline.

    python cli.py train llada_instruct.json                       # fine-tune LLaDA
    python cli.py embed llada_instruct.json                       # embed RTL-Dataset with it
    python cli.py train llada_instruct.json --model llama         # same experiment, LLaMA-3 baseline
    python cli.py embed embed_robust.json --only FIR_filter,ac97_top
    python cli.py embed llada_instruct.json embedding.raw_code=true 'embedding.pooling=["code_mean"]'   # code only, no prompt
    python cli.py embed llada_instruct.json --circuitnet /data/circuitNetv3 --limit 500   # CircuitNet 3.0 + PPA labels
    python cli.py embed llada_instruct.json --pretrained --model llama   # pre-trained LLaMA partner, no fine-tuning
    python cli.py train llada_instruct.json training.lr=5e-5      # dotted overrides after the config

    python cli.py experiments no_reasoning                       # all embedding variants, best trained run
    python cli.py experiments no_reasoning --variants 17-32      # only the new variants (raw code, DeepRTL format, poem control)
    python cli.py experiments no_reasoning --model llama --list  # options: cli.py experiments no_reasoning --help
    python cli.py experiments no_reasoning --model rtlcoder --dataset circuitnet --data-dir /data/circuitNetv3   # any model, CircuitNet

    python cli.py experiments --simple                           # classical baselines: keywords, tokens, hardware/SOG

    python cli.py doctor                                          # first: is this machine ready? (1 min)
    python cli.py smoke                                           # then: every command, tiny, on the real model
    python cli.py vram                                            # tokens per micro-batch that fit this GPU

``--model llama`` swaps in the autoregressive partner of the configured model
(see ``config.baseline_config``); everything else in the config is kept, and
outputs get the ``baseline.run_suffix`` so nothing is overwritten.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# CUDA memory in growable segments: long, varying sequence lengths fragment the default allocator into
# out-of-memory errors with free memory left (PyTorch's own advice). Set before torch is imported; an
# explicit PYTORCH_CUDA_ALLOC_CONF in the environment wins. It changes no numbers.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))      # make the repo packages importable

from config import baseline_config, load_config  # noqa: E402


def preflight() -> None:
    """Print the GPU / library versions and warn about common setup problems.

    Warns when no CUDA GPU is visible and when ``transformers`` is neither of the two environments' versions
    (4.38.2: LLaDA; 4.53.0: Dream family / Qwen).

    Used by: ``main`` before every train / embed command.
    """
    import torch
    import transformers
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"[env] GPU {p.name}, {p.total_memory / 2**30:.0f} GB, torch {torch.__version__}, "
              f"transformers {transformers.__version__}")
    else:
        print("[env] WARNING: no CUDA GPU found - this will be extremely slow")
    if transformers.__version__ not in ("4.38.2", "4.53.0"):
        print(f"[env] WARNING: transformers {transformers.__version__} is neither 4.38.2 (requirements.txt, LLaDA) nor "
              "4.53.0 (requirements-dream.txt, Dream family / Qwen); the model checks decide whether a model works")


def parse(argv: list[str]):
    """Parse the command line of ``cli.py``.

    Args:
        argv: arguments after the script name, e.g.
            ``["train", "llada_instruct.json", "training.lr=5e-5", "--model", "llama"]``.
            Options and positionals may be mixed in any order.

    Returns:
        ``argparse.Namespace`` with ``command`` ("train" | "embed"), ``config``
        (path / preset name or None), ``overrides`` (list of "a.b=value"),
        ``model`` ("llada" | "llama") and the embed options ``designs``,
        ``checkpoint``, ``out``, ``only``. If the first positional looks like an
        override (contains "="), it is moved to ``overrides`` and ``config`` is None.
    """
    from embedding.pipelines.options import add_circuitnet_options, add_weights_options
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "embed", "experiments", "features", "doctor", "smoke"],
                    help="experiments: see 'cli.py experiments no_reasoning --help'; "
                         "features: see 'cli.py features --help'")
    ap.add_argument("config", nargs="?", help="JSON config (path or name in mlops/configs/); default: mlops/configs/default.json")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. training.lr=5e-5")
    ap.add_argument("--model", choices=["llada", "llama"], default="llada",
                    help="llada = the configured model; llama = its autoregressive partner (LLaMA-3 for LLaDA, Qwen2.5-Coder for DiffuCoder / Dream-Coder)")
    ap.add_argument("--designs", help="[embed] folder containing one sub-folder per design")
    add_weights_options(ap, "[embed]", "embeddings/<model>-pretrained/")
    ap.add_argument("--out", help="[embed] output folder")
    ap.add_argument("--only", help="[embed] comma-separated design names")
    ap.add_argument("--circuitnet", help="[embed] CircuitNet 3.0 folder: embed its designs with PPA labels, "
                                         "in resumable packages (see docs/Ru/circuitnet.md)")
    add_circuitnet_options(ap, "[embed --circuitnet]")
    args = ap.parse_intermixed_args(argv)
    if args.config and "=" in args.config:            # first positional was an override
        args.overrides.insert(0, args.config)
        args.config = None
    return args


def main(argv: list[str]) -> None:
    """Entry point: resolve the config and run training or design embedding.

    Args:
        argv: command-line arguments (see ``parse``).

    ``--model llama`` swaps in the autoregressive baseline with
    ``config.baseline_config``. ``experiments`` (old names ``experiment``, ``inhouse_exps``) is handed to ``experiments``.
    """
    if argv and argv[0] in ("experiments", "experiment", "inhouse_exps"):    # old names still accepted
        return experiments(argv[1:])
    if argv and argv[0] == "doctor":
        from tools.doctor import main as doctor_main
        raise SystemExit(doctor_main(argv[1:]))
    if argv and argv[0] == "vram":
        from tools.vram_check import main as vram_main
        raise SystemExit(vram_main(argv[1:]))
    if argv and argv[0] == "smoke":
        from tools.smoke import main as smoke_main
        raise SystemExit(smoke_main(argv[1:]))
    if argv and argv[0] == "features":
        from mlops.encoders.simple_features.run import main as features_main
        return features_main(argv[1:])
    args = parse(argv)
    cfg = load_config(args.config, args.overrides)
    if args.model == "llama":
        cfg = baseline_config(cfg)
    from mlops.loading.weights import embed_choice      # pre-trained / inference-only models get their own run name
    cfg, args.checkpoint = embed_choice(cfg, args.pretrained, args.checkpoint, args.command)
    preflight()
    if args.command == "train":
        from mlops.training import train
        train(cfg)
    elif not args.circuitnet and (args.dedup or args.limit is not None):
        raise SystemExit("--dedup / --limit only apply to --circuitnet (RTL-Dataset designs are embedded as they are)")
    elif args.circuitnet:
        if args.only or args.designs:
            raise SystemExit("--only / --designs do not apply to --circuitnet (use --limit)")
        from embedding.pipelines.circuitnet import embed_circuitnet
        embed_circuitnet(cfg, args.circuitnet, checkpoint=args.checkpoint, out=args.out,
                         limit=args.limit, package_size=args.package_size,
                         dedup=args.dedup_threshold if args.dedup else None, dedup_keep=args.dedup_keep)
    else:
        from embedding import embed_designs
        embed_designs(cfg, designs_dir=args.designs, checkpoint=args.checkpoint, out=args.out,
                      only=args.only.split(",") if args.only else None)


def experiments(argv: list[str]) -> None:
    """``cli.py experiments no_reasoning [--model llada|llama|<name>] [options]`` or
    ``cli.py experiments --simple [options]`` (the simple-feature baselines, no language model).

    Args:
        argv: arguments after ``experiments``: the kind first (or ``--simple`` anywhere), then the
            options of ``embedding.pipelines.experiment.run_experiment`` / ``mlops.encoders.simple_features.run.run_simple_experiment``
            (``--help`` lists them) and ``--model``: ``llada`` (default, the config's model), ``llama``
            (its LLaMA partner) or any registry name / HF id / path, e.g. ``rtlcoder``.
    """
    if "--simple" in argv or (argv and argv[0] == "simple"):
        if "circuitnet" in argv or "--dataset=circuitnet" in argv:
            raise SystemExit("--simple runs on RTL-Dataset only (its features need the design folders)")
        from mlops.encoders.simple_features.run import run_simple_experiment
        rest = [a for a in argv if a != "--simple"]
        return run_simple_experiment(rest[1:] if rest and rest[0] == "simple" else rest)
    kinds = ("no_reasoning",)
    if argv and argv[0] in ("reasoning", "comments"):
        raise SystemExit(f"the {argv[0]!r} experiment was removed; run 'cli.py experiments no_reasoning'")
    if not argv or argv[0] not in kinds:
        raise SystemExit(f"usage: cli.py experiments {{{','.join(kinds)}}} [--model llada|llama|<name>] [--dataset inhouse|circuitnet] [options]  |  "
                         "cli.py experiments --simple [options]  (add --help for the options)")
    kind, rest, model = argv[0], [], "llada"
    it = iter(argv[1:])
    for a in it:
        if a == "--model":
            model = next(it, "")
        elif a.startswith("--model="):
            model = a.split("=", 1)[1]
        else:
            rest.append(a)
    if not model:
        raise SystemExit("--model needs a value: llada, llama, or a model name / HF id / path (e.g. rtlcoder)")
    if "--help" not in rest and "-h" not in rest and "--list" not in rest:
        preflight()
    from embedding.pipelines.experiment import run_experiment
    if model in ("llada", "llama"):                 # the config's model / its LLaMA partner
        run_experiment(rest, family="diffusion" if model == "llada" else "autoregressive", kind=kind)
    else:                                           # any other model, e.g. rtlcoder or llada-1.5
        from mlops.loading import resolve_model
        run_experiment(rest, family=resolve_model(model)["family"], kind=kind, model=model)


if __name__ == "__main__":
    main(sys.argv[1:])
