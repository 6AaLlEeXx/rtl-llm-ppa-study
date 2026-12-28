"""``python cli.py doctor``: check that this machine can run the project, before anything big is downloaded.

``python cli.py doctor --model NAME``: verify a model's assumptions on its real weights (mlops/loading/contract.py:
[MASK] token, prediction position, loss, attention direction, padding, loss accounting, LoRA save / reload, chat
template, partner tokenizer) and write the stamp that ``train`` / ``embed`` require for it in this environment.

Prints one line per check with a status and, for problems, the fix:

    OK   fine          !  works, but worth knowing (slower, optional feature missing)       FAIL  must be fixed

Checks: Python version; exact versions of the pinned libraries; PyTorch CUDA build, GPU, VRAM and
bf16; free disk space (repo and Hugging Face cache); access to Hugging Face, the gated LLaMA-3 model
and GitHub; Yosys; optional packages; that every preset config is valid; write access to the output
folders; and (unless ``--offline``) that LLaDA's remote model code loads with the installed
``transformers`` (downloads only the model's small config / code files, not the weights).

Exit code 0 if nothing is FAIL, else 1, so it can gate scripts: ``python cli.py doctor && python cli.py smoke``.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "OK", "!", "FAIL"
PINNED = {"transformers": "4.38.2", "peft": "0.12.0", "datasets": "3.2.0"}
# the two environments: requirements.txt (LLaDA, LLaMA-3) and requirements-dream.txt (Dream family, Qwen partners)
ENVIRONMENTS = {"4.38.2": "LLaDA environment (requirements.txt): LLaDA, LLaMA-3, RTLCoder",
                "4.53.0": "Dream environment (requirements-dream.txt): DiffuCoder, Dream-Coder, Qwen2.5-Coder, "
                          "LLaMA-3; LLaDA only after its model check here"}
REQUIRED = ["torch", "transformers", "peft", "datasets", "accelerate", "safetensors", "numpy", "tokenizers"]
OPTIONAL = {"bitsandbytes": "finetune.quantization 4bit/8bit and 8-bit optimizers",
            "tensorboard": "training.tensorboard = true",
            "wandb": "training.wandb.enabled = true (live monitoring)",
            "matplotlib": "plot_metrics.py",
            "plotly": "plot_metrics.py --html",
            "yowasp_yosys": "Yosys when no system yosys is installed"}


class Report:
    """Collects check results and prints them as they come."""

    def __init__(self):
        self.rows = []

    def add(self, status: str, what: str, detail: str = "", fix: str = ""):
        self.rows.append((status, what, detail, fix))
        line = f" {status}  {what:34s} {detail}"
        print(line.rstrip())
        if fix and status != OK:
            print(f"    -> {fix}")

    def section(self, title: str):
        print(f"\n{title}")

    @property
    def failures(self):
        return [r for r in self.rows if r[0] == FAIL]

    @property
    def warnings(self):
        return [r for r in self.rows if r[0] == WARN]


def _version(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None


def check_python(r: Report):
    v = sys.version_info
    if (3, 10) <= v[:2] <= (3, 11):
        r.add(OK, "Python", f"{v.major}.{v.minor}.{v.micro}")
    elif v[:2] == (3, 12):
        r.add(WARN, "Python", f"{v.major}.{v.minor} (3.10 / 3.11 are the safest with transformers 4.38.2)")
    elif v[:2] < (3, 10):
        r.add(FAIL, "Python", f"{v.major}.{v.minor} is too old", "use Python 3.10 or 3.11 (e.g. conda create -n rtl python=3.11)")
    else:
        r.add(WARN, "Python", f"{v.major}.{v.minor}: newer than transformers 4.38.2 supports",
              "use Python 3.10 or 3.11 (e.g. conda create -n rtl python=3.11)")


def check_packages(r: Report):
    for mod in REQUIRED:
        v = _version(mod)
        if v is None:
            r.add(FAIL, mod, "not installed", "pip install -r requirements.txt")
        elif mod == "transformers" and v in ENVIRONMENTS:
            r.add(OK, mod, f"{v}: {ENVIRONMENTS[v]}")
        elif mod in PINNED and v != PINNED[mod]:
            r.add(FAIL, mod, f"{v}, but {PINNED[mod]} is required",
                  "pip install -r requirements.txt (LLaDA, transformers 4.38.2) or -r requirements-dream.txt "
                  "(Dream family, 4.53.0); peft / datasets are the versions tested with both")
        else:
            r.add(OK, mod, v)
    for mod, use in OPTIONAL.items():
        v = _version(mod)
        r.add(OK if v else WARN, f"{mod} (optional)", v or f"not installed - needed for {use}",
              f"pip install {mod.replace('_', '-')}")


def check_gpu(r: Report):
    try:
        import torch
    except Exception:
        return
    cuda = torch.version.cuda
    if not torch.cuda.is_available():
        r.add(FAIL, "CUDA GPU", f"none visible (torch {torch.__version__}, CUDA build {cuda})",
              "install a CUDA build of PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu128 ; "
              "check nvidia-smi")
        return
    p = torch.cuda.get_device_properties(0)
    vram = p.total_memory / 2**30
    r.add(OK, "CUDA GPU", f"{p.name}, {vram:.0f} GB, compute capability {p.major}.{p.minor}")
    if p.major >= 12 and cuda and tuple(int(x) for x in cuda.split(".")[:2]) < (12, 8):
        r.add(FAIL, "PyTorch CUDA build", f"CUDA {cuda}: RTX 50xx (sm_120) needs CUDA >= 12.8",
              "pip install torch --index-url https://download.pytorch.org/whl/cu128")
    else:
        r.add(OK, "PyTorch CUDA build", f"torch {torch.__version__}, CUDA {cuda}")
    try:
        x = torch.ones(4, device="cuda", dtype=torch.bfloat16) * 2      # catches "no kernel image" errors
        _ = float(x.sum())
        r.add(OK, "GPU kernels (bf16)", "a bf16 operation ran on the GPU")
    except Exception as e:
        r.add(FAIL, "GPU kernels (bf16)", str(e)[:90], "the PyTorch build does not support this GPU; reinstall (cu128)")
    if vram < 20:
        r.add(WARN, "VRAM for 8B LoRA", f"{vram:.0f} GB: bf16 LoRA needs ~24 GB",
              "use mlops/configs/llada_instruct_qlora.json (4-bit) or training.micro_batch_size=1")
    else:
        r.add(OK, "VRAM for 8B LoRA", f"{vram:.0f} GB")


def check_disk(r: Report):
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    places = {"repo (runs, cache, embeddings)": ROOT, "Hugging Face cache": hf if hf.exists() else hf.parent}
    for name, path in places.items():
        path = Path(path)
        while not path.exists():
            path = path.parent
        free = shutil.disk_usage(path).free / 2**30
        need = 40 if "Hugging" in name else 30
        status = OK if free >= need else (WARN if free >= need / 3 else FAIL)
        r.add(status, f"disk: {name}", f"{free:.0f} GB free at {path} (recommended >= {need} GB)",
              "free space, or set HF_HOME to a bigger disk (LLaDA + LLaMA weights ~32 GB, DeepRTL ~1 GB)")


def _reach(url: str, timeout: float = 8.0) -> str | None:
    import urllib.request
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout)
        return None
    except Exception as e:                                 # an HTTP error still means "reachable"
        code = getattr(e, "code", None)
        return None if code else str(getattr(e, "reason", e))[:80]


def check_network(r: Report, offline: bool) -> bool:
    """Returns whether huggingface.co is reachable."""
    if offline:
        r.add(WARN, "network checks", "skipped (--offline)")
        return False
    err = _reach("https://huggingface.co")
    hf_ok = err is None
    r.add(OK if err is None else FAIL, "huggingface.co", "reachable" if err is None else err,
          "models and datasets download from Hugging Face; check the internet / proxy (HF_ENDPOINT for a mirror)")
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        who = api.whoami()["name"]
        r.add(OK, "Hugging Face login", f"logged in as {who}")
        try:
            api.model_info("meta-llama/Meta-Llama-3-8B-Instruct")
            r.add(OK, "LLaMA-3 access (gated)", "granted")
        except Exception:
            r.add(WARN, "LLaMA-3 access (gated)", "no access yet - only needed for --model llama",
                  "accept the licence on https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct (and -8B)")
    except Exception:
        r.add(WARN, "Hugging Face login", "not logged in - only needed for the LLaMA baseline",
              "huggingface-cli login")
    if _version("wandb"):
        from mlops.training.metrics import _wandb_key_available
        r.add(OK if _wandb_key_available() else WARN, "W&B login",
              "credentials found" if _wandb_key_available() else "not logged in - only needed for training.wandb",
              "wandb login   (API key from https://wandb.ai/authorize)")
    err = _reach("https://github.com")
    designs = ROOT / "cache" / "RTL-Dataset"
    if designs.exists():
        r.add(OK, "RTL-Dataset", f"already cloned at {designs}")
    elif shutil.which("git") is None:
        r.add(FAIL, "git", "not installed (RTL-Dataset is cloned with git)", "install git, or pass --designs <folder>")
    else:
        r.add(OK if err is None else FAIL, "github.com (RTL-Dataset)", "reachable" if err is None else err,
              "the 62 designs are cloned from GitHub on first use; or pass --designs <folder>")
    return hf_ok


def check_yosys(r: Report):
    from embedding.rtl.yosys import find_yosys
    y = find_yosys("auto")
    if y is None:
        r.add(WARN, "Yosys", "not found - Yosys weights fall back to token weights, hw_yosys features to regex",
              "install yosys (apt install yosys) or pip install yowasp-yosys")
        return
    try:
        out = subprocess.run([y, "-V"], capture_output=True, text=True, timeout=120).stdout.strip()
        slow = "yowasp" in Path(y).name
        r.add(WARN if slow else OK, "Yosys", f"{out.split(' (')[0][:40]} ({y})" + (" - WebAssembly build, much slower" if slow else ""),
              "a native yosys (apt install yosys / conda install -c conda-forge yosys) is much faster on big designs")
    except Exception as e:
        r.add(WARN, "Yosys", f"found at {y} but did not run: {e}"[:100])


def check_configs(r: Report):
    from config import CONFIGS_DIR, load_config
    bad = []
    files = sorted(CONFIGS_DIR.glob("*.json"))
    if not files:
        r.add(FAIL, "preset configs", f"no presets in {CONFIGS_DIR}")
        return
    for f in files:
        try:
            load_config(f.name)
        except Exception as e:
            bad.append(f"{f.name}: {e}")
    r.add(OK if not bad else FAIL, "preset configs", f"{len(files) - len(bad)}/{len(files)} valid" + (f": {bad[0]}" if bad else ""))
    for d in ("runs", "cache", "embeddings", "features"):
        p = ROOT / d
        try:
            p.mkdir(exist_ok=True)
            t = p / ".doctor_write_test"
            t.write_text("ok"); t.unlink()
        except Exception as e:
            r.add(FAIL, f"write access: {d}/", str(e)[:80], f"make {p} writable")
            return
    r.add(OK, "write access", "runs/, cache/, embeddings/, features/")


def check_remote_code(r: Report, hf_ok: bool):
    """Load the config and model code (a few files, no weights) of this environment's diffusion model with the
    installed transformers: LLaDA with 4.38.2, DiffuCoder otherwise (requirements-dream.txt).

    Without access to Hugging Face, only an already cached copy is tried (no download retries)."""
    local = not hf_ok
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    try:
        from transformers import AutoConfig, AutoTokenizer
        from mlops.loading.registry import resolve_model
        import transformers as _t
        name = "llada-8b-instruct" if _t.__version__ == PINNED["transformers"] else "diffucoder-7b-instruct"
        hf_id = resolve_model(name)["hf_id"]
        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=True, local_files_only=local)
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True, local_files_only=local)
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        auto_map = getattr(cfg, "auto_map", {}) or {}
        ref = auto_map.get("AutoModel") or auto_map.get("AutoModelForCausalLM")
        if ref:
            get_class_from_dynamic_module(ref, hf_id)          # imports modeling_llada.py
        r.add(OK, "model code", f"{hf_id}: config, tokenizer and modeling code load (vocab {len(tok)})")
    except Exception as e:
        if local:
            r.add(WARN, "model code", "not checked: Hugging Face unreachable and nothing cached",
                  "run doctor again once huggingface.co is reachable")
            return
        r.add(FAIL, "model code", f"{type(e).__name__}: {str(e)[:100]}",
              "usually a transformers version mismatch: requirements.txt (LLaDA) or requirements-dream.txt")


def model_checks(args) -> int:
    """``cli.py doctor --model NAME``: the model checks on the real weights (mlops/loading/contract.py)."""
    import transformers

    from config import load_config
    from mlops.loading.contract import run_checks
    from mlops.loading.registry import resolve_model
    overrides = [f"model.name={args.model}"] + ([f"model.path={args.path}"] if args.path else []) + list(args.overrides)
    cfg = load_config(args.config, overrides)
    spec = resolve_model(cfg["model"]["name"])
    tested = spec.get("transformers")
    print(f"LLaDA-RTL doctor: model checks for {cfg['model']['name']} ({spec['hf_id']})")
    if tested and transformers.__version__ not in tested:
        print(f" !  transformers {transformers.__version__}: this model is known to work with {', '.join(tested)}; "
              "the checks below decide whether it works here")
    passed, stamp, _ = run_checks(cfg, compare=args.compare)
    print()
    if not passed:
        print("FAIL: Some checks failed (see above): train / embed refuse this model in this environment.")
        return 1
    print(f"OK: All checks passed. Stamp: {stamp}\n  train / embed now accept this model with these weights here.")
    if spec.get("baseline"):
        print(f"  Its autoregressive partner needs its own check: python cli.py doctor --model {spec['baseline']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cli.py doctor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="skip network checks and the model-code download")
    ap.add_argument("--model", help="run the model checks on this model's real weights (registry name, HF id or path) "
                                   "and write the stamp train / embed require")
    ap.add_argument("--path", help="with --model: local folder with the weights (model.path)")
    ap.add_argument("--config", help="with --model: config to take dtype / quantization / mask id settings from")
    ap.add_argument("--compare", help="with --model: a stamp from another environment; the probe vectors must agree")
    ap.add_argument("overrides", nargs="*", help="with --model: dotted config overrides, e.g. model.dtype=float32")
    args = ap.parse_args(argv)
    if args.model:
        return model_checks(args)
    r = Report()
    print("LLaDA-RTL doctor: checking this machine\n")
    r.section("Python and packages"); check_python(r); check_packages(r)
    r.section("GPU"); check_gpu(r)
    r.section("Disk"); check_disk(r)
    r.section("Network and accounts"); hf_ok = check_network(r, args.offline)
    r.section("Tools and project"); check_yosys(r); check_configs(r); check_remote_code(r, hf_ok)
    print()
    if r.failures:
        print(f"{FAIL} {len(r.failures)} problem(s) must be fixed (see -> lines above), {len(r.warnings)} warning(s).")
        return 1
    print(f"{OK} Ready. {len(r.warnings)} warning(s) (optional features or slower paths).")
    print("  Next: python cli.py smoke      (~15-30 min end-to-end test on the real model)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
