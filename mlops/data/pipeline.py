"""Data pipeline: load sources, clean, deduplicate, split, tokenize.

Each source becomes ``(prompt, response)`` text pairs through Python format
strings over its columns, so adding a dataset needs no code (see docs/DATASETS.md):

    {"hf_id": "org/name", "split": "train",
     "prompt": "{instruction}\\n\\n{input}", "response": "{output}"}
    {"path": "my_rtl.jsonl", "prompt": "", "response": "{code}"}    # raw code, no prompt

Optional keys: ``json_fields`` (columns holding JSON text, parsed before
formatting so ``{description[rank]}`` works) and ``where`` (a Python
expression over the row; rows where it is false are skipped).

Pipeline - everything up to the train/val split is *text level* and therefore
identical for every model (LLaDA and the LLaMA baseline see the same rows):

    load -> format -> filter -> dedup -> max_chars -> shuffle -> subsample -> split
         -> wrap in the prompt style -> tokenize -> drop rows > max_length tokens

Both stages are cached under ``data.cache_dir``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np

from .prompts import resolve_style, wrap
from .registry import DATASET_REGISTRY

# --------------------------------------------------------------------------- cleaning rules

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TESTBENCH = re.compile(r"\$(finish|stop)\b|\bmodule\s+\w+\s*(\(\s*\))?\s*;")


def normalized_key(text: str) -> str:
    """Fingerprint of a text that ignores comments and whitespace.

    Args:
        text: any Verilog / prompt text.

    Returns:
        MD5 hex digest of the text with ``//`` and ``/* */`` comments and all
        whitespace removed, so reformatted or re-commented copies collide.

    Used by: ``data.filters.dedup = "normalized"``.
    """
    t = re.sub(r"\s+", "", _COMMENT.sub("", text))
    return hashlib.md5(t.encode()).hexdigest()


def is_testbench(text: str) -> bool:
    """Simulation-only code: $finish/$stop or a module without ports.

    Testbenches are never synthesised, so they have no area/power/timing - the
    properties our embeddings target - and their descriptions describe stimulus,
    not circuits (see mlops/data/README.md, "Why these filters").
    """
    return bool(_TESTBENCH.search(text))


def is_stdcell(text: str) -> bool:
    """sky130 standard-cell wrappers / stubs: very numerous and nearly identical.

    Thousands of rows differ only in cell name or drive strength (and many are
    empty black boxes), so they skew the training mix and inflate metrics with
    trivial tokens; a deterministic 10 % is kept (see mlops/data/README.md).
    """
    return "sky130_fd_" in text


def _stable_unit(text: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) derived from a text.

    Args:
        text: the row text.
        seed: mixed into the hash so different seeds keep different subsets.

    Returns:
        A float in [0, 1). The same text always gets the same number, so
        sampling with it (e.g. keeping 10 % of sky130 stubs) selects the same
        rows for every model and every run.
    """
    return int(hashlib.md5(f"{seed}:{text}".encode()).hexdigest()[:8], 16) / 2**32


def _parse_json(value):
    """Parse a column value that holds JSON text (``json_fields``).

    Args:
        value: a string with JSON, or with a Python-literal dict (some datasets
            store ``str(dict)``), or an already-parsed value.

    Returns:
        The parsed object (non-strings are returned unchanged).
    """
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)          # some datasets store Python-style dicts


# --------------------------------------------------------------------------- loading

def _source_spec(src) -> dict:
    """Resolve one entry of ``data.sources`` into a full source spec.

    Args:
        src: a registry name (``"deeprtl"``) or a dict. A dict may name a
            ``"registry"`` entry to start from and override any of its keys.

    Returns:
        The spec dict (``hf_id``/``path``, ``prompt``, ``response``, optional
        ``subset``, ``split``, ``json_fields``, ``where``).
    """
    if isinstance(src, str):
        return dict(DATASET_REGISTRY[src])
    spec = dict(DATASET_REGISTRY.get(src.get("registry"), {}))
    spec.update(src)
    return spec


def _load_source(spec: dict, num_proc: int):
    """Load one dataset and turn every row into ``(prompt, response)`` text.

    Args:
        spec: a source spec (see ``_source_spec``).
        num_proc: worker processes for ``datasets.map``.

    Returns:
        A ``datasets.Dataset`` with string columns ``prompt`` and ``response``.
        Rows where ``where`` is false, or that cannot be formatted (missing
        column, unparsable JSON), are dropped; the kept/total count is printed.
    """
    from datasets import load_dataset
    if "path" in spec:
        p = spec["path"]
        fmt = {".jsonl": "json", ".json": "json", ".csv": "csv", ".parquet": "parquet"}[Path(p).suffix]
        ds = load_dataset(fmt, data_files=p, split="train")
    else:
        ds = load_dataset(spec["hf_id"], spec.get("subset"), split=spec.get("split", "train"))
    prompt_t, response_t = spec.get("prompt", ""), spec["response"]
    json_fields, where = spec.get("json_fields", []), spec.get("where")
    name = spec.get("hf_id", spec.get("path"))
    used = {f.split(".")[0].split("[")[0] for t in (prompt_t, response_t) for _, f, _, _ in string.Formatter().parse(t) if f}
    missing = sorted(used - set(ds.column_names))
    if missing:                                    # e.g. the dataset renamed a column: every row would be dropped
        raise SystemExit(f"[data] {name}: the templates use column(s) {missing}, but the dataset has "
                         f"{ds.column_names}; fix the source's prompt / response templates")

    def fmt_row(r):
        """Format one raw row; ``status`` says whether it is kept, filtered by ``where`` or malformed."""
        try:
            nulls = any(r.get(k) is None for k in used)          # would be formatted as the text "None"
            r = {k: (_parse_json(v) if k in json_fields else v) for k, v in r.items()}
            keep = bool(eval(where, {"__builtins__": {"int": int, "str": str, "len": len}}, r)) if where else True
            return {"prompt": prompt_t.format(**r), "response": response_t.format(**r),
                    "status": ("null" if nulls else "ok") if keep else "where"}
        except (KeyError, ValueError, SyntaxError, TypeError):
            return {"prompt": "", "response": "", "status": "malformed"}

    ds = ds.map(fmt_row, remove_columns=ds.column_names, num_proc=num_proc, desc=f"format {name}")
    n = len(ds)
    counts = {k: ds["status"].count(k) for k in ("ok", "null", "where", "malformed")}
    ds = ds.filter(lambda r: r["status"] in ("ok", "null"), num_proc=num_proc).remove_columns("status")
    print(f"[data] {name}: {len(ds):,} / {n:,} rows" + (f" ({counts['where']:,} filtered by 'where')" if where else ""))
    check_source_rows(name, n, counts)
    return ds


def check_source_rows(name: str, n: int, counts: dict) -> None:
    """Stop when a source is broken instead of silently training on less (or on "None" text).

    Malformed rows (a template field missing, unparsable JSON) are dropped; more than 1 % of them, or
    no row left at all, means the source does not have the expected format. Rows with an empty (null)
    value in a template field are kept as before (the field becomes the text "None"), but more than
    1 % of them stops too.
    """
    if n and counts["ok"] + counts["null"] == 0:
        raise SystemExit(f"[data] {name}: no usable rows ({counts['malformed']:,} malformed, {counts['where']:,} "
                         "filtered by 'where'); check the source's templates and 'where'")
    for kind, what in (("malformed", "could not be formatted (missing field / bad JSON) and were dropped"),
                       ("null", "have an empty (null) value in a template field, which becomes the text 'None'")):
        if counts[kind]:
            msg = f"[data] {name}: {counts[kind]:,} of {n:,} rows {what}"
            if counts[kind] > 0.01 * n:
                raise SystemExit(msg + "; that is more than 1 %, so the source format looks wrong")
            print(msg)


def _clean(ds, dcfg: dict, seed: int):
    """Apply the text-level filters and deduplication.

    Filters (``data.filters`` and ``data.max_chars``): minimum response length,
    maximum prompt+response length in characters, testbench removal,
    sky130 down-sampling (see mlops/data/README.md, "Why these filters"), then
    exact or normalized deduplication keeping the first occurrence.

    Args:
        ds: dataset with ``prompt`` / ``response`` columns.
        dcfg: the ``data`` config section.
        seed: seed for the deterministic sky130 sampling.

    Returns:
        The filtered dataset (order preserved); prints kept/total.
    """
    fcfg, num_proc = dcfg["filters"], dcfg["num_proc"]
    n0 = len(ds)

    def keep(r):
        """True if the row passes the length, testbench and sky130 filters."""
        text = r["prompt"] + "\n" + r["response"]
        if len(r["response"].strip()) < fcfg.get("min_chars", 0):
            return False
        if dcfg.get("max_chars") and len(text) > dcfg["max_chars"]:
            return False
        if fcfg.get("drop_testbenches") and is_testbench(text):
            return False
        if is_stdcell(text) and _stable_unit(text, seed) >= fcfg.get("stdcell_keep_prob", 1.0):
            return False
        return True

    ds = ds.filter(keep, num_proc=num_proc, desc="filter")
    if fcfg.get("dedup", "none") != "none":
        exact = fcfg["dedup"] == "exact"
        keys = ds.map(lambda r: {"k": hashlib.md5((r["prompt"] + "\x00" + r["response"]).encode()).hexdigest()
                                 if exact else normalized_key(r["prompt"] + "\x00" + r["response"])},
                      num_proc=num_proc, desc="dedup keys")["k"]
        _, first = np.unique(np.asarray(keys), return_index=True)
        ds = ds.select(np.sort(first))
    print(f"[data] cleaning kept {len(ds):,} / {n0:,} rows")
    return ds


def local_file_stamps(sources) -> list:
    """(path, size, mtime) of every local source file, so editing a file invalidates the caches.

    Only appended to cache keys when local files are used, so caches of HF-only configs keep their names.
    """
    out = []
    for src in sources or []:
        path = _source_spec(src).get("path")
        if path and Path(path).exists():
            st = Path(path).stat()
            out.append([str(path), st.st_size, int(st.st_mtime)])
    return out


def source_specs(sources) -> list:
    """The full spec of every source (registry entries resolved): what the text caches are keyed by."""
    return [_source_spec(s) for s in sources or []]


def tokenizer_stamp(tokenizer) -> str:
    """Short id of a tokenizer's vocabulary and special tokens (a changed tokenizer must not reuse a cache)."""
    try:
        vocab = tokenizer.backend_tokenizer.to_str()
    except AttributeError:
        vocab = json.dumps(sorted(tokenizer.get_vocab().items()))
    special = [tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, len(tokenizer)]
    return hashlib.md5((vocab + repr(special)).encode()).hexdigest()[:12]


def _hash(obj) -> str:
    """Short stable hash of any JSON-serialisable object (used for cache folder names)."""
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _no_mixture(dcfg: dict) -> None:
    """Stop if a config still sets ``data.mixture`` (dataset mixtures were removed): never train on other data silently."""
    if dcfg.get("mixture"):
        raise SystemExit("data.mixture is no longer supported (dataset mixtures were removed); "
                         "use data.sources, e.g. data.sources='[\"deeprtl\"]'")


def build_text_splits(cfg: dict):
    """Model-independent train / validation text splits (cached).

    load all sources -> clean -> deduplicate -> shuffle(seed) -> subsample ->
    split off ``val_fraction``. Nothing here depends on the tokenizer, so LLaDA
    and the LLaMA baseline get exactly the same rows.

    Args:
        cfg: resolved config (``data`` section and ``seed``).

    Returns:
        ``(train, val)`` datasets with columns ``prompt`` and ``response``.
        Cached in ``<cache_dir>/text_<hash>``.

    Raises:
        SystemExit: the config sets ``data.mixture`` (dataset mixtures were removed).
    """
    from datasets import concatenate_datasets, load_from_disk
    dcfg = cfg["data"]
    _no_mixture(dcfg)
    cache = _text_cache(cfg)
    if cache.exists():
        return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))

    ds = concatenate_datasets([_load_source(_source_spec(s), dcfg["num_proc"]) for s in dcfg["sources"]])
    ds = _clean(ds, dcfg, cfg["seed"]).shuffle(seed=cfg["seed"])
    if dcfg.get("subsample"):
        ds = ds.select(range(min(int(dcfg["subsample"]), len(ds))))
    n_val = max(1, int(len(ds) * dcfg["val_fraction"]))
    if dcfg.get("split_by", "row") == "module":
        train, val = split_by_module(ds, n_val)
    else:                                                         # the last n_val rows (already shuffled)
        split = ds.train_test_split(test_size=n_val, shuffle=False)
        train, val = split["train"], split["test"]
    train.save_to_disk(str(cache / "train"))
    val.save_to_disk(str(cache / "val"))
    return train, val


_MODULE = re.compile(r"\bmodule\s+[A-Za-z_][\w$]*.*?\bendmodule\b", re.S)


def module_key(prompt: str, response: str) -> str:
    """Which module a row is about: the normalized text of the first ``module ... endmodule`` in prompt + response.

    DeepRTL has two tasks per module - code -> description (the code is in the prompt) and description +
    module header -> code (the header in the prompt, the body in the response) - and both give the same key,
    because comments and whitespace are ignored. A row without a module is its own group.
    """
    m = _MODULE.search(_COMMENT.sub(" ", prompt + "\n" + response))
    return normalized_key(m.group(0)) if m else "row:" + normalized_key(prompt + "\x00" + response)


def split_by_module(ds, n_val: int):
    """Train / validation split that keeps every module on one side (``data.split_by = "module"``).

    Rows are grouped by ``module_key``; the groups, in order of first appearance in the (already shuffled)
    rows, are taken from the end until at least ``n_val`` rows are in validation - the same idea as the row
    split, which takes the last ``n_val`` rows, but no module is in both. Row order is kept on both sides.
    """
    keys = [module_key(p, r) for p, r in zip(ds["prompt"], ds["response"])]
    order, size = [], {}
    for k in keys:
        if k not in size:
            order.append(k)
            size[k] = 0
        size[k] += 1
    val_groups, n = set(), 0
    for k in reversed(order):
        if n >= n_val:
            break
        val_groups.add(k)
        n += size[k]
    val_idx = [i for i, k in enumerate(keys) if k in val_groups]
    train_idx = [i for i, k in enumerate(keys) if k not in val_groups]
    print(f"[data] split by module: {len(order):,} modules; {len(val_idx):,} validation rows from "
          f"{len(val_groups):,} modules, none of them in training")
    return ds.select(train_idx), ds.select(val_idx)


# --------------------------------------------------------------------------- tokenization

def make_tokenize_fn(tokenizer, style: str):
    """Build the batched tokenization function for ``datasets.map``.

    Each row becomes ``[BOS] head + prompt + tail | response EOS`` where
    head/tail come from the prompt style (see ``mlops/data/prompts.py``). Rows with an
    empty prompt (raw code) become ``[BOS] response EOS``.

    Args:
        tokenizer: the model's tokenizer.
        style: resolved prompt style ("alpaca", "chat" or "plain").

    Returns:
        A function mapping a batch dict with ``prompt``/``response`` lists to
        ``input_ids`` (list of ids), ``prompt_len`` (number of prompt tokens,
        including BOS and the template) and ``length`` (total tokens).
    """
    head, tail, add_bos = wrap(style, tokenizer)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = tokenizer.eos_token_id

    def fn(batch):
        """Tokenize a batch of rows (see ``make_tokenize_fn``)."""
        out = {"input_ids": [], "prompt_len": [], "length": []}
        for p, r in zip(batch["prompt"], batch["response"]):
            if p:
                p_ids = (bos if add_bos else []) + tokenizer(head + p + tail, add_special_tokens=False)["input_ids"]
            else:
                p_ids = bos
            ids = p_ids + tokenizer(r, add_special_tokens=False)["input_ids"] + [eos]
            out["input_ids"].append(ids)
            out["prompt_len"].append(len(p_ids))
            out["length"].append(len(ids))
        return out
    return fn


def build_datasets(cfg: dict, tokenizer, instruct: bool):
    """Tokenized train / validation datasets for one model (cached).

    Takes the text splits from ``build_text_splits``, wraps them in the prompt
    style, tokenizes, and drops rows longer than ``data.max_length`` tokens
    (never truncates: truncated Verilog teaches broken code).

    Args:
        cfg: resolved config (``data``, ``prompt_style``, ``seed``).
        tokenizer: the model's tokenizer.
        instruct: whether the model is chat-tuned (for ``prompt_style = "auto"``).

    Returns:
        ``(train, val)`` datasets with ``input_ids``, ``prompt_len``, ``length``.
        Cached in ``<cache_dir>/tok_<hash>`` per tokenizer and style.

    Used by: ``training.train``.
    """
    from datasets import load_from_disk
    dcfg = cfg["data"]
    _no_mixture(dcfg)
    style = resolve_style(cfg["prompt_style"], instruct, tokenizer)
    # "mixture": None stays in the key so tokenized caches made while data.mixture existed keep their names
    cache = _tokenized_cache(cfg, tokenizer, style)
    if cache.exists():
        print(f"[data] loading cached dataset {cache}")
        return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))

    splits, provenance = [], {"text_cache": _text_cache(cfg).name, "prompt_style": style,
                              "tokenizer": tokenizer.name_or_path, "tokenizer_stamp": tokenizer_stamp(tokenizer)}
    others = other_tokenizers(cfg, tokenizer, style)
    if others:
        provenance["length_filter_models"] = list(others)
    for name, text in zip(("train", "val"), build_text_splits(cfg)):
        ds = text.map(make_tokenize_fn(tokenizer, style), batched=True, remove_columns=["prompt", "response"],
                      num_proc=dcfg["num_proc"], desc=f"tokenize {name}")
        n = len(ds)
        fits = [length <= dcfg["max_length"] for length in ds["length"]]
        for model, (tok, tok_style) in others.items():         # data.length_filter_models: must fit every one
            lengths = text.map(make_tokenize_fn(tok, tok_style), batched=True, remove_columns=["prompt", "response"],
                               num_proc=dcfg["num_proc"], desc=f"length with {model}")["length"]
            fits = [f and length <= dcfg["max_length"] for f, length in zip(fits, lengths)]
        kept = [i for i, f in enumerate(fits) if f]
        ds = ds.select(kept)
        print(f"[data] {name}: {len(ds):,} rows ({n - len(ds):,} dropped as longer than "
              f"{dcfg['max_length']} tokens" + (f" for this model or {', '.join(others)}" if others else "")
              + f") | style={style}")
        ds.save_to_disk(str(cache / name))
        splits.append(ds)
        # which text rows survived the token-length filter: compare LLaDA's and the baseline's runs
        provenance[name] = {"text_rows": n, "rows": len(kept), "kept_rows_hash": _hash(kept)}
    (cache / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return tuple(splits)


def other_tokenizers(cfg: dict, tokenizer, style: str) -> dict:
    """The tokenizers of ``data.length_filter_models`` (other than the trained model's own), each with the prompt
    style it would use: ``{model name: (tokenizer, style)}``.

    With the same list in a LLaDA config and its baseline (the baseline shares the config), both keep exactly the
    rows that fit ``data.max_length`` tokens for *every* listed model, so they train on the same rows. Empty
    (default): each model drops only the rows too long for its own tokenizer.
    """
    from mlops.loading.model import load_tokenizer
    from mlops.loading.registry import resolve_model
    out, own = {}, (tokenizer_stamp(tokenizer), style)
    for model in cfg["data"].get("length_filter_models") or []:
        spec = resolve_model(model)
        tok = load_tokenizer(spec["hf_id"])
        tok_style = resolve_style(cfg["prompt_style"], spec["instruct"], tok)
        if (tokenizer_stamp(tok), tok_style) != own:         # the trained model itself needs no second pass
            out[model] = (tok, tok_style)
    return out


def _text_cache(cfg: dict) -> Path:
    """Folder of the cached text splits (``build_text_splits``)."""
    dcfg = cfg["data"]
    text_keys = {k: dcfg[k] for k in ("filters", "max_chars", "subsample", "val_fraction")}
    text_keys["sources"] = source_specs(dcfg["sources"])   # a changed template must not reuse the old cache
    if dcfg.get("split_by", "row") != "row":
        text_keys["split_by"] = dcfg["split_by"]
    return Path(dcfg["cache_dir"]) / f"text_{_hash([text_keys, cfg['seed']] + local_file_stamps(dcfg['sources']))}"


def _tokenized_cache(cfg: dict, tokenizer, style: str) -> Path:
    """Folder of the cached tokenized splits (``build_datasets``)."""
    dcfg = cfg["data"]
    key = [{**dcfg, "mixture": None, "sources": source_specs(dcfg["sources"])}, cfg["seed"], tokenizer.name_or_path,
           tokenizer_stamp(tokenizer), style] + local_file_stamps(dcfg["sources"])
    return Path(dcfg["cache_dir"]) / f"tok_{_hash(key)}"


def dataset_provenance(cfg: dict, tokenizer, instruct: bool) -> dict:
    """What ``build_datasets`` produced for this config and tokenizer: text cache, prompt style, tokenizer and,
    per split, rows before / after the token-length filter with a hash of the kept rows ({} for old caches).

    The trainer writes it to ``runs/<run>/data.json``: a LLaDA run and its baseline used the same rows
    exactly when their ``kept_rows_hash`` values agree."""
    path = _tokenized_cache(cfg, tokenizer, resolve_style(cfg["prompt_style"], instruct, tokenizer)) / "provenance.json"
    return json.loads(path.read_text()) if path.exists() else {}

