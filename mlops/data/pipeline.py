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

    load -> format -> category -> filter + dedup -> leak removal -> shuffle -> subsample -> split
         -> category sampling          (prepare.py; report in <cache>/text_<hash>/report/)
         -> wrap in the prompt style -> tokenize -> drop rows > max_length tokens

Both stages are cached under ``data.cache_dir``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import string
from pathlib import Path


from .deeprtl.categories import module_text
from .prepare import legacy_view, text_key_additions
from .prompts import resolve_style, wrap
from .registry import DATASET_REGISTRY

# cleaning rules (textrules.py)

from .textrules import _COMMENT, _stable_unit, is_stdcell, is_testbench, normalized_key  # noqa: E402,F401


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


# loading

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
    if getattr(tokenizer, "response_end_id", None) is not None:      # only then: older stamps stay as they were
        special.append(("end", tokenizer.response_end_id))
    return hashlib.md5((vocab + repr(special)).encode()).hexdigest()[:12]


def _hash(obj) -> str:
    """Short stable hash of any JSON-serialisable object (used for cache folder names)."""
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _building(cache: Path) -> Path:
    """An empty temporary folder next to ``cache`` to build it in: a cache folder is complete or absent, so
    an interrupted build never leaves a half-written folder that later "exists"."""
    tmp = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return tmp


def _built(tmp: Path, cache: Path) -> None:
    """Move a finished build into place (another process may have finished the same cache first)."""
    try:
        tmp.rename(cache)
    except OSError:
        if not cache.exists():
            raise
        shutil.rmtree(tmp, ignore_errors=True)


def _no_mixture(dcfg: dict) -> None:
    """Stop if a config still sets ``data.mixture`` (dataset mixtures were removed): never train on other data silently."""
    if dcfg.get("mixture"):
        raise SystemExit("data.mixture is no longer supported (dataset mixtures were removed); "
                         "use data.sources, e.g. data.sources='[\"deeprtl\"]'")


def build_text_splits(cfg: dict):
    """Model-independent train / validation text splits (cached).

    The steps are in ``prepare.py`` (load, categories, filters + dedup, leak removal, shuffle, subsample,
    split, category sampling); what each removed is written to ``<cache>/report/``. Nothing here depends
    on the tokenizer, so a diffusion LM and its causal partner get exactly the same rows.

    Args:
        cfg: resolved config (``data`` section and ``seed``).

    Returns:
        ``(train, val)`` datasets with columns ``prompt``, ``response`` (and ``category``, ``direction`` in
        caches made since categories exist).
        Cached in ``<cache_dir>/text_<hash>``.

    Raises:
        SystemExit: the config sets ``data.mixture`` (dataset mixtures were removed).
    """
    from datasets import load_from_disk

    from .prepare import prepare
    dcfg = cfg["data"]
    _no_mixture(dcfg)
    cache = _text_cache(cfg)
    if cache.exists():
        return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))
    train, val, report = prepare(cfg, _load_source, _source_spec)
    tmp = _building(cache)
    report.write(tmp / "report")
    train.save_to_disk(str(tmp / "train"))
    val.save_to_disk(str(tmp / "val"))
    _built(tmp, cache)
    return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))


def module_key(prompt: str, response: str) -> str:
    """Which module a row is about: the normalized text of the first ``module ... endmodule`` declaration in
    prompt + response (``deeprtl.categories.module_text``).

    DeepRTL has two tasks per module - code -> description (the code is in the prompt) and description +
    module header -> code (the header in the prompt, the body in the response) - and both give the same key,
    because comments and whitespace are ignored. A row without a module is its own group.

    The split itself (``data.split_by = "module"``) is ``split.similarity_split`` without the purge. Until the
    text cache key carried ``module_grouping: 2``, this key matched the words "module head, complete" of
    DeepRTL's text2code instruction, so those rows were not grouped with their module; such caches are not reused.
    """
    m = module_text(prompt, response)
    return normalized_key(m) if m else "row:" + normalized_key(prompt + "\x00" + response)


# tokenization

def _token_char_spans(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """``(ids, [(start, end)] per token)`` of ``text`` (no special tokens added), offsets in characters.

    Fast tokenizers report offsets themselves. Slow byte-level BPE tokenizers (Dream's ``DreamTokenizer``, a
    copy of Qwen2's) do not; their tokens map to bytes one character per byte (``byte_decoder``), so the
    offsets are counted in bytes and turned into characters. Any other tokenizer stops: code spans cannot be
    located reliably.
    """
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]
    decoder = getattr(tokenizer, "byte_decoder", None)
    if decoder is None:
        raise ValueError(f"{tokenizer.name_or_path}: objective.loss_scope = 'code&response' needs a fast tokenizer or a "
                         "byte-level BPE one to locate the code tokens; use 'full' or 'response'")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    added = {i: t.content for i, t in getattr(tokenizer, "added_tokens_decoder", {}).items()}
    raw = text.encode("utf-8")
    char_of_byte, c = [], 0                                   # character index of every byte position
    for ch in text:
        char_of_byte += [c] * len(ch.encode("utf-8"))
        c += 1
    char_of_byte.append(len(text))
    spans, pos = [], 0
    for i, piece in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        n = len(added[i].encode("utf-8")) if i in added else len(bytes(decoder[ch] for ch in piece))
        spans.append((char_of_byte[pos], char_of_byte[min(pos + n, len(raw))]))
        pos += n
    if pos != len(raw):
        raise RuntimeError(f"{tokenizer.name_or_path}: token bytes ({pos}) do not add up to the text ({len(raw)}); "
                           "cannot locate code tokens")
    return ids, spans


def _span_tokens(spans: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """The first and one-past-last token overlapping characters [start, end) (an empty-offset token counts by
    its position, so whitespace inside the code is code)."""
    inside = [k for k, (s, e) in enumerate(spans) if (s < end and e > start) or (s == e and start <= s < end)]
    return (inside[0], inside[-1] + 1) if inside else (0, 0)


def make_tokenize_fn(tokenizer, style: str, code_spans: bool = False):
    """Build the batched tokenization function for ``datasets.map``.

    Each row becomes ``[BOS] head + prompt + tail | response EOS`` (in the chat style EOS is the registry's
    ``end_token`` when the model has one, e.g. <|im_end|> for DiffuCoder-Instruct) where
    head/tail come from the prompt style (see ``mlops/data/prompts.py``). Rows with an
    empty prompt (raw code) become ``[BOS] response EOS``.

    Args:
        tokenizer: the model's tokenizer.
        style: resolved prompt style ("alpaca", "chat" or "plain").

        code_spans: also return ``code_start`` / ``code_end``, the token range of the module code inside the
            prompt (``codekeys.prompt_code_span``; 0, 0 when there is none), for ``loss_scope = "code&response"``.
            The rows need ``category`` / ``direction`` (rows without them are read as non-DeepRTL rows). The
            token ids are the same as without it.

    Returns:
        A function mapping a batch dict with ``prompt``/``response`` lists to
        ``input_ids`` (list of ids), ``prompt_len`` (number of prompt tokens,
        including BOS and the template) and ``length`` (total tokens).
    """
    from .codekeys import prompt_code_span
    head, tail, add_bos = wrap(style, tokenizer)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = tokenizer.eos_token_id
    if style == "chat" and getattr(tokenizer, "response_end_id", None) is not None:
        eos = tokenizer.response_end_id        # the model's own end of a response (registry end_token)

    def fn(batch):
        """Tokenize a batch of rows (see ``make_tokenize_fn``)."""
        out = {"input_ids": [], "prompt_len": [], "length": []}
        if code_spans:
            out["code_start"], out["code_end"] = [], []
            n = len(batch["prompt"])
            cats, dirs = batch.get("category") or ["other"] * n, batch.get("direction") or [""] * n
        for k, (p, r) in enumerate(zip(batch["prompt"], batch["response"])):
            lead = bos if add_bos else []
            span = (0, 0)
            if p and code_spans:
                body, offsets = _token_char_spans(tokenizer, head + p + tail)
                chars = prompt_code_span(p, r, cats[k], dirs[k])
                if chars is not None:
                    s, e = _span_tokens(offsets, len(head) + chars[0], len(head) + chars[1])
                    if e > s:
                        span = (len(lead) + s, len(lead) + e)
                p_ids = lead + body
            elif p:
                p_ids = lead + tokenizer(head + p + tail, add_special_tokens=False)["input_ids"]
            else:
                p_ids = bos
            ids = p_ids + tokenizer(r, add_special_tokens=False)["input_ids"] + [eos]
            out["input_ids"].append(ids)
            out["prompt_len"].append(len(p_ids))
            out["length"].append(len(ids))
            if code_spans:
                out["code_start"].append(span[0])
                out["code_end"].append(span[1])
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
    code_spans = (cfg.get("objective") or {}).get("loss_scope") == "code&response"
    cache = _tokenized_cache(cfg, tokenizer, style)
    if cache.exists():
        print(f"[data] loading cached dataset {cache}")
        return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))

    tmp = _building(cache)
    provenance = {"text_cache": _text_cache(cfg).name, "prompt_style": style,
                              "tokenizer": tokenizer.name_or_path, "tokenizer_stamp": tokenizer_stamp(tokenizer)}
    others = other_tokenizers(cfg, tokenizer, style)
    if others:
        provenance["length_filter_models"] = list(others)
    for name, text in zip(("train", "val"), build_text_splits(cfg)):
        ds = text.map(make_tokenize_fn(tokenizer, style, code_spans), batched=True, remove_columns=["prompt", "response"],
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
        ds.save_to_disk(str(tmp / name))
        # which text rows survived the token-length filter: compare LLaDA's and the baseline's runs
        provenance[name] = {"text_rows": n, "rows": len(kept), "kept_rows_hash": _hash(kept)}
    (tmp / "provenance.json").write_text(json.dumps(provenance, indent=2))
    _built(tmp, cache)
    return load_from_disk(str(cache / "train")), load_from_disk(str(cache / "val"))


def other_tokenizers(cfg: dict, tokenizer, style: str) -> dict:
    """The tokenizers of ``data.length_filter_models`` (other than the trained model's own), each with the prompt
    style it would use: ``{model name: (tokenizer, style)}``.

    With the same list in a LLaDA config and its baseline (the baseline shares the config), both keep exactly the
    rows that fit ``data.max_length`` tokens for *every* listed model, so they train on the same rows. Empty
    (default): each model drops only the rows too long for its own tokenizer.
    """
    from mlops.loading.model import tokenizer_of
    from mlops.loading.registry import resolve_model
    out, own = {}, (tokenizer_stamp(tokenizer), style)
    for model in cfg["data"].get("length_filter_models") or []:
        spec = resolve_model(model)
        tok = tokenizer_of(cfg, model)                       # model.path / baseline.path when configured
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
    text_keys.update(text_key_additions(dcfg))            # settings added later: only when not at their old value
    return Path(dcfg["cache_dir"]) / f"text_{_hash([text_keys, cfg['seed']] + local_file_stamps(dcfg['sources']))}"


def _tokenized_cache(cfg: dict, tokenizer, style: str) -> Path:
    """Folder of the cached tokenized splits (``build_datasets``)."""
    dcfg = cfg["data"]
    key = [{**legacy_view(dcfg), "mixture": None, "sources": source_specs(dcfg["sources"])}, cfg["seed"], tokenizer.name_or_path,
           tokenizer_stamp(tokenizer), style] + local_file_stamps(dcfg["sources"])
    if (cfg.get("objective") or {}).get("loss_scope") == "code&response":   # rows with code spans (others: old keys)
        key.append("code_spans")
    return Path(dcfg["cache_dir"]) / f"tok_{_hash(key)}"


def dataset_provenance(cfg: dict, tokenizer, instruct: bool) -> dict:
    """What ``build_datasets`` produced for this config and tokenizer: text cache, prompt style, tokenizer and,
    per split, rows before / after the token-length filter with a hash of the kept rows ({} for old caches).

    The trainer writes it to ``runs/<run>/data.json``: a LLaDA run and its baseline used the same rows
    exactly when their ``kept_rows_hash`` values agree."""
    path = _tokenized_cache(cfg, tokenizer, resolve_style(cfg["prompt_style"], instruct, tokenizer)) / "provenance.json"
    return json.loads(path.read_text()) if path.exists() else {}

