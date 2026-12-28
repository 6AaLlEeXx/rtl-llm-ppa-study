"""The text-level data preparation (mlops/data/prepare.py): DeepRTL categories, leak removal against the evaluation
designs, the purged similarity split, category sampling, the report, and that old configs keep their caches.

The data is a small DeepRTL-format file written per test: random modules, each in the four DeepRTL tasks
(functional / specs x code2text / text2code), near-copies of some of them, line rows, and a near-copy of a
design of the CircuitNet fixture.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from config import ADDED_SETTINGS, load_config
from embedding.rtl.similarity import jaccard, modules, shingles
from mlops.data.codekeys import row_key
from mlops.data.deeprtl.categories import INSTRUCTIONS
from mlops.data.pipeline import _text_cache, build_text_splits

FIX = Path(__file__).resolve().parent / "fixtures"
INSTR = {v: k for k, v in INSTRUCTIONS.items()}
OPS = ["+", "-", "&", "|", "^"]


def random_module(rng: random.Random, name: str) -> str:
    """A module of ~100 tokens whose signal names and operators are random (unrelated modules: Jaccard ~0)."""
    sig = [f"s{rng.randrange(10**6)}" for _ in range(6)]
    body = "\n".join(f"    assign {sig[i]} = {sig[(i + 1) % 6]} {rng.choice(OPS)} {sig[(i + 2) % 6]} {rng.choice(OPS)} "
                     f"{rng.randrange(256)};" for i in range(3, 6))
    return (f"module {name} (\n    input wire [7:0] {sig[0]}, {sig[1]}, {sig[2]},\n"
            f"    output wire [7:0] {sig[3]}, {sig[4]}, {sig[5]}\n);\n{body}\n"
            f"    always @(posedge {sig[0]}) begin\n        if ({sig[1]}) {sig[2]} <= {sig[3]};\n    end\nendmodule")


def four_rows(mod: str, desc: str) -> list[dict]:
    """The four DeepRTL rows of one module (both categories, both directions)."""
    head, body = mod.split(";", 1)
    rows = []
    for cat in ("functional", "specs"):
        rows.append({"instruction": INSTR[(cat, "code2text")], "input": mod, "output": f"{cat} {desc}"})
        rows.append({"instruction": INSTR[(cat, "text2code")], "input": f"Description: {cat} {desc}\nVerilog code:\n{head};",
                     "output": body})
    return rows


def write_deeprtl(path: Path, n: int = 60, seed: int = 0) -> dict:
    """A DeepRTL-format file; returns what is in it (module texts, near-copy pairs, the CircuitNet copy)."""
    rng = random.Random(seed)
    mods = [random_module(rng, f"m{i}") for i in range(n)]
    rows = [r for i, m in enumerate(mods) for r in four_rows(m, f"module {i} with some function")]
    near = []
    for i in range(0, n, 6):                                   # near-copies: one more line (Jaccard ~0.9)
        copy = mods[i].replace("endmodule", f"    assign extra{i} = 1'b0;\nendmodule").replace(f"m{i} ", f"m{i}_v2 ")
        rows += four_rows(copy, f"copy of {i}")
        near.append((i, copy))
    uart = (FIX / "circuitnet/dataset/RTL/103.uart_tx.clk.v").read_text().replace("// UART transmitter, 8N1", "// a UART")
    uart = uart.replace("module uart_tx", "module my_uart")
    rows += four_rows(uart, "serial transmitter")
    for i in range(10):                                        # line rows
        line = mods[i].split("\n")[6].strip()
        rows.append({"instruction": INSTR[("line_level", "code2text")], "input": line, "output": f"line {i}"})
        rows.append({"instruction": INSTR[("line_level", "text2code")], "input": f"line {i}", "output": line})
    rng.shuffle(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"mods": mods, "near": near, "uart": uart}


def cfg_for(tmp: Path, toy_path: str, *overrides: str) -> dict:
    src = {"registry": "deeprtl", "path": str(tmp / "deeprtl.jsonl")}
    base = ["data.sources=" + json.dumps([src]), 'data.split_by="similarity"', "data.val_fraction=0.2",
            "data.filters.min_chars=0", "data.deeprtl=" + json.dumps({"categories": {"line_level": 0.0}}),
            "data.cross_leak=" + json.dumps({"targets": {"circuitnet": str(FIX / "circuitnet")}})]
    return load_config(toy_path, base + list(overrides))


@pytest.fixture
def deeprtl(toy_cfg):
    path, tmp = toy_cfg
    info = write_deeprtl(tmp / "deeprtl.jsonl")
    return path, tmp, info


def module_set(ds) -> dict:
    return {row_key(p, r, c, d)[0]: row_key(p, r, c, d)[1]
            for p, r, c, d in zip(ds["prompt"], ds["response"], ds["category"], ds["direction"])}


def test_categories_and_line_level_off_by_default(deeprtl):
    path, tmp, _ = deeprtl
    train, val = build_text_splits(cfg_for(tmp, path))
    assert set(train["category"]) | set(val["category"]) == {"functional", "specs"}
    assert set(train["direction"]) == {"code2text", "text2code"}
    report = json.loads((_text_cache(cfg_for(tmp, path)) / "report/report.json").read_text())
    off = next(s for s in report["steps"] if s["step"] == "categories off")
    assert off["removed_per_category"] == {"line_level": 20}


def test_cross_leak_removes_the_circuitnet_copy_with_its_whole_module_group(deeprtl):
    path, tmp, info = deeprtl
    cfg = cfg_for(tmp, path)
    train, val = build_text_splits(cfg)
    texts = train["prompt"] + train["response"] + val["prompt"] + val["response"]
    assert not any("my_uart" in t or "serial transmitter" in t for t in texts)      # all four rows, both directions
    pairs = (_text_cache(cfg) / "report/cross_leak_pairs.csv").read_text().splitlines()
    assert len(pairs) == 2 and ",circuitnet,103_uart_tx," in pairs[1]
    off = build_text_splits(cfg_for(tmp, path, "data.cross_leak.targets={}"))
    assert any("my_uart" in t for d in off for t in d["prompt"])


def test_missing_cross_leak_target_stops(deeprtl):
    path, tmp, _ = deeprtl
    with pytest.raises(SystemExit, match="does not exist"):
        build_text_splits(cfg_for(tmp, path, "data.cross_leak.targets=" + json.dumps({"cn": str(tmp / "nope")})))


def test_similarity_split_leaves_no_near_copy_of_a_validation_module_in_training(deeprtl):
    path, tmp, info = deeprtl
    cfg = cfg_for(tmp, path)
    train, val = build_text_splits(cfg)
    tr, va = module_set(train), module_set(val)
    assert not set(tr) & set(va)                                # every module group on one side
    sh = lambda m: shingles(modules(m, 0)[0][1])                # noqa: E731
    for v in va.values():
        assert all(jaccard(sh(v), sh(t)) < 0.8 for t in tr.values())
    # the purge did happen: some near-copy pair had one module in validation, so the other left training
    near_keys = {row_key("i\n\n" + m, "", "functional", "code2text")[0] for _, m in info["near"]}
    orig_keys = {row_key("i\n\n" + info["mods"][i], "", "functional", "code2text")[0] for i, _ in info["near"]}
    assert (near_keys | orig_keys) & set(va)
    report = json.loads((_text_cache(cfg) / "report/report.json").read_text())
    step = next(s for s in report["steps"] if s["step"].startswith("split"))
    assert step["purged_groups"] >= 1 and step["purged_rows"] == 4 * step["purged_groups"]


def test_category_sampling_applies_to_training_only(deeprtl):
    path, tmp, _ = deeprtl
    full_tr, full_va = build_text_splits(cfg_for(tmp, path))
    half_tr, half_va = build_text_splits(cfg_for(tmp, path, "data.deeprtl.categories.specs=0.5"))
    assert half_va["prompt"] == full_va["prompt"]               # validation unsampled
    n = sum(c == "specs" for c in full_tr["category"])
    assert sum(c == "specs" for c in half_tr["category"]) == round(n / 2)
    assert sum(c == "functional" for c in half_tr["category"]) == sum(c == "functional" for c in full_tr["category"])
    mix = build_text_splits(cfg_for(tmp, path, "data.deeprtl.mix_share=" + json.dumps({"functional": 0.25, "specs": 0.75}),
                                    "data.deeprtl.categories.functional=1.0"))[0]
    f, s = (sum(c == k for c in mix["category"]) for k in ("functional", "specs"))
    assert abs(f / (f + s) - 0.25) < 0.02


@pytest.mark.parametrize("setting, message", [
    ({"categories": {"lines": 1.0}}, "unknown setting"),
    ({"categories": {"specs": 1.5}}, "fraction in"),
    ({"mix_share": {"functional": 0.5, "specs": 0.4}}, "sum to 1"),
    ({"mix_share": {"functional": 1.0}}, "disagree"),
    ({"curriculum": ["functional"]}, "exactly once"),
    ({"replay": 0.2}, "no curriculum"),
])
def test_bad_deeprtl_settings_stop(deeprtl, setting, message):
    path, tmp, _ = deeprtl
    with pytest.raises((SystemExit, ValueError), match=message):
        build_text_splits(cfg_for(tmp, path, "data.deeprtl=" + json.dumps({"categories": {"line_level": 0.0}, **setting})))


def test_unknown_instruction_stops(deeprtl):
    path, tmp, _ = deeprtl
    with open(tmp / "deeprtl.jsonl", "a") as f:
        f.write(json.dumps({"instruction": "Translate this code.", "input": "module a; endmodule", "output": "x"}) + "\n")
    with pytest.raises(SystemExit, match="unknown instruction"):
        build_text_splits(cfg_for(tmp, path))


def test_deeprtl_settings_without_a_deeprtl_source_stop(toy_cfg):
    with pytest.raises(SystemExit, match="no source is DeepRTL"):
        build_text_splits(load_config(toy_cfg[0], ["data.deeprtl.categories.specs=0.5"]))


def test_old_configs_keep_their_cache_names(toy_cfg):
    """A config without the new data settings and one with them at their old value share the text cache."""
    cfg = load_config(toy_cfg[0])
    old = json.loads(json.dumps(cfg))
    for k in ("deeprtl", "cross_leak", "split_threshold", "split_min_tokens"):
        old["data"].pop(k)
    assert _text_cache(cfg) == _text_cache(old)
    assert ADDED_SETTINGS["data.cross_leak"]["targets"] == {}


def test_resume_compares_added_settings_at_their_old_value(toy_cfg):
    from mlops.training.trainer import resume_conflicts
    cfg = load_config(toy_cfg[0])
    saved = json.loads(json.dumps(cfg))
    for k in ("deeprtl", "cross_leak"):
        saved["data"].pop(k)
    assert resume_conflicts(saved, cfg) == []
    new = load_config(toy_cfg[0], ["data.cross_leak.targets=" + json.dumps({"cn": str(FIX / "circuitnet")})])
    assert any(c.startswith("data.cross_leak.targets") for c in resume_conflicts(saved, new))


def test_legacy_preset_has_the_old_data_settings():
    """legacy_extended.json: the data settings of the `extended` branch, so old text caches are found again."""
    cfg = load_config("legacy_extended.json")
    d = cfg["data"]
    assert (d["val_fraction"], d["split_by"], d["filters"]["min_chars"]) == (0.01, "row", 32)
    old = json.loads(json.dumps(cfg))
    for k in ("deeprtl", "cross_leak", "split_threshold", "split_min_tokens"):
        old["data"].pop(k)
    assert _text_cache(cfg) == _text_cache(old)


def test_rows_without_a_regular_module_are_still_grouped_and_compared(toy_cfg):
    """DeepRTL code is read from where the dataset puts it: code cut before ``endmodule`` and a text2code
    row whose header is the placeholder ``module header`` are grouped / purged like any other."""
    from mlops.data.split import similarity_split
    rng = random.Random(1)
    mod = random_module(rng, "\\escaped$name ")
    cut = mod.replace("endmodule", "")                                   # no endmodule at all
    rows = four_rows(cut, "cut module")
    keys = {row_key(r["instruction"] + "\n\n" + r["input"], r["output"], "functional", d)[0]
            for r, d in zip(rows, ["code2text", "text2code"] * 2)}
    assert len(keys) == 1 and next(iter(keys)).startswith("m:")
    # a text2code row with a placeholder header is a near-copy of the real module: one of them must go
    big = mod.replace("endmodule", "\n".join(ln for n in "wxyz" for ln in random_module(rng, n).split("\n")[4:7]) + "\nendmodule")
    mod = big                                                            # a long body: the header is ~10 % of it
    head, body = mod.split(";", 1)
    k1, c1 = row_key("i\n\n" + mod, "d", "specs", "code2text")
    k2, c2 = row_key("i\n\nDescription: d\nVerilog code:\nmodule header", body, "specs", "text2code")
    assert k1 != k2
    others = [row_key("i\n\n" + random_module(rng, f"o{i}"), "d", "specs", "code2text") for i in range(30)]
    ks, cs = [k1, k2] + [k for k, _ in others], [c1, c2] + [c for _, c in others]
    for seed in range(40):                                               # whichever of the two lands in validation
        tr, va, drop, rep, _ = similarity_split(ks, cs, 0.1, 0.8, 30, seed)
        if (0 in va) != (1 in va):
            assert (1 if 0 in va else 0) in drop
            break
    else:
        raise AssertionError("the pair never straddled the split")


def test_text2code_row_without_the_code_marker_stops():
    with pytest.raises(SystemExit, match="Verilog code"):
        row_key("i\n\nDescription: d. module a(input b);", "endmodule", "functional", "text2code")


def test_mix_share_of_a_category_without_rows_stops(deeprtl):
    path, tmp, _ = deeprtl
    rows = [json.loads(x) for x in (tmp / "deeprtl.jsonl").read_text().splitlines()]
    keep = [r for r in rows if INSTRUCTIONS[r["instruction"]][0] != "specs"]
    (tmp / "deeprtl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    with pytest.raises(SystemExit, match="no training rows of"):
        build_text_splits(cfg_for(tmp, path, "data.deeprtl=" + json.dumps(
            {"categories": {"line_level": 0.0}, "mix_share": {"functional": 0.5, "specs": 0.5}})))


def test_interrupted_build_leaves_no_cache(deeprtl, monkeypatch):
    import datasets
    path, tmp, _ = deeprtl
    cfg = cfg_for(tmp, path)
    real = datasets.Dataset.save_to_disk
    calls = []

    def failing(self, *a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(self, *a, **k)
    monkeypatch.setattr(datasets.Dataset, "save_to_disk", failing)
    with pytest.raises(KeyboardInterrupt):
        build_text_splits(cfg)
    assert not _text_cache(cfg).exists()
    monkeypatch.setattr(datasets.Dataset, "save_to_disk", real)
    train, val = build_text_splits(cfg)                                   # and the next build is complete
    assert len(train) and len(val) and (_text_cache(cfg) / "report/report.md").exists()


def test_extends_accepts_a_list(tmp_path):
    p = tmp_path / "mine.json"
    p.write_text(json.dumps({"extends": ["legacy_extended.json", "llada_instruct.json"], "run_name": "mine"}))
    cfg = load_config(p)
    assert cfg["model"]["name"] == "llada-8b-instruct" and cfg["data"]["split_by"] == "row" and cfg["run_name"] == "mine"


def test_used_category_missing_from_validation_stops(deeprtl):
    path, tmp, _ = deeprtl
    with pytest.raises(SystemExit, match="validation has no rows of"):
        build_text_splits(cfg_for(tmp, path, "data.deeprtl.categories.line_level=1.0", "data.val_fraction=0.02"))


def test_a_local_deeprtl_copy_must_be_declared(tmp_path):
    """A local DeepRTL file given only by ``path`` would skip data.deeprtl (line rows kept by default): stop and
    say how to declare it; declared, or with the selection off, it loads."""
    from datasets import Dataset

    from mlops.data.prepare import UndeclaredDeepRTL, check_undeclared_deeprtl
    from mlops.data.deeprtl import DEFAULTS, INSTRUCTIONS
    rows = Dataset.from_dict({"prompt": [f"{i}\n\nmodule a; endmodule" for i in list(INSTRUCTIONS)[:4]], "response": ["x"] * 4})
    spec = {"path": str(tmp_path / "deeprtl.jsonl"), "prompt": "{instruction}\n\n{input}", "response": "{output}"}
    with pytest.raises(UndeclaredDeepRTL, match='"registry": "deeprtl"'):
        check_undeclared_deeprtl(rows, spec, {"deeprtl": DEFAULTS})    # default data.deeprtl: line rows off
    check_undeclared_deeprtl(rows, {**spec, "registry": "deeprtl"}, {"deeprtl": DEFAULTS})
    check_undeclared_deeprtl(rows, spec, {"deeprtl": None})
    check_undeclared_deeprtl(rows, spec, {"deeprtl": {"categories": {"line_level": 1.0, "functional": 1.0, "specs": 1.0}}})
