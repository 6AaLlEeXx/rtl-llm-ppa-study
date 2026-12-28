"""The commands end to end: cli.py embed (designs, CircuitNet), experiments, leakage, simple features.

What must hold: design vectors are exactly the documented combinations of their own chunks; output
folders are where the docs say and never mix fine-tuned with pre-trained or one model with another;
CircuitNet labels are read correctly, packages resume, near-duplicates merge with mean labels; finished
experiment variants are reused only when made with the same weights, settings and designs.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys

import numpy as np
import pytest

from config import load_config
from embedding.pipelines.circuitnet import LABELS, build_index, folder_name, load_packages, read_labels

from conftest import FIX, ROOT

DESIGNS = sorted(p.name for p in (FIX / "designs").iterdir())
CN = str(FIX / "circuitnet")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# cli.py embed (designs)

def test_embed_designs(trained_run, cli):
    path, run = trained_run
    cli("embed", path)
    out = run.parents[1] / "emb" / "toy" / "toy"
    d, c = np.load(out / "design_embeddings.npz"), np.load(out / "chunk_embeddings.npz")
    meta = json.loads((out / "meta.json").read_text())
    assert list(d["names"]) == DESIGNS and meta["config"]["run_name"] == "toy"
    assert meta["weights"]["checkpoint"] == str(run / "final") and meta["weights"]["run"]["step"] == 4   # final/ first
    assert meta["designs"]["fifo"]["files"] == ["fifo.v"]                 # the identical copy in include/ is skipped
    assert meta["designs"]["alu"]["top"] == "alu_top"
    vecs = c["embeddings"]
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5)       # rtl.normalize_chunks
    for i, name in enumerate(DESIGNS):                                     # each design from its own chunks only
        sel = c["design_index"] == i
        t = c["n_tokens"][sel]
        np.testing.assert_allclose(d["mean"][i], unit(vecs[sel].mean(0)), atol=1e-6)
        np.testing.assert_allclose(d["tokens"][i], unit((vecs[sel] * (t / t.sum())[:, None]).sum(0)), atol=1e-6)
        np.testing.assert_allclose(d["yosys"][i], d["tokens"][i], atol=1e-6)   # Yosys off: falls back to tokens
        assert meta["designs"][name]["n_chunks"] == sel.sum() and not d["yosys_ok"][i]
    assert c["design_index"].tolist() == sorted(c["design_index"].tolist())


def test_embed_folders_never_mix(trained_run, cli, toy_coder):
    path, run = trained_run
    emb = run.parents[1] / "emb"
    cli("embed", path, "--pretrained", "--only", "counter")
    assert (emb / "diffusion-pretrained/toy/design_embeddings.npz").exists()
    cli("embed", path, "--model", "llama", "--pretrained", "--only", "counter")
    assert (emb / "causal-pretrained/toy/design_embeddings.npz").exists()
    cli("embed", path, f"model.name={toy_coder}", "model.family=auto", "--only", "counter")
    assert (emb / "coder/toy/design_embeddings.npz").exists()             # inference-only: named after the model
    with pytest.raises(SystemExit, match="no trained weights"):
        cli("embed", path, "--model", "llama", "--only", "counter")      # the LLaMA run was never trained here


def test_embed_flag_errors(session_cfg, cli):
    path, _ = session_cfg
    with pytest.raises(SystemExit, match="only apply to --circuitnet"):
        cli("embed", path, "--dedup")
    with pytest.raises(SystemExit, match="only apply to embed"):
        cli("train", path, "--pretrained")


# CircuitNet

def test_circuitnet_labels():
    labels = read_labels(FIX / "circuitnet/dataset/Final/102_fifo")
    power, wns, tns, max_at, n_end, n_cells = labels
    assert LABELS == ["power_total", "wns", "tns", "max_at", "n_endpoints", "n_cells"]
    assert power == pytest.approx(1.75) and wns == pytest.approx(-0.3) and tns == pytest.approx(-0.6)
    assert max_at == pytest.approx(1.4) and n_end == 3 and n_cells == 4 + 6       # "N/A" slack is not an endpoint


def test_circuitnet_index_follows_the_folder(tmp_path):
    root = tmp_path / "cn"
    shutil.copytree(CN, root)
    assert [s["id"] for s in build_index(root, tmp_path / "cache")] == ["101_counter", "102_fifo", "103_uart_tx",
                                                                       "104_mac", "205_counter"]
    shutil.rmtree(root / "dataset/Final/104_mac")
    assert len(build_index(root, tmp_path / "cache")) == 4                 # not the stale cached index


def test_circuitnet_embed_resume_and_settings(trained_run, cli):
    path, run = trained_run
    out = run.parents[1] / "emb" / "toy" / "circuitnet" / "toy"
    cli("embed", path, "--circuitnet", CN, "--limit", "2", "--package-size", "1")
    X, y, ids, names = load_packages(out)
    assert X.shape[0] == 2 and len(set(ids)) == 2 and names == LABELS
    cli("embed", path, "--circuitnet", CN, "--package-size", "1")         # resume: adds the other 3
    X2, y2, ids2, _ = load_packages(out)
    assert ids2[:2] == ids and len(ids2) == 5 and np.array_equal(X2[:2], X)
    index = {s["id"]: s["labels"] for s in build_index(FIX / "circuitnet", run.parents[1] / "cache")}
    assert all(np.allclose(y2[k], index[i]) for k, i in enumerate(ids2))
    meta = json.loads((out / "meta.json").read_text())
    assert meta["weights"]["weights"] == "final" and meta["weights"]["run"]["name"] == "toy"
    assert meta["fingerprint"]["weights"] == meta["weights"]["weights_stamp"]      # the fingerprint is unchanged
    with pytest.raises(SystemExit, match="other settings"):
        cli("embed", path, "--circuitnet", CN, "--out", str(out), "embedding.layers=[0.5]")
    cli("embed", path, "--circuitnet", CN, "embedding.layers=[0.5]", "--limit", "1")
    assert (out.parent / "toy__layers=0.5" / "manifest.jsonl").exists()


def test_circuitnet_dedup_merges_copies(trained_run, cli):
    path, run = trained_run
    cli("embed", path, "--circuitnet", CN, "--dedup", "--out", str(run.parents[1] / "cn_dedup"))
    X, y, ids, _ = load_packages(run.parents[1] / "cn_dedup")
    assert len(ids) == 4 and ("101_counter" in ids) != ("205_counter" in ids)
    index = {s["id"]: np.array(s["labels"]) for s in build_index(FIX / "circuitnet", run.parents[1] / "cache")}
    kept = "101_counter" if "101_counter" in ids else "205_counter"
    np.testing.assert_allclose(y[ids.index(kept)], (index["101_counter"] + index["205_counter"]) / 2)


def test_circuitnet_folder_names():
    assert folder_name(load_config("llada_instruct.json")) == "llada_instruct"
    assert folder_name(load_config("llada_instruct.json", ["embedding.layers=[0.5]", "model.path=/x", "run_name=r"])) \
        == "llada_instruct__layers=0.5"


# experiments

def test_experiments_reuse_only_matching_results(trained_run, cli):
    path, run = trained_run
    root = run.parents[1] / "emb" / "experiments" / "inhouse" / "toy" / "no_reasoning"
    cli("experiments", "no_reasoning", path, "--variants", "01,05", "--only", "counter,fifo")
    index = json.loads((root / "experiment.json").read_text())
    assert [r["status"] for r in index["results"]] == ["done", "done"]
    alld = np.load(root / "all_designs.npz")
    assert list(alld["names"]) == ["counter", "fifo"] and "01_answer_ppa__tokens" in alld.files
    first = (root / "01_answer_ppa/design_embeddings.npz").read_bytes()
    cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter,fifo")     # reused
    assert (root / "01_answer_ppa/design_embeddings.npz").read_bytes() == first
    with pytest.raises(SystemExit, match="other selected_designs"):
        cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter")
    with pytest.raises(SystemExit, match="other embedding"):
        cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter,fifo", "embedding.layers=[0.5]")
    cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter", "--force")
    assert list(np.load(root / "01_answer_ppa/design_embeddings.npz")["names"]) == ["counter"]
    cli("inhouse_exps", "no_reasoning", path, "--variants", "01", "--only", "counter")          # old name
    cli("experiment", "no_reasoning", path, "--variants", "01", "--only", "counter")


def test_experiments_models_and_skips(trained_run, cli, toy_coder):
    path, run = trained_run
    exps = run.parents[1] / "emb" / "experiments" / "inhouse"
    cli("experiments", "no_reasoning", path, "--model", toy_coder, "--variants", "01,11", "--only", "counter")
    res = json.loads((exps / "coder/no_reasoning/experiment.json").read_text())["results"]
    assert res[0]["status"] == "done" and res[1]["status"].startswith("skipped")
    cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01", "--only", "counter")
    assert (exps / "diffusion-pretrained/no_reasoning/01_answer_ppa/design_embeddings.npz").exists()
    with pytest.raises(SystemExit, match="was trained on"):
        cli("experiments", "no_reasoning", path, "--model", str(FIX / "toy" / "causal"), "--only", "counter")


def test_experiments_new_variants_and_old_results(trained_run, cli):
    """The raw-code and fine-tuning-format jobs run next to the old ones; results written before
    ``raw_code`` existed and while reasoning / comments existed (their fingerprint holds ``mode``,
    ``reasoning``, ``comments`` and no ``raw_code``) are reused, not recomputed or refused."""
    path, run = trained_run
    root = run.parents[1] / "emb" / "experiments" / "inhouse" / "toy" / "no_reasoning_new"
    cli("experiments", "no_reasoning", path, "--variants", "01,17,20,23,29", "--only", "counter,fifo", "--out", str(root))
    res = {r["name"]: r for r in json.loads((root / "experiment.json").read_text())["results"]}
    assert all(r["status"] == "done" for r in res.values()), res
    meta = json.loads((root / "23_deeprtl_boiler_answer/meta.json").read_text())
    # 3 chunks: counter, and fifo split in two; the second part has no "module" header -> opening without the name
    assert meta["openings_without_module"] == {"chunks": 1, "of": 3}
    raw = np.load(root / "17_raw_code_mean/design_embeddings.npz")
    assert raw["tokens"].shape == np.load(root / "01_answer_ppa/design_embeddings.npz")["tokens"].shape
    # as written by the code before this change: old settings in the fingerprint, no raw_code
    for name in ("01_answer_ppa", "17_raw_code_mean"):
        m = json.loads((root / name / "meta.json").read_text())
        e = m["fingerprint"]["embedding"]
        e.update(mode="direct", reasoning={"gen_length": 192, "snapshots": 0},
                 comments={"enabled": False, "strip_existing": False})
        if name == "01_answer_ppa":
            e.pop("raw_code")
        (root / name / "meta.json").write_text(json.dumps(m))
    before = (root / "01_answer_ppa/design_embeddings.npz").read_bytes()
    cli("experiments", "no_reasoning", path, "--variants", "01,17", "--only", "counter,fifo", "--out", str(root))
    assert (root / "01_answer_ppa/design_embeddings.npz").read_bytes() == before            # reused
    m = json.loads((root / "01_answer_ppa/meta.json").read_text())
    m["fingerprint"]["embedding"]["mode"] = "reason"                                        # a really different result
    (root / "01_answer_ppa/meta.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="other embedding"):
        cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter,fifo", "--out", str(root))


def test_cache_fingerprint_keeps_old_cache_keys():
    """ppa_kernel caches are keyed on a hash of the vectors' settings; the keys recorded by the code before
    raw_code was added and reasoning / comments were removed must stay the same (values from that code)."""
    from embedding.pipelines.designs import cache_fingerprint
    from ppa_kernel.run.store import fingerprint
    for ov, key in (([], "9199a0d663a35a07"), (['embedding.pooling=["code_mean"]', "embedding.layers=[0.5]"], "e14eba1df1089153"),
                    (["embedding.answer_fields.enabled=true"], "f3d208b9233afcab")):
        assert fingerprint(cache_fingerprint(load_config("llada_instruct.json", ov), None)) == key
    raw = load_config("llada_instruct.json", ["embedding.raw_code=true", 'embedding.pooling=["code_mean"]'])
    assert fingerprint(cache_fingerprint(raw, None)) != "9199a0d663a35a07"


def test_comparable_embedding():
    from embedding.pipelines.designs import changed_settings
    new = load_config("llada_instruct.json")["embedding"]
    old = {**{k: v for k, v in new.items() if k != "raw_code"}, "mode": "direct", "reasoning": {"snapshots": 2},
           "comments": {"enabled": False, "strip_existing": False}}
    assert changed_settings({"embedding": old}, {"embedding": new}) == []
    assert changed_settings({"embedding": {**old, "mode": "reason"}}, {"embedding": new}) == ["embedding"]
    assert changed_settings({"embedding": {**old, "comments": {"strip_existing": True}}}, {"embedding": new}) == ["embedding"]
    assert changed_settings({"embedding": old}, {"embedding": {**new, "raw_code": True}}) == ["embedding"]


def test_experiments_on_circuitnet(trained_run, cli):
    path, run = trained_run
    with pytest.raises(SystemExit, match="needs --data-dir"):
        cli("experiments", "no_reasoning", path, "--dataset", "circuitnet")
    with pytest.raises(SystemExit, match="only apply to --dataset circuitnet"):
        cli("experiments", "no_reasoning", path, "--limit", "2")
    cli("experiments", "no_reasoning", path, "--dataset", "circuitnet", "--data-dir", CN, "--variants", "01,16")
    root = run.parents[1] / "emb" / "experiments" / "circuitnet" / "toy" / "no_reasoning"
    alld = np.load(root / "all_designs.npz")
    assert list(alld["ids"]) == sorted(alld["ids"]) and len(alld["ids"]) == 5
    index = {s["id"]: s["labels"] for s in build_index(FIX / "circuitnet", run.parents[1] / "cache")}
    assert all(np.allclose(alld["labels"][k], index[i]) for k, i in enumerate(alld["ids"]))
    assert alld["16_answer_code_mean__tokens"].shape[1] == 2 * alld["01_answer_ppa__tokens"].shape[1]
    assert json.loads((root / "experiment.json").read_text())["weights"]["weights"] == "final"
    assert json.loads((root / "01_answer_ppa" / "meta.json").read_text())["weights"]["checkpoint"] == str(run / "final")
    assert "(final, step 4" in (root / "README.md").read_text()


# tools

def test_leakage_tool(session_cfg, tmp_path):
    path, _ = session_cfg
    p = subprocess.run([sys.executable, str(ROOT / "tools/leakage.py"), CN, path, "--out", str(tmp_path / "leak"),
                        "--dedup", "--min-tokens", "10"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    report = json.loads((tmp_path / "leak/report.json").read_text())["summary"]
    assert report["designs"] == 5 and report["designs_leaked"] >= 2       # counter / mac code is in the toy data
    assert (tmp_path / "leak/dedup.csv").exists()


def _leakage(*args):
    return subprocess.run([sys.executable, str(ROOT / "tools/leakage.py"), *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def test_leakage_against_a_reference_file(session_cfg, tmp_path):
    """--reference: RTLCoder's Resyn27k.json format (JSON Lines of Instruction / Response rows) instead of a
    config's data; the same matching, dedup and outputs; the file is recorded as the source; bad rows stop."""
    uart = (FIX / "circuitnet/dataset/RTL/103.uart_tx.clk.v").read_text()
    rows = [{"Instruction": "Design a UART transmitter.", "Response": [uart]},
            {"Instruction": "Write an inverter.", "Response": ["module inv(input a, output y); assign y = ~a; endmodule"]}]
    ref = tmp_path / "Resyn_toy.json"
    ref.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = _leakage(CN, "--reference", ref, "--dedup", "--min-tokens", "10", "--out", tmp_path / "leak")
    assert p.returncode == 0, p.stderr[-2000:]
    rep = json.loads((tmp_path / "leak/report.json").read_text())
    s = rep["summary"]
    assert s["config"] is None and s["sources"] == ["file:Resyn_toy.json"] and s["reference_file"]["rows"] == 2
    assert rep["designs"]["103_uart_tx"]["leaked"] and rep["designs"]["103_uart_tx"]["exact"] >= 1
    assert not rep["designs"]["104_mac"]["leaked"] and (tmp_path / "leak/dedup.csv").exists()

    ref_list = tmp_path / "Resyn_list.json"                          # one JSON list: the same result
    ref_list.write_text(json.dumps(rows))
    assert _leakage(CN, "--reference", ref_list, "--dedup", "--min-tokens", "10", "--out", tmp_path / "leak2").returncode == 0
    assert json.loads((tmp_path / "leak2/report.json").read_text())["designs"] == rep["designs"]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(rows[0]) + "\n" + json.dumps({"instruction": "x", "output": "y"}) + "\n")
    p = _leakage(CN, "--reference", bad, "--out", tmp_path / "leak3")
    assert p.returncode != 0 and "line 2 is not a row" in p.stderr
    p = _leakage(CN, session_cfg[0], "--reference", ref, "--out", tmp_path / "leak4")
    assert p.returncode != 0 and "either a config or --reference" in p.stderr


def test_simple_features(session_cfg, cli):
    path, tmp = session_cfg
    sources = json.dumps(load_config(path)["data"]["sources"])
    cli("experiments", "--simple", path, "--only", "counter,fifo", "--refit", f"simple_features.tokens.train_sources={sources}",
        "simple_features.tokens.max_modules=50", "simple_features.tokens.vocab_size=100", "simple_features.tokens.top_k=16",
        "simple_features.tokens.num_proc=1", f"simple_features.tokens.path={tmp / 'tf.pkl'}",
        'simple_features.extractors=["keywords","tokens","hw_regex"]')
    out = tmp / "emb" / "experiments" / "inhouse" / "simple_features"
    assert (out / "all_designs.npz").exists() and not math.isnan(np.load(out / "all_designs.npz")[
        [k for k in np.load(out / "all_designs.npz").files if k != "names"][0]].sum())
    with pytest.raises(SystemExit, match="RTL-Dataset only"):
        cli("experiments", "--simple", path, "--dataset", "circuitnet")


def test_experiments_on_a_mid_training_checkpoint_get_their_own_folder(trained_run, cli):
    """A sweep over checkpoints: each step_* folder writes next to, not over, the final weights' results."""
    path, run = trained_run
    step = sorted((run / "checkpoints").glob("step_*"))[0]
    cli("experiments", "no_reasoning", path, "--variants", "01", "--only", "counter", "--checkpoint", str(step))
    root = run.parents[1] / "emb" / "experiments" / "inhouse" / "toy"
    meta = json.loads((root / step.name / "no_reasoning" / "01_answer_ppa" / "meta.json").read_text())
    assert meta["weights"]["checkpoint"] == str(step)
