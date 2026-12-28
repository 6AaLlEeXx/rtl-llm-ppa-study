"""CPU-only unit tests for direct PPA supervised fine-tuning (``mlops.training.ppa_sft``)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mlops.training import ppa_sft
from ppa_kernel.gradients.diff_embed import DiffEmbedder
from tests.ppa.ppa_helpers import FIX, write_leakage


def _make_entries(n_seen: int = 4, n_clean: int = 10) -> list[dict]:
    entries = []
    for i in range(n_seen):
        entries.append({"id": f"{i}_seen", "group": [f"{i}_seen", f"{i}_seen_dup"], "seen": True,
                        "labels": [1.0 + i, -0.5, -2.0 - i, 1.0, 10.0, 100.0 + 10 * i]})
    for i in range(n_clean):
        entries.append({"id": f"{100 + i}_clean", "group": [f"{100 + i}_clean"], "seen": False,
                        "labels": [2.0 + i, -0.2, -1.0 - i, 0.5 + 0.1 * i, 12.0, 200.0 + 20 * i]})
    return entries


def test_leak_free_splits_and_target_transforms():
    entries = _make_entries(n_seen=4, n_clean=10)
    tr, va, te = ppa_sft.make_leak_free_splits(entries, n_folds=5, test_fold=0, seed=0, clean_train_only=False)
    assert len(va) == 2 and len(te) == 2 and len(tr) == 4 + 6
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    assert not any(entries[i]["seen"] for i in va)
    assert not any(entries[i]["seen"] for i in te)

    tr_clean, va_clean, te_clean = ppa_sft.make_leak_free_splits(entries, n_folds=5, test_fold=0, seed=0, clean_train_only=True)
    assert len(tr_clean) == 6
    assert not any(entries[i]["seen"] for i in tr_clean)

    # Round-trip target transforms (log10, log1p, signed_log, signed_log1p, none)
    Y = np.array([[10.0, 5.0, -12.0, -3.5, 42.0],
                  [100.0, 0.0, 0.0, 0.0, 7.0]], dtype=np.float64)
    kinds = ["log10", "log1p", "signed_log", "signed_log1p", "none"]
    Yt = ppa_sft.forward_targets(Y, kinds, ["d0", "d1"], ["a", "b", "c", "d", "e"])
    Y_back = ppa_sft.inverse_targets(Yt, kinds)
    assert np.allclose(Y_back, Y, atol=1e-10)


def test_two_pass_multichunk_matches_naive_gradient_with_dropout(toy_cfg):
    cfg_path, _ = toy_cfg
    cfg = ppa_sft.resolve_ppa_config(cfg_path, model="llada")
    cfg["rtl"]["chunk_tokens"] = 16
    cfg["rtl"]["min_overlap_tokens"] = 2

    lm1, diff1, _ = ppa_sft.load_ppa_backbone(cfg, checkpoint=None, lora_r=4, lora_alpha=16, lora_dropout=0.1,
                                              gradient_checkpointing=False)
    head1 = ppa_sft.PPARegressionHead(diff1.chunk_vector([1, 2, 3, 4]).shape[-1], out_dim=2, hidden_dim=16, dropout=0.1)

    lm2, diff2, _ = ppa_sft.load_ppa_backbone(cfg, checkpoint=None, lora_r=4, lora_alpha=16, lora_dropout=0.1,
                                              gradient_checkpointing=False)
    head2 = ppa_sft.PPARegressionHead(head1.in_dim, out_dim=2, hidden_dim=16, dropout=0.1)
    head2.load_state_dict(head1.state_dict())
    with torch.no_grad():
        s1 = lm1.model.state_dict()
        lm2.model.load_state_dict(s1)

    chunks = [[10, 11, 12, 13, 14], [15, 16, 17, 18, 19, 20], [21, 22, 23, 24]]
    ntok = [len(c) for c in chunks]
    y_norm = torch.tensor([0.75, -1.2], dtype=torch.float32)
    loss_fn = ppa_sft.make_loss_fn("huber", huber_beta=1.0)

    # Naive full-graph pass with saved per-chunk RNG states
    torch.manual_seed(123)
    lm1.model.train()
    head1.train()
    vecs = torch.stack([diff1.chunk_vector(c) for c in chunks])
    emb1 = diff1.design_vector(vecs, ntok)
    loss1 = loss_fn(head1(emb1), y_norm) * 0.5
    loss1.backward()

    # Exact O(1)-chunk two-pass gradient
    torch.manual_seed(123)
    lm2.model.train()
    head2.train()
    loss2_val, _ = ppa_sft.forward_backward_design(diff2, head2, chunks, y_norm, loss_fn, loss_scale=0.5)

    assert abs(loss2_val - float(loss1.item() * 2.0)) < 1e-6
    for (n1, p1), (n2, p2) in zip(head1.named_parameters(), head2.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"head grad mismatch on {n1}"
    for (n1, p1), (n2, p2) in zip(lm1.model.named_parameters(), lm2.model.named_parameters()):
        if p1.requires_grad:
            assert p2.grad is not None, f"missing LoRA grad on {n2}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"LoRA grad mismatch on {n1}"


@pytest.mark.parametrize("model_arg,ckpt_mode,targets,head_hidden,loss_kind", [
    ("llada", "base", "n_cells,power_total,tns", 32, "huber"),
    ("llama", "base", "power_total", 0, "mse"),
    ("llada", "curriculum", "n_cells,power_total,tns", 32, "huber"),
])
def test_end_to_end_ppa_sft_on_toy_circuitnet(tmp_path, toy_cfg, trained_run, model_arg, ckpt_mode, targets, head_hidden, loss_kind):
    base_cfg_path, _ = toy_cfg
    cache_dir = tmp_path / "cache"
    leak_dir = write_leakage(tmp_path / "leak", cache_dir, leaked=("101_counter",), config="toy")
    cn_dir = Path(FIX / "circuitnet")

    # Build a synthetic multi-design CircuitNet subset cleanly reusing toy RTL files via symlinks/copies
    extra_cn = tmp_path / "cn_synth"
    for i in range(8):
        d = extra_cn / "dataset" / "Final" / f"{200 + i}_mod{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "power_summary.txt").write_text(f"Total Power: {1.0 + i * 0.5:.3f}\n")
        (d / "feature.json").write_text(json.dumps({
            "reg0": {"slack": -0.1 * (i + 1), "AT": 1.0 + 0.2 * i},
            "c0": {"slack": "N/A"},
            "c1": {"slack": "N/A"},
        }))
        src_rtl = cn_dir / ("dataset/RTL/103.uart_tx.clk.v" if i % 2 == 0 else "dataset_augment/RTL/102.fifo.clk.v")
        rtl_dir = extra_cn / "dataset" / "RTL"
        rtl_dir.mkdir(parents=True, exist_ok=True)
        # Vary content slightly so deduplication treats each synthetic design as its own group
        (rtl_dir / f"{200 + i}.mod{i}.clk.v").write_text(
            f"// variant {i}\nmodule mod{i}(input wire clk, input wire [{i+1}:0] d, output reg [{i+1}:0] q);\n"
            + "\n".join(f"  always @(posedge clk) q[{j%2}] <= d[{j%2}];" for j in range(12 + i * 5))
            + "\nendmodule\n"
        )
    leak_synth = tmp_path / "leak_synth"
    # Use PPA helpers' dedup groups for extra_cn
    from embedding.pipelines.circuitnet import build_index, dedup_index
    groups = [g["group"] for g in dedup_index(build_index(extra_cn, cache_dir), extra_cn, cache_dir, 0.8, "structure")]
    assert len(groups) == 8
    leak_synth.mkdir(parents=True, exist_ok=True)
    rows = [{"id": g[0], "group": gi, "group_size": len(g), "kept": 1,
             "group_leaked": int(gi < 2), "group_max_similarity": 0.9 if gi < 2 else 0.1}
            for gi, g in enumerate(groups)]
    with open(leak_synth / "dedup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (leak_synth / "report.json").write_text(json.dumps({
        "summary": {
            "sources": [str(FIX / "data.jsonl")],
            "threshold": 0.8,
            "config": "toy",
            "dedup": {"threshold": 0.8, "groups": len(groups)},
        },
        "designs": {},
    }))

    _, curriculum_run = trained_run
    ckpt = str(curriculum_run / "final") if ckpt_mode == "curriculum" else None
    argv = [
        "--base-config", base_cfg_path,
        "--model", model_arg,
        "--data-dir", str(extra_cn),
        "--leakage-dir", str(leak_synth),
        "--cache-dir", str(cache_dir),
        "--targets", targets,
        "--folds", "3",
        "--fold", "0",
        "--lora-r", "4",
        "--lora-alpha", "16",
        "--lora-dropout", "0.1",
        "--head-hidden", str(head_hidden),
        "--loss", loss_kind,
        "--epochs", "1",
        "--max-steps", "2",
        "--grad-accum-steps", "2",
        "--eval-every", "1",
        "--log-every", "1",
        "--output-dir", str(tmp_path / "ppa_runs"),
        "--run-name", f"run_{model_arg}_{ckpt_mode}",
        "rtl.chunk_tokens=48",
        "rtl.min_overlap_tokens=8",
    ]
    if ckpt is not None:
        argv += ["--checkpoint", ckpt]
    else:
        argv += ["--pretrained"]

    args = ppa_sft.parse_args(argv)
    run_dir = ppa_sft.train_ppa_sft(args)

    assert (run_dir / "best" / "ppa_head.pt").is_file()
    assert (run_dir / "final" / "ppa_head.pt").is_file()
    assert (run_dir / "final" / "adapter_config.json").is_file()
    assert (run_dir / "results.json").is_file()
    assert (run_dir / "results.csv").is_file()
    assert (run_dir / "predictions.csv").is_file()
    assert (run_dir / "splits.json").is_file()

    splits = json.loads((run_dir / "splits.json").read_text())
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    assert set(splits["seen_train"]).issubset(splits["train"])
    res = json.loads((run_dir / "results.json").read_text())
    assert "best/val" in res["splits"] and "best/test" in res["splits"]
    assert res["targets"] == targets.split(",")


def test_unmerged_peft_adapter_stacking_on_curriculum(toy_cfg, trained_run):
    cfg_path, _ = toy_cfg
    _, curriculum_run = trained_run
    cfg = ppa_sft.resolve_ppa_config(cfg_path, model="llada")
    cfg["model"]["merge_lora"] = False
    from mlops.loading.model import load_model
    lm = load_model(cfg, training=False, checkpoint_dir=str(curriculum_run / "final"))
    adapter_name = ppa_sft.attach_ppa_lora(
        lm, cfg, lora_r=4, lora_alpha=16, lora_dropout=0.1, checkpoint_is_peft_unmerged=True,
    )
    assert adapter_name == "ppa"
    req = [n for n, p in lm.model.named_parameters() if p.requires_grad]
    assert req and all(".ppa." in n and ".lora_" in n for n in req)
    assert not any(".default." in n for n in req)


def test_ignore_seen_splits_evenly_across_5_folds(tmp_path):
    entries = _make_entries(n_seen=572, n_clean=675)
    assert len(entries) == 1247

    all_test = []
    seen_in_val = 0
    seen_in_test = 0
    for fold in range(5):
        tr, va, te = ppa_sft.make_leak_free_splits(entries, n_folds=5, test_fold=fold, seed=0, ignore_seen=True)
        assert len(te) in (249, 250)
        assert len(va) in (249, 250)
        assert len(tr) in (747, 748, 749)
        assert len(tr) + len(va) + len(te) == 1247
        assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
        all_test.extend(te.tolist())
        seen_in_val += sum(1 for i in va if entries[i]["seen"])
        seen_in_test += sum(1 for i in te if entries[i]["seen"])

    assert sorted(all_test) == list(range(1247))
    assert seen_in_val == 572 and seen_in_test == 572

    with pytest.raises(ValueError, match="mutually exclusive"):
        ppa_sft.make_leak_free_splits(entries, n_folds=5, test_fold=0, seed=0, clean_train_only=True, ignore_seen=True)

    with pytest.raises(SystemExit):
        ppa_sft.parse_args(["--ignore-seen", "--clean-train-only"])

    # Also allowed without --leakage-dir when --ignore-seen is passed
    synth_cn = tmp_path / "cn_ign"
    ops = [
        "y0 <= a0 & b0; y1 <= a0 ^ b0;",
        "cnt <= cnt + 1'b1; q <= cnt[3];",
        "shift_r <= {shift_r[6:0], din}; dout <= shift_r[7];",
        "sum_out <= x_in + y_in + cin; ovf <= sum_out[4];",
        "state_q <= en ? next_s : state_q; done <= (state_q == 2'b11);",
        "mux_y <= sel[1] ? (sel[0] ? d3 : d2) : (sel[0] ? d1 : d0);",
    ]
    for i, stmt in enumerate(ops):
        d = synth_cn / "dataset" / "Final" / f"{300 + i}_m{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "power_summary.txt").write_text(f"Total Power: {1.0 + i:.2f}\n")
        (d / "feature.json").write_text(json.dumps({"r0": {"slack": -0.2, "AT": 1.0}}))
        rtl = synth_cn / "dataset" / "RTL"
        rtl.mkdir(parents=True, exist_ok=True)
        sigs = ", ".join(f"w_{i}_{k}" for k in range(6))
        (rtl / f"{300 + i}.m{i}.clk.v").write_text(
            f"module m{i}(input wire clk, input wire a0, b0, din, cin, en, output reg y0, y1, done, input wire [7:0] {sigs});\n"
            + f"  always @(posedge clk) begin {stmt} end\nendmodule\n"
        )
    args = ppa_sft.parse_args([
        "--data-dir", str(synth_cn), "--cache-dir", str(tmp_path / "cache"),
        "--folds", "3", "--fold", "0", "--ignore-seen",
    ])
    cfg = ppa_sft.resolve_ppa_config(args.base_config, model=args.model)
    ds = ppa_sft.build_prepared_dataset(cfg, args)
    assert len(ds.entries) == 6
    assert len(ds.train_idx) == 2 and len(ds.val_idx) == 2 and len(ds.test_idx) == 2
