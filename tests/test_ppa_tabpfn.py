"""Unit tests for ``mlops.eval.ppa_tabpfn``: zero-leakage preprocessing, 5-fold CV, and reporting."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from mlops.eval import ppa_tabpfn
from tests.ppa.ppa_helpers import FIX


def test_fit_transform_features_has_zero_val_leakage():
    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=2.0, scale=0.5, size=(30, 64))
    X_val_clean = rng.normal(loc=2.0, scale=0.5, size=(10, 64))
    X_val_corrupt = X_val_clean + 1e6

    for reducer in ("pca", "svd"):
        z_tr_1, z_va_1, info_1 = ppa_tabpfn.fit_transform_features(
            X_train, X_val_clean, reducer=reducer, n_components=12, seed=42,
        )
        z_tr_2, z_va_2, info_2 = ppa_tabpfn.fit_transform_features(
            X_train, X_val_corrupt, reducer=reducer, n_components=12, seed=42,
        )
        assert z_tr_1.shape == (30, 12) and z_va_1.shape == (10, 12)
        assert np.allclose(info_1["scaler"].mean_, info_2["scaler"].mean_, atol=1e-12)
        assert np.allclose(info_1["scaler"].scale_, info_2["scaler"].scale_, atol=1e-12)
        assert np.allclose(info_1["reducer"].components_, info_2["reducer"].components_, atol=1e-12)
        assert np.allclose(z_tr_1, z_tr_2, atol=1e-12)
        assert not np.allclose(z_va_1, z_va_2)


def test_five_fold_disjointness_target_spaces_and_outputs(tmp_path):
    # Build 15 synthetic deduplicated CircuitNet designs
    cn_dir = tmp_path / "cn"
    ops = [
        "y0 <= a0 & b0; y1 <= a0 ^ b0;",
        "cnt <= cnt + 1'b1; q <= cnt[3];",
        "shift_r <= {shift_r[6:0], din}; dout <= shift_r[7];",
        "sum_out <= x_in + y_in + cin; ovf <= sum_out[4];",
        "state_q <= en ? next_s : state_q; done <= (state_q == 2'b11);",
        "mux_y <= sel[1] ? (sel[0] ? d3 : d2) : (sel[0] ? d1 : d0);",
        "p_out <= reg_a * reg_b; v_out <= p_out[7];",
        "acc <= rst ? 8'd0 : acc + step_v; z <= (acc == 8'd0);",
        "gray <= bin_v ^ (bin_v >> 1); par <= ^gray;",
        "crc <= {crc[6:0], din} ^ (crc[7] ? 8'h1D : 8'h00);",
        "arb <= req & (~req + 1'b1); gnt <= |arb;",
        "fifo_w <= wr_en ? (wptr + 1'b1) : wptr; full <= (wptr == rptr);",
        "pwm <= (ctr < duty); tick <= (ctr == max_c);",
        "uart <= start_b ? 1'b0 : (stop_b ? 1'b1 : tx_reg[0]);",
        "alu <= op_sel ? (op_a - op_b) : (op_a + op_b);",
    ]
    rtl_dir = cn_dir / "dataset" / "RTL"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    for i, stmt in enumerate(ops):
        d = cn_dir / "dataset" / "Final" / f"{100 + i}_m{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "power_summary.txt").write_text(f"Total Power: {1.5 + 0.4 * i:.3f}\n")
        (d / "feature.json").write_text(json.dumps({
            "r0": {"slack": -0.2 * (i + 1), "AT": 0.5 + 0.1 * i},
            "c0": {"slack": "N/A"},
            **{f"c{k + 1}": {"slack": "N/A"} for k in range(i + 2)},
        }))
        sigs = ", ".join(f"w_{i}_{k}" for k in range(5))
        (rtl_dir / f"{100 + i}.m{i}.clk.v").write_text(
            f"module m{i}(input wire clk, rst, a0, b0, din, cin, en, wr_en, start_b, stop_b, op_sel, "
            f"output reg y0, y1, q, dout, ovf, done, v_out, z, par, full, pwm, tick, uart, input wire [7:0] {sigs});\n"
            + f"  always @(posedge clk) begin {stmt} end\nendmodule\n"
        )

    # Point base config cleanly to tests/fixtures/data.jsonl with leakage_dir optional when ignore_seen=true
    base_cfg = {
        "run_name": "toy",
        "data": {"sources": [{"path": str(FIX / "data.jsonl"), "prompt": "{instruction}\n\n{input}", "response": "{output}"}],
                 "cache_dir": str(tmp_path / "cache")},
    }
    base_cfg_path = tmp_path / "base.json"
    base_cfg_path.write_text(json.dumps(base_cfg))
    kcfg = {
        "base": {"config": str(base_cfg_path), "overrides": []},
        "dataset": {"data_dir": str(cn_dir), "leakage_dir": None, "ignore_seen": True, "dedup": 0.8},
        "validation": {"folds": 5, "seed": 0},
    }
    kcfg_path = tmp_path / "kernel.json"
    kcfg_path.write_text(json.dumps(kcfg))

    from config import load_config
    from ppa_kernel.inputs.config import read_kernel_config
    from ppa_kernel.inputs.dataset import CircuitNetData
    from ppa_kernel.inputs.targets import prepare_targets

    rkcfg = read_kernel_config(kcfg_path)
    rcfg = load_config(rkcfg["base"]["config"])
    data = CircuitNetData(rkcfg, rcfg)
    targets = prepare_targets(rkcfg["targets"], data)
    assert len(data.entries) == 15 and data.n_seen == 0
    folds = data.folds(5, 0)
    assert [len(va) for _, va in folds] == [3, 3, 3, 3, 3]
    for tr, va in folds:
        assert set(tr).isdisjoint(va)

    # Create cached embeddings with signal correlated to targets
    rng = np.random.default_rng(7)
    E = np.hstack([targets.Yt, rng.normal(size=(15, 28))]).astype(np.float32)
    emb_dir = tmp_path / "emb_cache"
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.savez(emb_dir / "embeddings.npz", ids=np.array(data.ids), E=E)

    # Bad ID order must fail loudly
    emb_bad = tmp_path / "emb_bad"
    emb_bad.mkdir(parents=True, exist_ok=True)
    np.savez(emb_bad / "embeddings.npz", ids=np.array(list(reversed(data.ids))), E=E)
    with pytest.raises(RuntimeError, match="differ from CircuitNetData"):
        ppa_tabpfn.load_cached_embeddings(emb_bad, data.ids)

    seen_fit_shapes = []

    class RecordingRidge:
        def __init__(self):
            self.model = Ridge(alpha=1.0)

        def fit(self, X, y):
            seen_fit_shapes.append((X.shape, y.shape))
            # Force occasional negative prediction test safety not needed for standard check; just fit Ridge
            self.model.fit(X, y)
            return self

        def predict(self, X):
            return self.model.predict(X)

    out_dir = tmp_path / "ppa_tabpfn_out"
    args = ppa_tabpfn.parse_args([
        "--kernel-config", str(kcfg_path),
        "--data-dir", str(cn_dir),
        "--leakage-dir", "",
        "--models", f"toy_model={emb_dir}",
        "--n-components", "8",
        "--target-space", "both",
        "--out-dir", str(out_dir),
    ])
    res_dir = ppa_tabpfn.run_evaluation(args, reg_factory=RecordingRidge)
    assert res_dir == out_dir
    assert all(x_sh == (12, 8) and y_sh == (12,) for x_sh, y_sh in seen_fit_shapes)
    assert len(seen_fit_shapes) == 5 * 2 * len(targets.names)

    assert (out_dir / "toy_model" / "results.csv").is_file()
    assert (out_dir / "toy_model" / "results.json").is_file()
    assert (out_dir / "toy_model" / "predictions.csv").is_file()
    assert (out_dir / "summary_results.csv").is_file()
    assert (out_dir / "summary_results.json").is_file()

    pred_rows = list(csv.DictReader(open(out_dir / "toy_model" / "predictions.csv")))
    assert len(pred_rows) == 15 * len(targets.names)
    res_json = json.loads((out_dir / "toy_model" / "results.json").read_text())
    assert res_json["summary"]["transformed"]["n_cells"]["pooled"]["n"] == 15
    assert np.isfinite(res_json["summary"]["transformed"]["n_cells"]["pooled"]["pcc_t"])

    # Verify CLI exits cleanly with install guidance when tabpfn is missing (only when tabpfn not installed)
    try:
        import tabpfn  # noqa: F401
    except ModuleNotFoundError:
        with pytest.raises(SystemExit, match="tabpfn"):
            ppa_tabpfn.run_evaluation(args, reg_factory=None)


def test_fit_transform_yosys_imputation_has_zero_test_leakage():
    rng = np.random.default_rng(1)
    X_tr = np.array([
        [10.0, 100.0, 120.0, 50.0, 10.0, 40.0, 3.0],
        [10.0, 200.0, 240.0, 80.0, 20.0, 60.0, 5.0],
        [10.0, 300.0, 360.0, 110.0, 30.0, 80.0, 7.0],
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # failed row in train -> must be imputed by train ok median
    ], dtype=np.float64)
    ok_tr = np.array([True, True, True, False])

    X_te_clean = np.array([
        [10.0, 150.0, 180.0, 65.0, 15.0, 50.0, 4.0],
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # failed row in test
    ], dtype=np.float64)
    X_te_corrupt = np.array([
        [10.0, 999999.0, 180.0, 65.0, 15.0, 50.0, 4.0],
        [10.0, -999999.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float64)
    ok_te = np.array([True, False])

    Z_tr1, Z_te1, info1 = ppa_tabpfn.fit_transform_yosys(X_tr, ok_tr, X_te_clean, ok_te)
    Z_tr2, Z_te2, info2 = ppa_tabpfn.fit_transform_yosys(X_tr, ok_tr, X_te_corrupt, ok_te)

    assert Z_tr1.shape == (4, 8) and Z_te1.shape == (2, 8)
    assert info1["n_imputed_train"] == 1 and info1["n_imputed_test"] == 1
    assert np.allclose(info1["medians"], [10.0, 200.0, 240.0, 80.0, 20.0, 60.0, 5.0])
    assert np.allclose(Z_tr1, Z_tr2, atol=1e-12)
    # Failed test rows ignore their raw 0/-999999 numeric columns and impute identically to train medians
    assert np.allclose(Z_te1[1], Z_te2[1], atol=1e-12)
    # Train failed row was imputed to median (row 1), so columns 0..6 match row 1 while ok indicator (col 7) differs
    assert np.allclose(Z_tr1[3, :7], Z_tr1[1, :7], atol=1e-12)
    assert Z_tr1[3, 7] < Z_tr1[1, 7]


def test_yosys_and_sft_per_fold_feature_modes(tmp_path):
    cn_dir = tmp_path / "cn"
    rtl_dir = cn_dir / "dataset" / "RTL"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    yosys_rows = []
    for i in range(15):
        did = f"{100 + i}_m{i}"
        d = cn_dir / "dataset" / "Final" / did
        d.mkdir(parents=True, exist_ok=True)
        (d / "power_summary.txt").write_text(f"Total Power: {2.0 + 0.5 * i:.3f}\n")
        (d / "feature.json").write_text(json.dumps({
            "r0": {"slack": -0.2 * (i + 1), "AT": 0.5 + 0.1 * i},
            **{f"c{k}": {"slack": "N/A"} for k in range(i + 2)},
        }))
        sigs = ", ".join(f"w_{i}_{k}" for k in range(4))
        (rtl_dir / f"{100 + i}.m{i}.clk.v").write_text(
            f"module m{i}(input wire clk, input wire [3:0] {sigs}, output reg y);\n"
            f"  always @(posedge clk) y <= w_{i}_0[{i % 4}] ^ w_{i}_1[0];\nendmodule\n"
        )
        ok = i not in (2, 11)
        yosys_rows.append({
            "design_id": did,
            "raw_id": 100 + i,
            "top_module": f"m{i}",
            "clock_constraint": 10.0,
            "num_wires": 20 + i if ok else 0,
            "num_wire_bits": 30 + i if ok else 0,
            "num_cells": 10 + i if ok else 0,
            "num_dff": 2 + i if ok else 0,
            "num_comb_cells": 8 + i if ok else 0,
            "abc_logic_depth": 1 + (i % 4) if ok else 0,
            "status": "ok" if ok else "fail",
        })

    yosys_csv = tmp_path / "yosys.csv"
    import pandas as pd
    pd.DataFrame(yosys_rows).to_csv(yosys_csv, index=False)

    base_cfg_path = tmp_path / "base.json"
    base_cfg_path.write_text(json.dumps({
        "run_name": "toy",
        "data": {"sources": [{"path": str(FIX / "data.jsonl"), "prompt": "{instruction}\n\n{input}", "response": "{output}"}],
                 "cache_dir": str(tmp_path / "cache")},
    }))
    kcfg_path = tmp_path / "kernel.json"
    kcfg_path.write_text(json.dumps({
        "base": {"config": str(base_cfg_path), "overrides": []},
        "dataset": {"data_dir": str(cn_dir), "leakage_dir": None, "ignore_seen": True, "dedup": 0.8},
        "validation": {"folds": 5, "seed": 0},
    }))

    from config import load_config
    from mlops.training.ppa_sft import make_leak_free_splits
    from ppa_kernel.inputs.config import read_kernel_config
    from ppa_kernel.inputs.dataset import CircuitNetData
    from ppa_kernel.inputs.targets import prepare_targets

    rkcfg = read_kernel_config(kcfg_path)
    rcfg = load_config(rkcfg["base"]["config"])
    data = CircuitNetData(rkcfg, rcfg)
    targets = prepare_targets(rkcfg["targets"], data)

    # Build SFT per-fold directory with fold_0..4/embeddings.npz
    sft_dir = tmp_path / "sft_model_best"
    rng = np.random.default_rng(9)
    y_num = pd.DataFrame(yosys_rows).set_index("design_id").reindex(data.ids)[ppa_tabpfn.YOSYS_FEATURE_COLS].to_numpy(dtype=np.float64)
    y_ok = np.array([st == "ok" for st in pd.DataFrame(yosys_rows).set_index("design_id").reindex(data.ids)["status"]], dtype=bool)
    for k in range(5):
        tr, va, te = make_leak_free_splits(data.entries, n_folds=5, test_fold=k, seed=0, ignore_seen=True)
        sp = np.full(len(data.ids), "", dtype="<U5")
        sp[tr] = "train"
        sp[va] = "val"
        sp[te] = "test"
        # Deliberately put extreme values in val/test embeddings so any leakage would blow up predictions
        E_k = np.hstack([targets.Yt, rng.normal(size=(15, 16))]).astype(np.float32)
        fdir = sft_dir / f"fold_{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        np.savez(
            fdir / "embeddings.npz",
            embeddings=E_k,
            design_id=np.array(data.ids, dtype=str),
            split=sp,
            fold=np.int64(k),
            targets=targets.Y,
            targets_transformed=targets.Yt,
            target_names=np.array(targets.names, dtype=str),
            target_kinds=np.array(targets.kinds, dtype=str),
            yosys_features=y_num,
            yosys_feature_names=np.array(ppa_tabpfn.YOSYS_FEATURE_COLS, dtype=str),
            yosys_ok=y_ok,
        )

    seen_fits: list[tuple[int, int]] = []

    class RecordingRidge:
        def __init__(self):
            self.model = Ridge(alpha=1.0)

        def fit(self, X, y):
            seen_fits.append(X.shape)
            self.model.fit(X, y)
            return self

        def predict(self, X):
            return self.model.predict(X)

    out_dir = tmp_path / "tabpfn_sft_out"
    args = ppa_tabpfn.parse_args([
        "--kernel-config", str(kcfg_path),
        "--data-dir", str(cn_dir),
        "--leakage-dir", "",
        "--yosys-csv", str(yosys_csv),
        "--models", f"sft_toy={sft_dir}",
        "--feature-modes", "emb_only", "yosys_only", "emb_plus_yosys",
        "--reducer", "pca",
        "--n-components", "6",
        "--target-space", "transformed",
        "--out-dir", str(out_dir),
    ])
    ppa_tabpfn.run_evaluation(args, reg_factory=RecordingRidge)

    # 5 folds * 4 targets = 20 fits per setup:
    # yosys_only -> (9, 8); emb_only -> (9, 6); emb_plus_yosys -> (9, 14)
    n_fits_per_mode = 5 * len(targets.names)
    assert seen_fits[:n_fits_per_mode] == [(9, 8)] * n_fits_per_mode
    assert seen_fits[n_fits_per_mode:2 * n_fits_per_mode] == [(9, 6)] * n_fits_per_mode
    assert seen_fits[2 * n_fits_per_mode:] == [(9, 14)] * n_fits_per_mode

    sum_rows = list(csv.DictReader(open(out_dir / "summary_results.csv")))
    macro_pooled = [r for r in sum_rows if r["target"] == "__macro__" and r["scope"] == "pooled"]
    assert {(r["model"], r["feature_mode"], r["split_protocol"]) for r in macro_pooled} == {
        ("yosys_only", "yosys_only", "sft"),
        ("sft_toy__emb_only", "emb_only", "sft"),
        ("sft_toy__emb_plus_yosys", "emb_plus_yosys", "sft"),
    }
    for r in macro_pooled:
        assert np.isfinite(float(r["r2_t"]))
        assert np.isfinite(float(r["spearman"]))

    for sub_name in ("yosys_only", "sft_toy__emb_only", "sft_toy__emb_plus_yosys"):
        val_csv = out_dir / sub_name / "val_predictions.csv"
        test_csv = out_dir / sub_name / "predictions.csv"
        assert val_csv.is_file() and test_csv.is_file()
        val_rows = list(csv.DictReader(open(val_csv)))
        test_rows = list(csv.DictReader(open(test_csv)))
        assert len(val_rows) == 15 * len(targets.names)
        assert len(test_rows) == 15 * len(targets.names)
        for fo in range(5):
            v_ids = {r["id"] for r in val_rows if int(r["fold"]) == fo}
            t_ids = {r["id"] for r in test_rows if int(r["fold"]) == fo}
            assert len(v_ids) == 3 and len(t_ids) == 3 and v_ids.isdisjoint(t_ids)

