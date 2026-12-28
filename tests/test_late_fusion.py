"""Unit tests for ``mlops.eval.late_fusion``: zero-leakage stacking and bounded blend."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlops.eval import late_fusion


def test_fit_bounded_blend_exact_and_clipped():
    rng = np.random.default_rng(0)
    y_yos = rng.normal(size=100)
    y_mod = rng.normal(size=100)
    y_true = 0.7 * y_yos + 0.3 * y_mod
    assert abs(late_fusion.fit_bounded_blend(y_true, y_yos, y_mod) - 0.7) < 1e-10

    # Extrapolation beyond [0, 1] must clip cleanly to [0, 1]
    assert late_fusion.fit_bounded_blend(2.0 * y_yos - y_mod, y_yos, y_mod) == 1.0
    assert late_fusion.fit_bounded_blend(2.0 * y_mod - y_yos, y_yos, y_mod) == 0.0


def test_run_pairing_fusion_zero_test_leakage_and_shapes():
    rng = np.random.default_rng(42)
    N = 20
    ids = [f"d{i}" for i in range(N)]
    id_to_idx = {did: i for i, did in enumerate(ids)}
    yos_num = rng.normal(loc=5.0, scale=2.0, size=(N, 7))
    yos_ok = np.ones(N, dtype=bool)
    yos_ok[3] = False
    yos_num[3] = 0.0

    # Build 2 folds of val/test
    folds_val_ids = {0: ids[0:5], 1: ids[5:10]}
    folds_test_ids = {0: ids[10:15], 1: ids[15:20]}

    def make_split_preds(split_ids, noise_yos=0.2, noise_mod=0.3):
        out = {}
        for k, sids in split_ids.items():
            idx = [id_to_idx[d] for d in sids]
            yt = 2.0 + 0.1 * yos_num[idx, 0:1] + rng.normal(scale=0.1, size=(len(idx), 2))
            y_raw = np.column_stack([10.0 ** yt[:, 0], yt[:, 1]])
            out[k] = yt, y_raw
        return out

    yos_val, yos_test, mod_val, mod_test = {}, {}, {}, {}
    for k in (0, 1):
        v_idx = [id_to_idx[d] for d in folds_val_ids[k]]
        t_idx = [id_to_idx[d] for d in folds_test_ids[k]]
        yt_v = rng.normal(loc=2.0, scale=0.5, size=(5, 2))
        yt_t = rng.normal(loc=2.0, scale=0.5, size=(5, 2))
        y_v = np.column_stack([10.0 ** yt_v[:, 0], yt_v[:, 1]])
        y_t = np.column_stack([10.0 ** yt_t[:, 0], yt_t[:, 1]])

        yos_val[k] = {"ids": folds_val_ids[k], "Yt": yt_v, "Y": y_v, "Pt": yt_v + rng.normal(scale=0.1, size=(5, 2))}
        mod_val[k] = {"ids": folds_val_ids[k], "Yt": yt_v, "Y": y_v, "Pt": yt_v + rng.normal(scale=0.3, size=(5, 2))}
        yos_test[k] = {"ids": folds_test_ids[k], "Yt": yt_t, "Y": y_t, "Pt": yt_t + rng.normal(scale=0.1, size=(5, 2))}
        mod_test[k] = {"ids": folds_test_ids[k], "Yt": yt_t, "Y": y_t, "Pt": yt_t + rng.normal(scale=0.3, size=(5, 2))}

    res1, alpha1 = late_fusion.run_pairing_fusion(
        "toy", yos_val, yos_test, mod_val, mod_test,
        id_to_idx=id_to_idx, yosys_num=yos_num, yosys_ok=yos_ok,
        target_names=["n_cells", "max_at"], target_kinds=["log10", "none"],
        mape_eps=1e-9, fit_on="val", run_stack9_tabpfn=False, tabpfn_factory=None,
    )

    # Corrupt test Yt: learned alphas and fused predictions Pt must remain bit-for-bit identical!
    yos_test_corrupt = {k: {**v, "Yt": v["Yt"] + 1e6} for k, v in yos_test.items()}
    mod_test_corrupt = {k: {**v, "Yt": v["Yt"] + 1e6} for k, v in mod_test.items()}
    res2, alpha2 = late_fusion.run_pairing_fusion(
        "toy", yos_val, yos_test_corrupt, mod_val, mod_test_corrupt,
        id_to_idx=id_to_idx, yosys_num=yos_num, yosys_ok=yos_ok,
        target_names=["n_cells", "max_at"], target_kinds=["log10", "none"],
        mape_eps=1e-9, fit_on="val", run_stack9_tabpfn=False, tabpfn_factory=None,
    )
    assert alpha1 == alpha2
    for r1, r2 in zip(res1, res2):
        assert np.allclose(r1["pooled"]["Pt"], r2["pooled"]["Pt"], atol=1e-12)
        assert r1["summary"]["n_cells"]["pooled"]["n"] == 10
        assert np.isfinite(r1["summary"]["__macro__"]["pooled"]["r2_t"])


def test_load_tabpfn_split_predictions_converts_raw_to_transformed(tmp_path):
    csv_path = tmp_path / "predictions.csv"
    df = pd.DataFrame([
        {"id": "d0", "fold": 0, "target": "n_cells", "true": 100.0, "true_t": 2.0, "transformed": 1000.0},
        {"id": "d0", "fold": 0, "target": "max_at", "true": 1.5, "true_t": 1.5, "transformed": 1.75},
        {"id": "d0", "fold": 0, "target": "tns", "true": -9.0, "true_t": -1.0, "transformed": -99.0},
    ])
    df.to_csv(csv_path, index=False)
    loaded = late_fusion.load_tabpfn_split_predictions(
        csv_path, ["n_cells", "max_at", "tns"], ["log10", "none", "signed_log"], {0: ["d0"]}, space="transformed",
    )
    assert np.allclose(loaded[0]["Pt"], [[3.0, 1.75, -2.0]])


def test_cli_supports_qwen_dream_and_diffucoder_models(tmp_path):
    all_models = ["qwen_3st", "qwen_pre", "dream_3st", "dream_pre", "diffucoder_3st", "diffucoder_pre"]
    args = late_fusion.build_parser().parse_args(["--models", *all_models])
    assert args.models == all_models

    for key in all_models:
        emb_label, emb_dir, sft_tpl = late_fusion.resolve_model_paths(
            key, tmp_path / "tabpfn", "best", tmp_path / "runs"
        )
        assert emb_label == f"{key}_r16_best"
        assert emb_dir == tmp_path / "tabpfn" / f"{key}_r16_best__emb_only"
        assert sft_tpl == str(tmp_path / "runs" / f"ppa_sft_{key}_r16_fold{{fold}}")

        emb_label_am, emb_dir_am, sft_tpl_am = late_fusion.resolve_model_paths(
            key, tmp_path / "tabpfn", "best", tmp_path / "runs", tag_suffix="_all_mean"
        )
        assert emb_label_am == f"{key}_all_mean_r16_best"
        assert emb_dir_am == tmp_path / "tabpfn" / f"{key}_all_mean_r16_best__emb_only"
        assert sft_tpl_am == str(tmp_path / "runs" / f"ppa_sft_{key}_all_mean_r16_fold{{fold}}")

    args_suffix = late_fusion.build_parser().parse_args(["--tag-suffix", "_all_mean"])
    assert args_suffix.tag_suffix == "_all_mean"

    with pytest.raises(SystemExit):
        late_fusion.build_parser().parse_args(["--models", "unknown_model"])
