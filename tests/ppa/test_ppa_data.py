"""ppa_kernel inputs: settings that would "work" but give something else stop, and seen designs never validate.

What must hold: typos, bad choices and out-of-range numbers in the kernel config stop; non-differentiable
embedding strategies stop; seen / clean comes from group membership (not kept ids); every disagreement
between the leakage run and this run stops; folds never put a seen design into validation.
"""
from __future__ import annotations

import shutil

import pytest

from ppa_helpers import kc, kernel_config, toy_targets, write_leakage  # noqa: F401  (fixtures)


def test_config_checks(kc):
    from ppa_kernel.inputs.config import load_kernel_config, read_kernel_config
    path, _ = kc
    with pytest.raises(ValueError, match="unknown setting"):
        read_kernel_config(path, ["krr.lamda_rel=0.1"])
    with pytest.raises(ValueError, match="choose from"):
        read_kernel_config(path, ["krr.method=svd"])
    with pytest.raises(ValueError, match=r"ntk.keep"):
        read_kernel_config(path, ["ntk.keep=0"])
    with pytest.raises(ValueError, match="differentiable"):
        load_kernel_config(path, ["embedding.robust.enabled=true"])
    setup = load_kernel_config(path)
    assert setup.cfg["model"]["merge_lora"] is False and setup.checkpoint.name == "final"
    assert load_kernel_config(path, pretrained=True).cfg["run_name"] == "diffusion-pretrained"


def test_unsupported_embeddings_stop(session_cfg):
    from config import load_config
    from ppa_kernel.gradients.diff_embed import check_supported
    path, _ = session_cfg
    check_supported(load_config(path))
    check_supported(load_config(path, ["embedding.raw_code=true", 'embedding.pooling=["code_mean"]']))
    check_supported(load_config(path, ["embedding.raw_code=true", 'embedding.pooling=["last_token"]']))
    check_supported(load_config(path, ['embedding.prompt.preset="deeprtl_boiler"']))
    for o in [["embedding.robust.enabled=true"], ["embedding.robust.enabled=true", 'embedding.pooling=["masked_mean"]']]:
        with pytest.raises(ValueError, match="not supported"):
            check_supported(load_config(path, o))


def test_seen_and_clean_by_group_membership(trained_run, tmp_path):
    from config import load_config
    from ppa_kernel.inputs.config import read_kernel_config
    from ppa_kernel.inputs.dataset import CircuitNetData
    path, run = trained_run
    cache = run.parents[1] / "cache"
    cfg = load_config(path)
    base = kernel_config(tmp_path, path, tmp_path / "leak")
    leak = write_leakage(tmp_path / "leak", cache, leaked=("205_counter",), other_kept=True)
    data = CircuitNetData(read_kernel_config(base), cfg)
    seen = {e["id"]: e["seen"] for e in data.entries}
    assert seen["101_counter"] is True                # its copy 205_counter matched -> the whole group is seen
    assert sum(seen.values()) == 1 == data.n_seen
    for train, val in data.folds(2, 0):
        assert not any(data.entries[i]["seen"] for i in val)
        assert set(train) | set(val) == set(range(len(data.entries))) and not set(train) & set(val)
    for kwargs, msg in ((dict(regroup=True), "groups differ"), (dict(threshold=0.9), "dedup threshold"),
                        (dict(sources=["deeprtl"]), "training sources"), (dict(drop={"205_counter"}), "not in its dedup.csv"),
                        (dict(match=0.7), "leakage_threshold"), (dict(config="default"), "other training texts"),
                        (dict(config="nowhere"), "not in mlops/configs")):
        shutil.rmtree(leak)
        write_leakage(leak, cache, **kwargs)
        with pytest.raises(SystemExit, match=msg):
            CircuitNetData(read_kernel_config(base), cfg)


def test_missing_target_values(kc):
    """A design without a target value is dropped (and listed) or stops, as targets.drop_missing says."""
    import numpy as np
    from ppa_kernel.inputs.config import load_kernel_config
    from ppa_kernel.inputs.targets import TARGETS, register_target
    from ppa_kernel.run.runner import KernelRun
    path, _ = kc
    register_target("toy_gap")(lambda entries, data: np.array([np.nan if e["id"] == "104_mac" else 2.0 + i
                                                               for i, e in enumerate(entries)]))
    try:
        over = ['targets.names=["toy_a","toy_gap"]', "targets.transforms.toy_gap=\"none\""]
        run = KernelRun(load_kernel_config(path, over), verbose=False)
        assert run.targets.dropped == ["104_mac"] and "104_mac" not in run.ids and run.N == 3
        with pytest.raises(SystemExit, match="drop_missing"):
            KernelRun(load_kernel_config(path, over + ["targets.drop_missing=false"]), verbose=False)
    finally:
        TARGETS.pop("toy_gap", None)


def test_ignore_seen_uses_all_groups_and_distinct_fingerprint(trained_run, tmp_path):
    from config import load_config
    from ppa_kernel.inputs.config import read_kernel_config
    from ppa_kernel.inputs.dataset import CircuitNetData
    from ppa_kernel.run.store import fingerprint

    path, run = trained_run
    cache = run.parents[1] / "cache"
    cfg = load_config(path)
    leak = write_leakage(tmp_path / "leak", cache, leaked=("205_counter",), other_kept=True)
    base = kernel_config(tmp_path, path, leak)

    default_data = CircuitNetData(read_kernel_config(base), cfg)
    ign_data = CircuitNetData(read_kernel_config(base, ["dataset.ignore_seen=true"]), cfg)

    assert default_data.n_seen == 1
    assert ign_data.n_seen == 0
    assert len(ign_data.entries) == len(default_data.entries) == 4
    assert fingerprint(ign_data.fingerprint()) != fingerprint(default_data.fingerprint())

    folds = ign_data.folds(2, 0)
    assert len(folds) == 2
    assert sorted(i for _, va in folds for i in va) == [0, 1, 2, 3]

    # Also allowed without leakage_dir when ignore_seen=true
    no_leak = CircuitNetData(read_kernel_config(base, ["dataset.leakage_dir=null", "dataset.ignore_seen=true"]), cfg)
    assert no_leak.n_seen == 0 and no_leak.leakage_dir is None
    assert fingerprint(no_leak.fingerprint()) != fingerprint(default_data.fingerprint())

    with pytest.raises(ValueError, match="ignore_seen"):
        read_kernel_config(base, ['dataset.ignore_seen="yes"'])
