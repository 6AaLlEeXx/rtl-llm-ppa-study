"""Moved code keeps its old names: data / training / loading / encoders / configs now live in mlops/.

What must hold: the old package names (and their submodules) import the very same modules; a pickle made
before the move (it stores ``encoders.simple_features...`` module paths) still loads; presets are found by
name and by their old ``configs/...`` path; a config of one's own outside the presets folder can still
``"extends"`` a preset by name.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys

from conftest import ROOT


def test_old_package_names_are_the_same_modules():
    import importlib
    import mlops  # noqa: F401  (installs the old names, as importing config or any project module does)
    for old in ("data.pipeline", "data.registry", "training.trainer", "loading", "loading.model", "loading.weights",
                "encoders.diffusion_rtl.readout", "encoders.causal_lm", "encoders.simple_features.base"):
        assert importlib.import_module(old) is importlib.import_module(f"mlops.{old}"), old
    from loading import load_model  # noqa: F401
    from mlops.loading.registry import family_package
    assert family_package("diffusion").__name__ == "mlops.encoders.diffusion_rtl"


def test_a_pickle_from_before_the_move_still_loads():
    from mlops.encoders.simple_features.hardware_stats import HardwareStats
    obj = HardwareStats(backend="regex")
    old = pickle.dumps(obj, protocol=0).replace(b"mlops.encoders.", b"encoders.")      # as written before the move
    assert b"mlops" not in old
    back = pickle.loads(old)
    assert type(back) is HardwareStats and back.__dict__.keys() == obj.__dict__.keys()
    from mlops.encoders.simple_features.base import _Unpickler                # what the features code uses to load
    import io
    for prefix in (b"encoders.", b""):                                        # both earlier package locations
        blob = pickle.dumps(obj, protocol=0).replace(b"mlops.encoders.", prefix)
        assert type(_Unpickler(io.BytesIO(blob)).load()) is HardwareStats


def test_old_names_work_in_a_fresh_process_after_importing_the_project():
    code = "import sys; sys.path.insert(0, %r); import config; import loading, data.pipeline; print(loading.__name__)" % str(ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "mlops.loading"


def test_presets_by_name_old_path_and_extends_from_outside(tmp_path):
    from config import CONFIGS_DIR, load_config
    assert CONFIGS_DIR == ROOT / "mlops" / "configs" and (CONFIGS_DIR / "default.json").exists()
    by_name = load_config("llada_instruct.json")
    by_old_path = load_config("configs/llada_instruct.json")
    assert {k: v for k, v in by_name.items() if k != "_overrides"} == {k: v for k, v in by_old_path.items() if k != "_overrides"}
    mine = tmp_path / "configs" / "mine.json"                  # e.g. a user's own config in the old folder
    mine.parent.mkdir()
    mine.write_text(json.dumps({"extends": "llada_instruct.json", "run_name": "mine"}))
    cfg = load_config(str(mine))
    assert cfg["run_name"] == "mine" and cfg["model"] == by_name["model"]
