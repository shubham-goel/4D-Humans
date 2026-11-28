import importlib.util
import math
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeArray:
    def __init__(self, data):
        self._data = list(data)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeArray(self._data[item])
        return self._data[item]

    def mean(self):
        if not self._data:
            raise AssertionError("mean() should not be called on an empty slice")
        return sum(self._data) / len(self._data)


def _load_pose_utils(monkeypatch):
    try:
        import numpy as np  # noqa: F401
        _ = np.ndarray
        import torch  # noqa: F401
    except Exception:
        np_mod = types.ModuleType("numpy")
        np_mod.array = object
        np_mod.zeros = lambda shape: _FakeArray([0.0] * shape[0])

        def _concatenate(seq, axis=0):
            if not seq:
                raise ValueError("need at least one array to concatenate")
            return seq[0]

        np_mod.concatenate = _concatenate
        monkeypatch.setitem(sys.modules, "numpy", np_mod)

        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        monkeypatch.setitem(sys.modules, "torch", torch_mod)

    hmr2_pkg = types.ModuleType("hmr2")
    hmr2_pkg.__path__ = [str(REPO_ROOT / "hmr2")]
    utils_pkg = types.ModuleType("hmr2.utils")
    utils_pkg.__path__ = [str(REPO_ROOT / "hmr2" / "utils")]
    monkeypatch.setitem(sys.modules, "hmr2", hmr2_pkg)
    monkeypatch.setitem(sys.modules, "hmr2.utils", utils_pkg)

    spec = importlib.util.spec_from_file_location(
        "hmr2.utils.pose_utils",
        REPO_ROOT / "hmr2" / "utils" / "pose_utils.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hmr2.utils.pose_utils"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_evaluator_pck_compute_pcks_when_empty(monkeypatch):
    pose_utils = _load_pose_utils(monkeypatch)
    evaluator_pck = pose_utils.EvaluatorPCK(thresholds=[0.05, 0.1])

    assert evaluator_pck.compute_pcks() == []


def test_evaluator_pck_get_metrics_dict_when_empty(monkeypatch):
    pose_utils = _load_pose_utils(monkeypatch)
    evaluator_pck = pose_utils.EvaluatorPCK(thresholds=[0.05, 0.1])

    assert evaluator_pck.get_metrics_dict() == {}


def test_evaluator_get_metrics_dict_when_empty_with_pck(monkeypatch):
    pose_utils = _load_pose_utils(monkeypatch)
    evaluator = pose_utils.Evaluator(
        dataset_length=10,
        keypoint_list=[0],
        pelvis_ind=0,
        metrics=["mode_kpl2"],
        pck_thresholds=[0.05, 0.1],
    )

    metrics = evaluator.get_metrics_dict()
    assert list(metrics.keys()) == ["mode_kpl2"]
    assert math.isnan(metrics["mode_kpl2"])
