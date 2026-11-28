import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _stub_renderer_deps(monkeypatch):
    # Ensure hmr2.utils package exists without executing hmr2/utils/__init__.py
    hmr2_pkg = types.ModuleType("hmr2")
    hmr2_pkg.__path__ = [str(REPO_ROOT / "hmr2")]
    utils_pkg = types.ModuleType("hmr2.utils")
    utils_pkg.__path__ = [str(REPO_ROOT / "hmr2" / "utils")]
    monkeypatch.setitem(sys.modules, "hmr2", hmr2_pkg)
    monkeypatch.setitem(sys.modules, "hmr2.utils", utils_pkg)

    render_openpose_mod = types.ModuleType("hmr2.utils.render_openpose")
    render_openpose_mod.render_openpose = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "hmr2.utils.render_openpose", render_openpose_mod)

    torch_mod = types.ModuleType("torch")
    torch_nn_mod = types.ModuleType("torch.nn")
    torch_nn_f_mod = types.ModuleType("torch.nn.functional")
    torch_mod.nn = torch_nn_mod
    torch_nn_mod.functional = torch_nn_f_mod
    torch_mod.Tensor = object
    torch_mod.tensor = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_nn_f_mod)

    tv_mod = types.ModuleType("torchvision")
    tv_utils_mod = types.ModuleType("torchvision.utils")
    tv_utils_mod.make_grid = lambda *args, **kwargs: None
    tv_mod.utils = tv_utils_mod
    monkeypatch.setitem(sys.modules, "torchvision", tv_mod)
    monkeypatch.setitem(sys.modules, "torchvision.utils", tv_utils_mod)

    np_mod = types.ModuleType("numpy")
    np_mod.pi = 3.141592653589793
    np_mod.array = lambda x, *a, **kw: x
    np_mod.ones = lambda *a, **kw: [1.0]
    np_mod.arange = lambda n: list(range(n))
    monkeypatch.setitem(sys.modules, "numpy", np_mod)

    pyrender_mod = types.ModuleType("pyrender")
    pyrender_mod.Node = object
    monkeypatch.setitem(sys.modules, "pyrender", pyrender_mod)

    for name in ("trimesh", "cv2"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    yacs_mod = types.ModuleType("yacs")
    yacs_cfg_mod = types.ModuleType("yacs.config")
    yacs_cfg_mod.CfgNode = object
    yacs_mod.config = yacs_cfg_mod
    monkeypatch.setitem(sys.modules, "yacs", yacs_mod)
    monkeypatch.setitem(sys.modules, "yacs.config", yacs_cfg_mod)


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "module_rel",
    [
        "hmr2/utils/mesh_renderer.py",
        "hmr2/utils/renderer.py",
    ],
)
@pytest.mark.parametrize("platform_name", ["darwin", "win32"])
def test_non_linux_does_not_force_egl(monkeypatch, module_rel, platform_name):
    _stub_renderer_deps(monkeypatch)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.setattr(sys, "platform", platform_name)

    mod_name = "hmr2.utils." + Path(module_rel).stem
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    _load_module_from_path(mod_name, REPO_ROOT / module_rel)

    assert "PYOPENGL_PLATFORM" not in os.environ


@pytest.mark.parametrize(
    "module_rel",
    [
        "hmr2/utils/mesh_renderer.py",
        "hmr2/utils/renderer.py",
    ],
)
def test_linux_defaults_to_egl_when_unset(monkeypatch, module_rel):
    _stub_renderer_deps(monkeypatch)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")

    mod_name = "hmr2.utils." + Path(module_rel).stem
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    _load_module_from_path(mod_name, REPO_ROOT / module_rel)

    assert os.environ.get("PYOPENGL_PLATFORM") == "egl"


def _run_default_predictor_lazy(monkeypatch, fake_model, cuda_available: bool):
    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    torch_mod.device = lambda d: d
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    d2_mod = types.ModuleType("detectron2")
    d2_data = types.ModuleType("detectron2.data")
    d2_data.MetadataCatalog = types.SimpleNamespace(get=lambda *a, **kw: None)
    d2_trans = types.ModuleType("detectron2.data.transforms")
    d2_ckpt = types.ModuleType("detectron2.checkpoint")
    d2_ckpt.DetectionCheckpointer = lambda m: types.SimpleNamespace(load=lambda p: None)
    d2_cfg = types.ModuleType("detectron2.config")

    class _FakeCfgNode:
        pass

    d2_cfg.CfgNode = _FakeCfgNode
    d2_cfg.instantiate = lambda x: x
    monkeypatch.setitem(sys.modules, "detectron2", d2_mod)
    monkeypatch.setitem(sys.modules, "detectron2.data", d2_data)
    monkeypatch.setitem(sys.modules, "detectron2.data.transforms", d2_trans)
    monkeypatch.setitem(sys.modules, "detectron2.checkpoint", d2_ckpt)
    monkeypatch.setitem(sys.modules, "detectron2.config", d2_cfg)

    omega_mod = types.ModuleType("omegaconf")
    omega_mod.OmegaConf = types.SimpleNamespace(
        select=lambda cfg, key, default=None: default
    )
    monkeypatch.setitem(sys.modules, "omegaconf", omega_mod)

    mod = _load_module_from_path(
        "hmr2.utils.utils_detectron2",
        REPO_ROOT / "hmr2" / "utils" / "utils_detectron2.py",
    )

    cfg = types.SimpleNamespace(
        model=fake_model,
        dataloader=types.SimpleNamespace(
            test=types.SimpleNamespace(
                mapper=types.SimpleNamespace(augmentations=[], image_format="BGR")
            )
        ),
    )
    return mod.DefaultPredictor_Lazy(cfg)


@pytest.mark.parametrize(
    ("cuda_available", "expected_device"),
    [(False, "cpu"), (True, "cuda")],
)
def test_default_predictor_lazy_device_selection(
    monkeypatch, cuda_available, expected_device
):
    class _FakeModel:
        def __init__(self):
            self.eval_called = False
            self.cuda_called = False
            self.moved_to = None

        def eval(self):
            self.eval_called = True
            return self

        def cuda(self):
            self.cuda_called = True
            raise AssertionError("cuda() should not be called directly")

        def to(self, device):
            self.moved_to = device
            return self

    fake_model = _FakeModel()
    predictor = _run_default_predictor_lazy(monkeypatch, fake_model, cuda_available)

    assert predictor.model is fake_model
    assert fake_model.eval_called is True
    assert fake_model.cuda_called is False
    assert fake_model.moved_to == expected_device
