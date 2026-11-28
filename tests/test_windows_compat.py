import importlib
import os
import sys
import tarfile
import types
from pathlib import Path


def _ensure_yacs_stub(monkeypatch):
    try:
        import yacs.config  # noqa: F401
    except ImportError:
        yacs_mod = types.ModuleType("yacs")
        yacs_cfg_mod = types.ModuleType("yacs.config")

        class _FakeCfgNode(dict):
            def __init__(self, *args, **kwargs):
                super().__init__()

            def __getattr__(self, name):
                if name in self:
                    return self[name]
                child = _FakeCfgNode()
                self[name] = child
                return child

            def __setattr__(self, name, value):
                self[name] = value

            def clone(self):
                return _FakeCfgNode()

            def freeze(self):
                pass

        yacs_cfg_mod.CfgNode = _FakeCfgNode
        yacs_mod.config = yacs_cfg_mod
        monkeypatch.setitem(sys.modules, "yacs", yacs_mod)
        monkeypatch.setitem(sys.modules, "yacs.config", yacs_cfg_mod)


def _import_hmr2_models(monkeypatch):
    _ensure_yacs_stub(monkeypatch)
    sys.modules.pop("hmr2.models", None)
    if "hmr2.configs" not in sys.modules:
        monkeypatch.setenv("HOME", os.path.expanduser("~"))
        importlib.import_module("hmr2.configs")
    try:
        import hmr2.utils  # noqa: F401
    except Exception:
        # Stub hmr2.utils when torch/numpy are unavailable in the test environment
        utils_pkg = types.ModuleType("hmr2.utils")
        utils_pkg.__path__ = [
            str(Path(__file__).resolve().parent.parent / "hmr2" / "utils")
        ]
        monkeypatch.setitem(sys.modules, "hmr2.utils", utils_pkg)
    for submod, attr in (
        ("hmr2.models.smpl_wrapper", "SMPL"),
        ("hmr2.models.hmr2", "HMR2"),
        ("hmr2.models.discriminator", "Discriminator"),
    ):
        if submod not in sys.modules:
            mod = types.ModuleType(submod)
            setattr(mod, attr, object)
            monkeypatch.setitem(sys.modules, submod, mod)
    return importlib.import_module("hmr2.models")


def test_configs_cache_dir_without_home_env(monkeypatch, tmp_path):
    _ensure_yacs_stub(monkeypatch)
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    sys.modules.pop("hmr2.configs", None)

    cfg_mod = importlib.import_module("hmr2.configs")
    expected_home = os.path.expanduser("~")
    assert cfg_mod.CACHE_DIR == os.path.join(expected_home, ".cache")
    assert cfg_mod.CACHE_DIR_4DHUMANS == os.path.join(cfg_mod.CACHE_DIR, "4DHumans")


def test_configs_cache_dir_respects_home_env(monkeypatch, tmp_path):
    _ensure_yacs_stub(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    sys.modules.pop("hmr2.configs", None)

    cfg_mod = importlib.import_module("hmr2.configs")
    assert cfg_mod.CACHE_DIR == os.path.join(str(tmp_path), ".cache")


def test_download_models_extracts_tar_gz_in_python(monkeypatch, tmp_path):
    hmr2_models = _import_hmr2_models(monkeypatch)

    target_dir = tmp_path / "cache with spaces"
    target_dir.mkdir()
    archive_path = target_dir / "hmr2_data.tar.gz"
    src_file = tmp_path / "sample.txt"
    src_file.write_text("hmr2-payload", encoding="utf-8")

    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(src_file, arcname="data/sample.txt")

    def _forbid_os_system(_cmd):
        raise AssertionError("os.system should not be called to extract archives")

    monkeypatch.setattr(os, "system", _forbid_os_system)
    # Recreate archive via cache_url mock to exercise the extraction branch
    archive_bytes = archive_path.read_bytes()
    archive_path.unlink()

    def _fake_cache_url(_url, cache_file_path):
        Path(cache_file_path).write_bytes(archive_bytes)
        return cache_file_path

    monkeypatch.setattr(hmr2_models, "cache_url", _fake_cache_url)

    hmr2_models.download_models(folder=str(target_dir))
    extracted = target_dir / "data" / "sample.txt"
    assert extracted.is_file()
    assert extracted.read_text(encoding="utf-8") == "hmr2-payload"


def test_check_smpl_exists_creates_destination_directory(monkeypatch, tmp_path):
    hmr2_models = _import_hmr2_models(monkeypatch)

    cache_dir = tmp_path / "cache_4dh"
    monkeypatch.setattr(hmr2_models, "CACHE_DIR_4DHUMANS", str(cache_dir))

    local_data = tmp_path / "data"
    local_data.mkdir()
    (local_data / "basicModel_neutral_lbs_10_207_0_v1.0.0.pkl").write_bytes(b"dummy")
    monkeypatch.chdir(tmp_path)

    def _fake_convert_pkl(old_pkl, new_pkl):
        Path(new_pkl).write_bytes(Path(old_pkl).read_bytes())

    monkeypatch.setattr(hmr2_models, "convert_pkl", _fake_convert_pkl)

    assert hmr2_models.check_smpl_exists() is True
    assert (cache_dir / "data" / "smpl" / "SMPL_NEUTRAL.pkl").is_file()
