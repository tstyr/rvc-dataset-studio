import os
import sys

import numpy as np
import pytest

from rvcstudio.control import Control
from rvcstudio.gpu import dxgi_adapters, python_for
from rvcstudio.mdx import Spectrum
from rvcstudio.models import FAST, QUALITY, ModelCache
from rvcstudio.separation import separate
from rvcstudio.worker import demix


def test_overlap_add_is_identity_for_short_and_long_audio():
    transform = Spectrum(128, 32)
    rng = np.random.default_rng(20)

    def predict(block):
        return transform.synthesize(transform.analyze(block), len(block))

    for size in (1, 72, 8000):
        sample = rng.normal(0, 0.1, (size, 2)).astype("float32")
        output = demix(sample, predict, 512, 64, 64, None, "test")
        np.testing.assert_allclose(output, sample, atol=2e-7)
        batched = demix(
            sample,
            lambda blocks: np.stack([predict(block) for block in blocks]),
            512,
            64,
            64,
            None,
            "test",
            batch_size=2,
        )
        np.testing.assert_allclose(batched, sample, atol=2e-7)


def test_oom_retries_with_smaller_torch_segments(monkeypatch, tmp_path):
    calls = []

    def worker(backend, args, _control):
        calls.append((backend, args[-2]))
        if args[-2] == "1":
            raise RuntimeError("HIP out of memory")
        return {"backend": backend, "retry_scale": 2}

    monkeypatch.setattr("rvcstudio.separation.runtime_call", worker)
    path = tmp_path / "data.wav"
    result = separate(QUALITY, path, path, path, path, "rocm", Control())
    assert calls == [("rocm", "1"), ("rocm", "2")]
    assert result["retry_scale"] == 2
    assert len(result["attempt_failures"]) == 1


def test_mdx_falls_back_when_gpu_worker_fails(monkeypatch, tmp_path):
    calls = []

    def worker(backend, _args, _control):
        calls.append(backend)
        if backend == "directml":
            raise RuntimeError("DmlExecutionProvider unavailable")
        return {"backend": backend}

    monkeypatch.setattr("rvcstudio.separation.runtime_call", worker)
    path = tmp_path / "data.wav"
    result = separate(FAST, path, path, path, path, "directml", Control())
    assert calls == ["directml", "cpu"]
    assert result["backend"] == "cpu"


def test_auto_backend_never_uses_cpu_when_fallback_is_disabled(monkeypatch, tmp_path):
    calls = []

    def worker(backend, _args, _control):
        calls.append(backend)
        raise RuntimeError(f"{backend} unavailable")

    monkeypatch.setattr("rvcstudio.separation.runtime_call", worker)
    path = tmp_path / "data.wav"
    with pytest.raises(RuntimeError, match="Separation failed"):
        separate(FAST, path, path, path, path, "auto", Control(), fallback=False)
    assert calls == ["directml", "cuda"]
    calls.clear()
    with pytest.raises(RuntimeError, match="Separation failed"):
        separate(FAST, path, path, path, path, "auto", Control(), fallback=True)
    assert calls == ["directml", "cuda", "cpu"]


def test_installed_worker_keeps_its_own_packages_first(monkeypatch, tmp_path):
    from pathlib import Path

    import rvcstudio.separation as separation

    monkeypatch.setattr(
        separation, "__file__", str(tmp_path / "studio" / "site-packages" / "rvcstudio" / "separation.py")
    )
    command, source = separation.worker_command("python", "directml", ["a", "b"])
    assert source is None
    assert command[:2] == ["python", "-c"] and command[3:] == [
        str((tmp_path / "studio" / "site-packages").resolve()),
        "directml",
        "a",
        "b",
    ]
    monkeypatch.setattr(separation, "__file__", str(tmp_path / "src" / "rvcstudio" / "separation.py"))
    command, source = separation.worker_command("python", "directml", ["a"])
    assert command == ["python", "-m", "rvcstudio.worker", "directml", "a"]
    assert Path(source) == (tmp_path / "src").resolve()


def test_installed_bootstrap_finds_rvcstudio_only_as_a_last_resort(tmp_path):
    import subprocess

    from rvcstudio.separation import _INSTALLED_WORKER

    studio = tmp_path / "studio-site-packages"
    (studio / "rvcstudio").mkdir(parents=True)
    (studio / "rvcstudio" / "__init__.py").write_text("")
    (studio / "rvcstudio" / "worker.py").write_text(
        "import sys\nif __name__ == '__main__':\n    print('ARGS', sys.argv[1:], 'LAST', sys.path[-1])\n"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", _INSTALLED_WORKER, str(studio), "directml", "x"],
        capture_output=True,
        text=True,
        check=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert f"ARGS ['directml', 'x'] LAST {studio}" in result.stdout


def test_auto_backend_requires_a_gpu_family_when_cpu_is_forbidden(tmp_path):
    from rvcstudio.models import QUALITY_ONNX

    path = tmp_path / "data.wav"
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        separate(QUALITY_ONNX, path, path, path, path, "auto", Control(), fallback=False)


def test_bad_model_hash_keeps_previous_cache(monkeypatch, tmp_path):
    import io

    class FakeResponse(io.BytesIO):
        headers = {"Content-Length": "3"}

    monkeypatch.setattr("rvcstudio.models.urlopen", lambda *_args, **_kwargs: FakeResponse(b"bad"))
    cache = ModelCache(tmp_path)
    path = cache.files(FAST)[0]
    path.parent.mkdir()
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="checksum"):
        cache.ensure(FAST, Control())
    assert path.read_bytes() == b"previous"
    assert list(path.parent.iterdir()) == [path]


def test_adapter_contract():
    for adapter in dxgi_adapters():
        assert set(adapter) == {"index", "name", "vram", "vendor", "device"}
        assert adapter["vram"] >= 0


def test_pause_and_cancel_signal():
    from rvcstudio.control import Cancelled

    control = Control()
    control.pause()
    assert not control.running.is_set()
    control.cancel()
    with pytest.raises(Cancelled):
        control.checkpoint()


def test_windows_setup_finds_sibling_worker_and_console_python(monkeypatch, tmp_path):
    studio = tmp_path / "runtimes" / "studio" / "Scripts" / "pythonw.exe"
    directml = tmp_path / "runtimes" / "directml" / "Scripts" / "python.exe"
    directml.parent.mkdir(parents=True)
    directml.touch()
    monkeypatch.setattr(sys, "executable", str(studio))
    monkeypatch.delenv("RVCSTUDIO_DIRECTML_PYTHON", raising=False)
    monkeypatch.delenv("RVCSTUDIO_CPU_PYTHON", raising=False)
    assert python_for("directml") == str(directml)
    assert python_for("cpu") == str(studio.with_name("python.exe"))
