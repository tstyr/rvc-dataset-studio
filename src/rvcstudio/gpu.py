"""GPU adapter enumeration and interpreter routing."""

import ctypes as c
import json
import os
import sys
import uuid
from pathlib import Path

from rvcstudio.control import python_console

BACKENDS = ("rocm", "directml", "cuda", "cuda-legacy", "cpu")


def python_for(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}")
    setting = f"RVCSTUDIO_{backend.upper().replace('-', '_')}_PYTHON"
    configured = os.environ.get(setting)
    if configured:
        return str(Path(configured).resolve(strict=True))
    root = Path(python_console()).parent.parent
    for path in (
        root.parent / backend / "Scripts" / "python.exe",
        root / "runtimes" / backend / "Scripts" / "python.exe",
        root.parent / "runtimes" / backend / "Scripts" / "python.exe",
        root.parent / f".venv-{backend}" / "Scripts" / "python.exe",
    ):
        if path.is_file():
            return str(path)
    if backend == "cpu":
        return python_console()
    raise RuntimeError(f"Configure the isolated {backend} interpreter via {setting}")


class AdapterDesc(c.Structure):
    _fields_ = [
        ("name", c.c_wchar * 128),
        ("vendor", c.c_uint32),
        ("device", c.c_uint32),
        ("subsystem", c.c_uint32),
        ("revision", c.c_uint32),
        ("dedicated", c.c_size_t),
        ("system", c.c_size_t),
        ("shared", c.c_size_t),
        ("luid", c.c_uint64),
        ("flags", c.c_uint32),
    ]


def dxgi_adapters() -> list[dict]:
    if sys.platform != "win32":
        return []

    def method(pointer, index, result, *args):
        table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(result, c.c_void_p, *args)(table[index])

    factory = c.c_void_p()
    guid = (c.c_ubyte * 16).from_buffer_copy(uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create = c.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    create.restype = c.c_long
    if create(c.byref(guid), c.byref(factory)) < 0:
        return []
    devices = []
    try:
        # IDXGIFactory::EnumAdapters defines ONNX Runtime DirectML device_id ordering.
        enum = method(factory, 7, c.c_long, c.c_uint, c.POINTER(c.c_void_p))
        for index in range(64):
            base = c.c_void_p()
            if enum(factory, index, c.byref(base)) != 0:
                break
            adapter = c.c_void_p()
            adapter_guid = (c.c_ubyte * 16).from_buffer_copy(
                uuid.UUID("29038f61-3839-4626-91fd-086879011a05").bytes_le
            )
            release_args = (2, c.c_ulong)
            try:
                query = method(base, 0, c.c_long, c.c_void_p, c.POINTER(c.c_void_p))
                if query(base, c.byref(adapter_guid), c.byref(adapter)) != 0:
                    continue
                desc = AdapterDesc()
                get_desc = method(adapter, 10, c.c_long, c.POINTER(AdapterDesc))
                if get_desc(adapter, c.byref(desc)) == 0 and not desc.flags & 2:
                    devices.append(
                        {
                            "index": index,
                            "name": desc.name,
                            "vram": desc.dedicated,
                            "vendor": desc.vendor,
                            "device": desc.device,
                        }
                    )
            finally:
                if adapter:
                    method(adapter, *release_args)(adapter)
                method(base, *release_args)(base)
    finally:
        method(factory, 2, c.c_ulong)(factory)
    return devices


def torch_device(backend: str):
    import torch

    if backend == "rocm" and not torch.version.hip:
        raise RuntimeError("The configured PyTorch environment is not a HIP build")
    if backend in {"cuda", "cuda-legacy"} and not torch.version.cuda:
        raise RuntimeError("The configured PyTorch environment is not a CUDA build")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch detected no usable GPU")
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        major, minor = torch.cuda.get_device_capability(index)
        if backend == "cuda-legacy" and (major, minor) != (6, 1):
            continue
        if backend == "cuda" and major < 7:
            continue
        devices.append((props.total_memory, index, props.name))
    if not devices:
        raise RuntimeError(f"No GPU matched {backend}")
    memory, index, name = max(devices)
    return torch.device("cuda", index), {"index": index, "vram": memory, "name": name}


def probe(backend: str) -> dict:
    if backend in {"rocm", "cuda-legacy", "cuda"}:
        import torch

        device, adapter = torch_device(backend)
        value = torch.arange(64, dtype=torch.float32, device=device)
        result = torch.fft.irfft(torch.fft.rfft(value), n=64).cpu()
        if not torch.allclose(value.cpu(), result, atol=1e-4):
            raise RuntimeError("GPU FFT round-trip did not match input")
        return {
            "backend": backend,
            **adapter,
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "cuda": torch.version.cuda,
            "arch_list": torch.cuda.get_arch_list(),
            "fft": "passed",
        }
    import onnxruntime as ort

    return {"backend": backend, "providers": ort.get_available_providers(), "adapters": dxgi_adapters()}


def emit(data: dict):
    print("STUDIO " + json.dumps(data, ensure_ascii=True), flush=True)
