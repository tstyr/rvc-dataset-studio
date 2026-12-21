"""Dispatch source separation to isolated runtimes."""

import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from rvcstudio.control import Control, run_process
from rvcstudio.gpu import python_for
from rvcstudio.models import Model

OOM_TERMS = (
    "out of memory",
    "outofmemory",
    "failed to allocate",
    "0x8007000e",
    "bad allocation",
    "bad_alloc",
    "cudnn_status_alloc_failed",
    "hiperroroutofmemory",
)


_INSTALLED_WORKER = (
    "import runpy, sys; sys.path.append(sys.argv.pop(1)); "
    "runpy.run_module('rvcstudio.worker', run_name='__main__', alter_sys=True)"
)


def worker_command(python: str, backend: str, args: list[str]) -> tuple[list[str], str | None]:
    """Return the worker command and the PYTHONPATH entry it needs.

    From a source tree, the directory holding only ``rvcstudio`` goes first on PYTHONPATH.
    When Studio is installed, that directory is the Studio environment's site-packages. Putting
    it first would shadow the worker's own onnxruntime-directml or torch with Studio's CPU
    builds, so it is appended to ``sys.path`` instead. The worker's own packages win and Studio's
    copy of ``rvcstudio`` remains available to interpreters that do not have it installed.
    """
    package_parent = Path(__file__).resolve().parent.parent
    if package_parent.name.lower() == "site-packages":
        return [python, "-c", _INSTALLED_WORKER, str(package_parent), backend, *args], None
    return [python, "-m", "rvcstudio.worker", backend, *args], str(package_parent)


def runtime_call(backend: str, args: list[str], control: Control) -> dict:
    result = {}

    def on_line(line: str):
        if line.startswith("STUDIO "):
            event = json.loads(line[7:])
            if "result" in event:
                result.update(event["result"])
            if "progress" in event:
                control.report(event.get("stage", backend), event["progress"])

    setting = f"RVCSTUDIO_{backend.upper().replace('-', '_')}_PACKAGES"
    overlay = os.environ.get(setting)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command, source = worker_command(python_for(backend), backend, args)
    paths = [item for item in (source, overlay) if item]
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths)
    else:
        env.pop("PYTHONPATH", None)
    run_process(command, control, on_line, env=env)
    if not result:
        raise RuntimeError(f"The {backend} worker returned no result")
    return result


def separate(
    model: Model,
    weights: Path,
    source: Path,
    vocals: Path,
    instrumental: Path,
    requested: str,
    control: Control,
    *,
    fallback=True,
) -> dict:
    compatible = {
        "mdx": ("directml", "cuda", "cpu"),
        "bs-onnx": ("cpu",),
        "bs-torch": ("rocm", "cuda", "cuda-legacy", "cpu"),
    }[model.family]
    if requested == "auto":
        # The no-CPU-fallback option must also hold when the backend is chosen automatically.
        choices = tuple(backend for backend in compatible if fallback or backend != "cpu")
        if not choices:
            raise RuntimeError(
                f"No GPU backend is available for {model.family} models and CPU fallback is disabled"
            )
    else:
        choices = (requested,)
        if requested != "cpu" and fallback:
            choices += ("cpu",)
    errors = []
    with tempfile.TemporaryDirectory(prefix=".inference-", dir=vocals.parent) as sandbox:
        pause_file = Path(sandbox) / "paused"
        manifest = Path(sandbox) / "model.json"
        manifest.write_text(json.dumps(asdict(model)), encoding="utf-8")
        control.pause_file = pause_file
        try:
            for backend in choices:
                if backend not in compatible:
                    errors.append(f"{backend}: incompatible with {model.family}")
                    continue
                scales = (
                    (1, 2, 4)
                    if model.family == "bs-torch"
                    else (1, 2)
                    if model.family == "mdx" and backend != "cpu"
                    else (1,)
                )
                for scale in scales:
                    control.report(f"separation · {backend}", None)
                    try:
                        result = runtime_call(
                            backend,
                            [
                                str(manifest),
                                str(weights),
                                str(source),
                                str(vocals),
                                str(instrumental),
                                str(scale),
                                str(pause_file),
                            ],
                            control,
                        )
                        return {**result, "attempt_failures": errors}
                    except (OSError, RuntimeError) as exc:
                        errors.append(f"{backend} x{scale}: {str(exc)[-3500:]}")
                        failure = str(exc).lower()
                        retry = any(term in failure for term in OOM_TERMS) or (
                            backend == "rocm" and "no kernel image is available" in failure
                        )
                        if not retry:
                            break
        finally:
            control.pause_file = None
    raise RuntimeError("Separation failed\n" + "\n".join(errors))


def runtime_info() -> dict:
    return {"python": sys.version.split()[0], "platform": sys.platform}
