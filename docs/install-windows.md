# Windows installation and release

Use Windows 11 x64 with [uv](https://docs.astral.sh/uv/getting-started/installation/)
and [FFmpeg](https://ffmpeg.org/download.html) available. Set
`RVCSTUDIO_FFMPEG` to an absolute ffmpeg.exe path if it is outside PATH. Supply
Deno, or another extractor-supported JavaScript runtime, for sites that need it.
The scripts create app-owned environments and leave other Python environments
and GPU drivers alone. Use a writable folder and allow space for the optional
model, with approximately 640 MB for the Torch BS-RoFormer model alone.

```powershell
.\scripts\setup-windows.ps1 -Backend DirectML -Speaker
.\Start-Studio.bat
```

The setup uses Python 3.12. Take the default DirectML MDX path for the RX 7600.
For a GTX 1070 (Pascal), add `-Backend CUDA-Legacy` for the cu118 Torch worker and keep DirectML
for MDX; the tested steps are in [GTX 1070 validation](gtx1070-validation.md).
Use `-Backend CPU` to install the desktop and CPU inference from the same setup.
For a GPU worker added after the desktop, use `-SkipStudio` to keep the app
environment. Models are acquired after the user chooses them. The files are
cached separately from the source and release zip.

## TheRock

To create a Studio-managed environment, pass the GPU target from the TheRock
[device table](https://github.com/ROCm/TheRock/blob/main/RELEASES.md).

```powershell
.\scripts\setup-windows.ps1 -Backend ROCm -RocmDevice gfx1102 -SkipStudio
```

The default Torch version matches this project's tested RX 7600 nightly.
A working existing interpreter can be used read-only. Install the RoFormer
adapter dependencies into a separate overlay folder and set the two variables
in the shell from which Studio runs. `uv pip install --target studio-rocm-overlay
--no-deps bs-roformer==0.3.10 rotary-embedding-torch==0.9.2 beartype` assumes that
the existing interpreter already supplies NumPy, SciPy, SoundFile, WebRTC VAD,
Torch and einops. For the separation worker, Torch and the audio libraries
must be compatible with that interpreter.

```powershell
$env:RVCSTUDIO_ROCM_PYTHON = 'C:\path\to\working\Scripts\python.exe'
$env:RVCSTUDIO_ROCM_PACKAGES = (Resolve-Path .\studio-rocm-overlay).Path
.\runtimes\studio\Scripts\rvc-dataset.exe debug rocm
.\Start-Studio.bat
```

Set `RVCSTUDIO_DIRECTML_PYTHON`, `RVCSTUDIO_CUDA_PYTHON`,
`RVCSTUDIO_CUDA_LEGACY_PYTHON` or `RVCSTUDIO_CPU_PYTHON` to override other workers.

## Local speaker models

Install with `-Speaker`, then select the ONNX embedding model in **Speakers**.
The [Sherpa-ONNX model release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
provides a WeSpeaker ResNet34-LM candidate. For overlap candidates, use the
`model.onnx` in the optional
[Sherpa-ONNX pyannote segmentation archive](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models).
Confirm the applicable model terms before use.

## Release ZIP

The release source ZIP contains the Windows setup scripts and desktop launcher.
Extract it to a writable directory to initialize its local environments. The
wheel contains the Python application. Models, project data, drivers, FFmpeg,
and preinstalled runtimes are supplied independently. See
[the roadmap](roadmap.md) for tested and outstanding distribution paths.

Build a relocatable CPU folder with `scripts/setup-portable.ps1 -Destination
'C:\Studio Portable' -Speaker`. The folder includes CPython, the application,
its Python dependencies, and a relative launcher. Settings and model files go
in its local `data` folder. FFmpeg remains an external prerequisite. On a system
with a configured GPU worker, set the relevant interpreter variable from the
same shell before launching it.

To prepare a release, run CI and build with `python -m build`. Create the source
ZIP from the reviewed commit using `git archive`, inspect the contents, and
attach the ZIP, wheel and checksums to the GitHub prerelease.
