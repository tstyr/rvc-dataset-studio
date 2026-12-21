# RVC Dataset Studio

Prepare an RVC v2 dataset on Windows 11 using local audio, video or supported
media URLs. The desktop app supports two-stem separation, gentle cleanup,
speech and singing presets, speaker review, waveform and spectrogram previews,
quality reports and RVC-compatible WAV export.

Use audio you have permission to download and process.

## Start on Windows

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[FFmpeg](https://ffmpeg.org/download.html). Extract the release ZIP and run
the setup script from its folder.

```powershell
.\scripts\setup-windows.ps1 -Backend DirectML -Speaker
.\Start-Studio.bat
```

Use a project folder for your recordings. Choose a model when the source needs
isolation, run the pipeline, review the clips, then export a folder or ZIP.
Point Applio or rvc-rocm-windows at the exported `wavs` folder. To preserve
Studio's cuts and level, choose `Skip` cutting and `none` normalization.

Use `rvc-dataset --help` from the Studio environment for headless use. The
[Windows guide](docs/install-windows.md) covers isolated GPU workers, local
speaker models and the portable folder builder.

## Verified environments

The Radeon RX 7600 ran both Kim Vocal 2 on DirectML and BS-RoFormer FP32 on
TheRock. The CPU MDX path also ran on the Windows test host. A GTX 1070 ran Kim Vocal 2 on DirectML
and the CUDA Legacy Torch worker with a random-weight network of the production BS-RoFormer
architecture; BS-RoFormer weights on that GPU are blocked on checkpoint terms
([record](docs/gtx1070-validation.md)). RTX hardware runs are pending. See the [compatibility matrix](docs/compatibility.md)
and [measured results](docs/benchmark.md).

[日本語](README.ja.md) · [Architecture](docs/architecture.md) ·
[Research](docs/research.md) · [Roadmap](docs/roadmap.md)
