# Phase 0 research

Reviewed on 2026-12-22. The implementation uses upstream tools and runtimes
through their public interfaces. The following projects informed design choices.

| Project | Observations | License decision |
|---|---|---|
| [tstyr/rvc-rocm-windows](https://github.com/tstyr/rvc-rocm-windows) | Applio fork with an isolated CPython 3.12 and TheRock nightly for gfx1102. Preprocessing accepts a WAV directory, `Skip` cutting and `none` normalization. | MIT. Integrate through the WAV directory and settings. |
| [tstyr/rvc-realtime](https://github.com/tstyr/rvc-realtime) | VCClient fork evaluates DirectML and native Windows inference on the RX 7600. Its streaming settings are distinct from offline separation. | Root LICENSE starts with MIT terms and the w-okada notice. GitHub reports NOASSERTION. Inspect component notices before reusing code. |
| [IAHispano/Applio](https://github.com/IAHispano/Applio) | Gradio UI and RVC slicing, filtering, feature extraction and training. Input audio is separate from experiment intermediates. | MIT source. Check upstream terms for use of the official distribution. |
| [a-cifrodelli/vox-refine](https://github.com/a-cifrodelli/vox-refine) | FastAPI/WebSocket interface around audio-separator, Silero VAD, slicing and loudness processing. Splits CUDA and DirectML requirements. | MIT. Referenced architecture only. |
| [MrMcEpic/voice-dataset-prep](https://github.com/MrMcEpic/voice-dataset-prep) | CLI stages for acquisition, extraction, isolation, diarization and dataset preparation, driven by config and uv. | No repository license found. No code reused. |
| [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | MDX via ONNX and BS-RoFormer via PyTorch. Upstream documents MDX on DirectML and memory constraints for PyTorch MDXC on DirectML. | MIT for application code. Evaluate each checkpoint separately. |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | CLI acquisition, download archives, stable progress templates and FFmpeg integration. Current YouTube support uses EJS and an external JS runtime. | Unlicense for the Python package. Standalone bundles have additional licenses. |

## GPU strategy

Use independent Python interpreters per inference stack to keep the identical
`onnxruntime` module names and incompatible Torch variants isolated. DirectML
MDX uses the DXGI adapter index and the actual model graph. Radeon PCI hardware
is selected by dedicated memory and successful inference, with no card-name
rule. Windows CIM AdapterRAM is 32-bit and can underreport an 8 GiB adapter.

The [TheRock documentation](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
lists `device-gfx1102` for the RX 7600. The RVC fork pins PyTorch
`2.15.0+rocm10.3.0a20261124` and HIP `7.18.26470`. A read-only import in one
existing installation failed inside `rocm_sdk.find_libraries`. Another local
installation passed the GPU FFT smoke test and ran Studio's BS-RoFormer FP32
worker with an isolated dependency overlay on this RX 7600. Existing installations
were used read-only.

GTX 1070 is Pascal, compute capability 6.1. Use a separate FP32 worker and
verify its compiled architectures and actual inference. PyTorch's
[CUDA 12.6 packaging notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
covers the end of Pascal support in newer wheels. The
[2.7.1 cu118 packages](https://pytorch.org/get-started/previous-versions/)
are a separate candidate. RTX validation depends on architecture and its driver.
