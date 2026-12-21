# Compatibility

| Backend | Model | Hardware evidence |
|---|---|---|
| DirectML / ONNX Runtime 1.24.4 | Kim Vocal 2 MDX | Passed on AMD Radeon RX 7600, Windows 11 Pro 26300 and driver 32.0.32031.5009. Profile recorded 112 DML nodes. DXGI reported 8,548,630,528 bytes dedicated VRAM. |
| ROCm / TheRock | BS-RoFormer FP32 | Passed on the same RX 7600 using CPython 3.12.13, Torch 2.15.0+rocm10.3.0a20261124 and HIP 7.18.26470. Another installed runtime failed during ROCm DLL preload. A repeat returned `hipErrorNoBinaryForGpu`. A separate run recovered from an allocation error by halving its segment to three seconds. |
| CPU / ONNX Runtime 1.32.0 | Kim Vocal 2 MDX | Passed on the same Windows host. Tested with actual inference and through GPU fallback. |
| CPU / ONNX Runtime | Quantized BS-RoFormer | Experimental. This host exhausted available memory in a test of the fixed-shape model. Use the Torch preset on a verified runtime. |
| CUDA | MDX and BS-RoFormer | Implemented. RTX inference, driver combinations and CUDA DLL loading are unverified on hardware. |
| DirectML / ONNX Runtime 1.24.4 | Kim Vocal 2 MDX | Passed on a GTX 1070 8 GB (Pascal, driver 581.57, Windows Server 2025 build 26100): 112 DML nodes, valid stems, 21 s of audio in 1.9 s and 60 s in 3.9 s. See [GTX 1070 validation](gtx1070-validation.md). |
| CUDA Legacy | BS-RoFormer FP32 | Torch 2.7.1+cu118 with `sm_61` kernels, GPU FFT and the real worker path passed on the GTX 1070 and passed again with the real viperx checkpoint on a GTX 1070 (21 s of audio in 20.6 s, 60 s in 38.0 s, peak Torch allocation 1.4 GB). The upstream checkpoint terms remain unconfirmed; use was approved by the project owner. See [GTX 1070 validation](gtx1070-validation.md). |

The compatibility result applies to the listed combination of model, hardware,
runtime and driver. Headless Linux CI runs engine and desktop smoke tests as well.

## NVIDIA hardware verification

1. Check `nvidia-smi` and confirm there is enough free space for the selected
   Torch wheel and the model. Use an isolated Studio installation.
2. For GTX 1070, install with `scripts/setup-windows.ps1 -Backend CUDA-Legacy`.
   Run `rvc-dataset debug cuda-legacy`. Check for the GTX 1070, a successful FFT,
   and Pascal-compatible kernels in `arch_list`. Then use the BS-RoFormer Torch
   model and specify `--backend cuda-legacy --no-cpu-fallback`.
3. For a compatible RTX, install with `-Backend CUDA`, then run
   `rvc-dataset debug cuda`. Test both models with `--backend cuda --no-cpu-fallback`.
   Check [PyTorch releases](https://pytorch.org/get-started/previous-versions/)
   and [CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
   when selecting newer wheels.
4. Record backend, GPU, driver, VRAM, model, runtime version, actual separation
   output and real-time factor. The hardware validation requires stem inference.

## RVC import

Point the dataset path to the output's `wavs` directory. Match the sample rate
in Studio and training. Select `Skip` cutting and `none` normalization to retain
Studio's segmentation and level. The published Windows ROCm fork version
`v0.1.0-alpha.1` preprocessed all four WAVs from the 40 kHz end-to-end
test at those settings. RVC training remains outside this verification.
