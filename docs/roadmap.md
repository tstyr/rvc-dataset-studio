# Development roadmap

| Phase | Status | Scope |
|---|---|---|
| 0 | Done | Source and license review, public repository, Windows and Linux CI |
| 1 | Verified on RX 7600 | FFmpeg, MDX on DirectML, BS-RoFormer on TheRock, slicing and RVC preprocessing of exported 40 kHz WAVs |
| 2 | Implemented and tested | yt-dlp batch acquisition, original preservation, cleanup, quality and checkpoint resume |
| 3 | Implemented and tested | Eleven desktop pages, two themes, Japanese and English controls, Qt playback and plots |
| 4 | Implemented | Speaker embedding, reference similarity and optional pyannote overlap, duplicates, pitch and model audition. Accuracy on representative multilingual and singing data is pending. |
| 5 | GTX 1070 partly verified | Pascal: MDX on DirectML with the real model and the CUDA Legacy Torch path with random weights passed ([evidence](gtx1070-validation.md)). BS-RoFormer weights on the GTX 1070 are blocked on checkpoint terms. RTX validation is pending. [Test procedure](compatibility.md) |
| 6 | Alpha distribution | Windows setup and portable builder. Fresh portable CPython and dependencies were installed and the app opened after moving the folder to a Japanese/space path. Validate brand-new workstation setup and broader driver combinations. |

## Follow-up validation

- Measure separation quality on a licensed music set with reference stems and
  calibrate the estimated quality thresholds. Expand tests for multilingual
  speakers and singing.
- Run BS-RoFormer weights on the GTX 1070 once their terms are approved, check the desktop and the RVC
  preprocessor on that host, and verify NVIDIA runtime installation and real inference on RTX.
  Verify the ROCm wheel setup on another clean Windows 11 host.
- Exercise physical VRAM exhaustion on additional devices. The RX 7600
  recovered a real ROCm allocation failure by reducing the inference segment.
  CI covers the retry and fallback control flow with simulated failures.
- Investigate streaming input for very long recordings and independent quality
  validation of the experimental quantized BS-RoFormer ONNX graph.

Open items from the GTX 1070 run (pull requests not yet opened, GUI and RVC preprocessor checks, free-VRAM aware automatic
selection) are listed in [the GTX 1070 record](gtx1070-validation.md).

See [compatibility](compatibility.md) and [benchmark evidence](benchmark.md).
