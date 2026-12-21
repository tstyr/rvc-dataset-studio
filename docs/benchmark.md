# Windows verification and benchmark

Tested on Windows 11 Pro build 26300, Radeon RX 7600, display driver
32.0.32031.5009, CPython 3.12.13. A 21.015-second two-channel WAV was generated
from Windows speech synthesis of original text and added 196 Hz / 293.7 Hz
tones. All separation runs used FP32 and a batch of one. Measurements are
wall-clock time from session/model creation through stem inference, before
writing the stems. RTF is elapsed seconds divided by the audio duration.

| Model and GPU/runtime | Segment | Elapsed | RTF |
|---|---:|---:|---:|
| Kim Vocal 2 / DirectML 1.24.4, RX 7600 | 5.921 s | 4.36 s | 0.207 |
| Kim Vocal 2 / DirectML, repeat in Studio pipeline | 5.921 s | 1.78 s | 0.085 |
| BS-RoFormer viperx / TheRock on RX 7600 | 6.000 s | 63.97 s | 3.044 |
| Kim Vocal 2 / ONNX Runtime CPU 1.32.0 | 5.921 s | 17.69 s | 0.842 |

The recordings are diagnostic inputs. No SNR or separation-quality benchmark
was established using a labeled music corpus. A later DirectML run returned
a localized provider error and used CPU fallback. Another source in the same job
ran on DirectML. Runtime timings vary with warm-up, other workloads and
available memory. A separate three-second ROCm test hit an allocator error
with the six-second segment setting. The worker retried with a three-second
segment and completed on the RX 7600, reporting 1,376,188,416 bytes of peak
PyTorch allocation on the successful attempt.

Other checks on this host included two real NASA speech recordings acquired
with one batch of yt-dlp URLs, one duplicated URL in that batch, a Japanese/space
project path, playback decoding of 4,096 vocal samples via Qt Multimedia,
speaker reference similarity, a pyannote overlap candidate, a DirectML pause
and cancellation after the first inference chunk, and successful resume from
the previous conversion checkpoint. The published `rvc-rocm-windows`
`v0.1.0-alpha.1` preprocessor accepted all four mono 40 kHz WAVs
of 3.24–7.14 seconds, using `Skip` cutting and `none` normalization.
The portable CPU build installed its own Python and opened the project after
the entire folder was moved to a different Japanese/space path.

- [NASA Apollo 11 source and licensing](https://commons.wikimedia.org/wiki/File:Neil_Armstrong_small_step.wav)
- [NASA Apollo 13 source and licensing](https://commons.wikimedia.org/wiki/File:Apollo13-wehaveaproblem_edit_1.ogg)

## GTX 1070

Kim Vocal 2 on DirectML processed a 21 s synthetic fixture in 1.89 s and a 60 s fixture in
3.90 s (median of three fresh projects each). See [the GTX 1070 record](gtx1070-validation.md)
for the method and VRAM. BS-RoFormer viperx on CUDA Legacy (FP32, 6.0 s segments) took 20.58 s for the
21 s fixture and 38.02 s for the 60 s fixture (medians of three).

## Repeat the measurement

Select a source, model and backend, then use **Diagnostics → benchmark**. This
runs a fresh inference and records the processed audio duration, elapsed
seconds, actual worker, segment and batch settings, and fallback diagnostics.
Disable CPU fallback when verifying that a specific GPU ran the graph.
Save logs without exposing private recordings, paths or URL query strings.
