# Architecture

```mermaid
flowchart LR
    Qt["PySide6 desktop"] --> Engine["Project and job engine"]
    CLI["CLI"] --> Engine
    Engine --> Source["Originals, yt-dlp, FFmpeg"]
    Engine --> Backend["Isolated inference worker"]
    Backend --> Catalog["Pinned model cache"]
    Backend --> Stems["Vocals and instrumental"]
    Stems --> Review["Cleanup, splitting and review"]
    Source --> Review
    Review --> Export["WAV, JSON, CSV or ZIP"]
```

The CLI and desktop call the same engine. A project stores byte-for-byte copies
of imports and writes derived outputs under each source's hash. FFmpeg makes
44.1 kHz float input WAVs. Separation uses stereo until inference has finished.
Analysis and export operate on mono. A project-level lock prevents concurrent
writers. The project JSON and cached stage files are replaced atomically.
Identical inputs share their original. URL hashes avoid repeating a successful
download and the yt-dlp media-ID output also coalesces aliases within a project.

Stage keys include the input identity, model metadata and processing settings.
Resume reuses committed conversion, stems, cleaning and clip analysis. If cancellation
interrupts a worker, Studio restarts the unfinished stage on resume. The GUI can
pause at chunk or stage checkpoints. FFmpeg and yt-dlp can finish their current
subprocess on pause. Cancel interrupts the child process tree.

GPU execution runs in isolated interpreters. DirectML and CUDA ONNX sessions
require model operations to appear on the selected execution provider in the
runtime profile. CPU may execute framework operations in a heterogeneous GPU
graph. Torch workers use the selected device for the inference tensor and verify
the output tensor device. FP32 is the default. The Torch worker selects a
conservative segment and batch size from dedicated VRAM. On recognized allocation
failures it retries with smaller batches and segments. MDX's graph fixes both
dimensions and can retry in a new process before CPU fallback.

## Measurement and review

| Field | Basis |
|---|---|
| Noise | Tenth percentile of 20 ms RMS and contrast against the 80th percentile |
| Reverb tails | Median signal level for short, quiet decays after louder frames |
| Level | Clip RMS and peak in dBFS |
| Clipping | Fraction of samples near digital full scale in the signal and original mix |
| Silence | Fraction of 20 ms RMS windows under the configured threshold |
| BGM | Absolute waveform correlation of the vocal and instrumental stems, when available |
| Speaker | Cosine similarity to a reference and local embedding clusters. Optional pyannote segmentation estimates overlap from intersecting diarization intervals |
| Duplicate | 8 kHz PCM digest and duration-matched acoustic-signature similarity |
| Pitch | Voiced-frame autocorrelation and the observed pitch distribution |
| Length | Sample count and flags for short clips or cuts in active audio |

The score and overlap values are estimates. Silence-free clips and singing can
confound noise and speaker measures. The speech preset combines RMS and WebRTC
VAD. The singing preset uses RMS, with a longer gap requirement and no speech
VAD filtering. When no quiet boundary fits the maximum, the lowest RMS point
near the limit is used and flagged for review. A user decision overrides
the automatic status and survives a restart. JSON and CSV retain quality results
for excluded clips. Training reads the exported WAV directory.
