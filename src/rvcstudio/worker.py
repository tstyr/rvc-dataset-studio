"""Native process entry point for isolated inference environments."""

import json
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np

from rvcstudio.control import external_checkpoint
from rvcstudio.gpu import emit, probe
from rvcstudio.media import ANALYSIS_RATE, read_audio, write_wav
from rvcstudio.models import load_model


def demix(audio, predict, length, overlap, edge, pause_file, backend, *, batch_size=1):
    stride = length - 2 * edge - overlap
    if stride <= 0:
        raise ValueError("Invalid inference segment length")
    mixed = np.zeros_like(audio)
    weights = np.zeros((len(audio), 1), dtype="float32")
    fade = np.linspace(0, 1, overlap + 2, dtype="float32")[1:-1, None]
    count = 1 + max(0, len(audio) - (length - 2 * edge) + stride - 1) // stride
    starts = iter(range(0, count * stride, stride))
    while batch := list(islice(starts, batch_size)):
        external_checkpoint(pause_file)
        blocks = []
        for start in batch:
            source_start = max(0, start - edge)
            pad_start = edge - (start - source_start)
            block = audio[source_start : min(len(audio), start + length - edge)]
            blocks.append(np.pad(block, ((pad_start, length - len(block) - pad_start), (0, 0))))
        outputs = [predict(blocks[0])] if batch_size == 1 else predict(np.stack(blocks))
        for start, block, output in zip(batch, blocks, outputs, strict=True):
            stop = min(len(audio), start + length - 2 * edge)
            if output.shape != block.shape or not np.isfinite(output).all():
                raise ValueError("Model returned invalid audio samples")
            mask = np.ones((stop - start, 1), dtype="float32")
            if overlap and start:
                mask[:overlap] = fade
            if overlap and stop < len(audio):
                mask[-overlap:] = fade[::-1]
            mixed[start:stop] += output[edge : edge + len(mask)] * mask
            weights[start:stop] += mask
            emit({"progress": stop / len(audio), "stage": f"separation · {backend}"})
    return mixed / np.maximum(weights, 1e-8)


def main(args=None):
    backend, *args = args or sys.argv[1:]
    if args == ["probe"]:
        emit({"result": probe(backend)})
        return
    manifest, weights, source, vocals, instrumental, scale, pause = args
    model = load_model(json.loads(Path(manifest).read_text(encoding="utf-8")))
    audio, rate = read_audio(Path(source), mono=False)
    if rate != ANALYSIS_RATE or audio.shape[1] != 2:
        raise ValueError("Inference requires 44.1 kHz stereo input")
    start = time.perf_counter()
    batch_size = 1
    with tempfile.TemporaryDirectory(prefix="rvc-profile-", ignore_cleanup_errors=True) as directory:
        if model.family == "bs-torch":
            from rvcstudio.roformer import TorchRoFormer

            inference = TorchRoFormer(model, Path(weights), backend)
            frames = max(201, (model.frames - 1) // int(scale) + 1)
            vram = inference.adapter["vram"]
            if 0 < vram < 6 * 1024**3:
                frames = min(frames, 401)
            if int(scale) == 1 and vram >= 14 * 1024**3 and backend != "cuda-legacy":
                batch_size = 2
        else:
            from rvcstudio.mdx import SpectralInference

            inference = SpectralInference(model, Path(weights), backend, Path(directory) / "ort")
            frames = model.frames if model.family == "mdx" else max(201, model.frames // int(scale))
        length = model.hop * (frames - 1)
        edge = model.fft // 2
        overlap = model.hop * (8 if int(scale) == 1 else 0)
        predict = inference.predict if batch_size == 1 else inference.predict_many
        try:
            separated = demix(
                audio, predict, length, overlap, edge, Path(pause), backend, batch_size=batch_size
            )
        finally:
            if model.family != "bs-torch":
                inference.close_profile()
        elapsed = time.perf_counter() - start
        write_wav(Path(vocals), separated, rate, subtype="FLOAT")
        write_wav(Path(instrumental), audio - separated, rate, subtype="FLOAT")
        emit(
            {
                "result": {
                    "backend": backend,
                    "provider": inference.provider,
                    **inference.adapter,
                    "model": model.id,
                    "provider_nodes": inference.provider_nodes,
                    "runtime": inference.runtime,
                    "elapsed_seconds": elapsed,
                    "audio_seconds": len(audio) / rate,
                    "realtime_factor": elapsed * rate / len(audio),
                    "batch_size": batch_size,
                    "segment_seconds": length / rate,
                    "retry_scale": int(scale),
                    "peak_allocated_bytes": getattr(inference, "peak_allocated_bytes", None),
                }
            }
        )


if __name__ == "__main__":
    main()
