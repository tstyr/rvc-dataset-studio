"""MDX and BS-RoFormer ONNX spectral adapters."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.signal.windows import hann

from rvcstudio.gpu import dxgi_adapters

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "directml": "DmlExecutionProvider",
    "cuda": "CUDAExecutionProvider",
}


class Spectrum:
    def __init__(self, fft_size: int, hop: int):
        self.fft = fft_size
        self.hop = hop
        self.window = hann(fft_size, sym=False).astype("float32")

    def analyze(self, segment: np.ndarray) -> np.ndarray:
        padded = np.pad(segment.T, ((0, 0), (self.fft // 2, self.fft // 2)), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, self.fft, axis=-1)[:, :: self.hop]
        return fft.rfft(windows * self.window, axis=-1)

    def synthesize(self, spectrum: np.ndarray, length: int) -> np.ndarray:
        frames = fft.irfft(spectrum, n=self.fft, axis=-1) * self.window
        total = self.fft + (frames.shape[1] - 1) * self.hop
        audio = np.zeros((2, total), dtype="float32")
        weight = np.zeros(total, dtype="float32")
        window_squared = self.window**2
        for index, frame in enumerate(frames.transpose(1, 0, 2)):
            start = index * self.hop
            audio[:, start : start + self.fft] += frame
            weight[start : start + self.fft] += window_squared
        center = slice(self.fft // 2, self.fft // 2 + length)
        return (audio[:, center] / np.maximum(weight[center], 1e-8)).T


class SpectralInference:
    def __init__(self, model, weights: Path, backend: str, profile_path: Path):
        import onnxruntime as ort

        self.model = model
        self.provider = PROVIDERS[backend]
        self.profile_path = profile_path
        self.adapter = {"name": "CPU", "vram": 0}
        self.session = self.create_session(ort, weights, backend, profile=True)
        self.input = self.session.get_inputs()[0]
        self.transform = Spectrum(model.fft, model.hop)
        self.profiled = False
        self.provider_nodes = 0
        self.runtime = ort.__version__

    def create_session(self, ort, weights, backend, *, profile):
        if self.provider not in ort.get_available_providers():
            raise RuntimeError(f"{self.provider} unavailable: {ort.get_available_providers()}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_profiling = profile and backend != "cpu"
        options.profile_file_prefix = str(self.profile_path)
        providers = [self.provider]
        if backend == "directml":
            options.enable_mem_pattern = False
            choices = [
                adapter for adapter in dxgi_adapters() if adapter["vendor"] in {0x1002, 0x10DE, 0x8086}
            ]
            if not choices:
                raise RuntimeError("No AMD, Intel or NVIDIA hardware adapter found by DXGI")
            self.adapter = max(choices, key=lambda adapter: adapter["vram"])
            providers = [(self.provider, {"device_id": self.adapter["index"]})]
        if backend == "cuda":
            import subprocess

            from rvcstudio.control import Control, run_process

            ort.preload_dlls()

            try:
                listing = run_process(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,name,memory.total,compute_cap",
                        "--format=csv,noheader,nounits",
                    ],
                    Control(),
                )
                choices = [row.split(", ") for row in listing.splitlines()]
                supported = [row for row in choices if len(row) == 4 and float(row[3]) >= 7]
                index, name, memory, _ = max(supported, key=lambda row: int(row[2]))
                self.adapter = {"index": int(index), "name": name, "vram": int(memory) * 1024**2}
                providers = [(self.provider, {"device_id": int(index)})]
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"CUDA adapter enumeration failed: {exc}") from exc
        session = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
        if self.provider not in session.get_providers():
            raise RuntimeError(f"ONNX session did not initialize {self.provider}")
        session.disable_fallback()
        return session

    def predict(self, segment: np.ndarray) -> np.ndarray:
        spec = self.transform.analyze(segment)
        if self.model.family == "mdx":
            packed = np.stack((spec[0].real, spec[0].imag, spec[1].real, spec[1].imag))
            batch = packed.transpose(0, 2, 1)[None, :, : self.model.bins].copy()
            batch[:, :, :3] = 0
            raw = self.run_onnx(batch)[0][0].transpose(0, 2, 1)
            result = np.zeros_like(spec)
            result[:, :, : self.model.bins] = raw[::2] + 1j * raw[1::2]
        else:
            batch = np.stack((spec.real, spec.imag), axis=-1).transpose(1, 2, 0, 3)
            batch = np.ascontiguousarray(batch.reshape(1, spec.shape[1], -1))
            raw = self.run_onnx(batch)[0]
            result = self.unpack_bs(raw, spec) * spec
        if not self.profiled and self.provider != "CPUExecutionProvider":
            self.profiled = True
            with Path(self.session.end_profiling()).open(encoding="utf-8") as handle:
                records = json.load(handle)
            self.provider_nodes = sum(
                item.get("args", {}).get("provider") == self.provider for item in records
            )
            if not self.provider_nodes:
                raise RuntimeError(f"No model operations executed on {self.provider}")
        if self.provider == "CPUExecutionProvider":
            self.provider_nodes = None
        return self.transform.synthesize(result, len(segment)) * self.model.gain

    def run_onnx(self, batch):
        try:
            return self.session.run(None, {self.input.name: batch})
        except UnicodeDecodeError as exc:
            encoding = "mbcs" if sys.platform == "win32" else "utf-8"
            details = exc.object.decode(encoding, errors="replace")
            raise RuntimeError(details) from exc

    def close_profile(self):
        if not self.profiled and self.provider != "CPUExecutionProvider":
            self.session.end_profiling()
            self.profiled = True

    @staticmethod
    def unpack_bs(raw: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        frames, bins = spectrum.shape[1:]
        if raw.size != spectrum.size * 2:
            raise ValueError(f"Unexpected BS-RoFormer result shape: {raw.shape}")
        packed = raw.reshape(bins, 2, frames, 2).transpose(1, 2, 0, 3)
        return packed[..., 0] + 1j * packed[..., 1]
