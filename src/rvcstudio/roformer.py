"""FP32 BS-RoFormer inference for isolated PyTorch runtimes."""

from pathlib import Path

import numpy as np

from rvcstudio.gpu import torch_device


class TorchRoFormer:
    def __init__(self, model, weights: Path, backend: str):
        import torch
        from bs_roformer import BSRoformer

        self.torch = torch
        if backend == "cpu":
            torch.set_num_threads(4)
            self.device, self.adapter = torch.device("cpu"), {"name": "CPU", "vram": 0}
        else:
            self.device, self.adapter = torch_device(backend)
            torch.cuda.set_device(self.device)
        self.provider = f"PyTorch {backend} FP32"
        self.runtime = torch.__version__
        self.provider_nodes = None
        # Architecture parameters for the viperx 12.97 checkpoint. Custom Torch
        # models use the same checkpoint architecture and model-registry contract.
        bands = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint.get("state_dict", checkpoint)
        with torch.device("meta"):
            network = BSRoformer(
                dim=512,
                depth=12,
                stereo=True,
                num_stems=1,
                time_transformer_depth=1,
                freq_transformer_depth=1,
                freqs_per_bands=bands,
                dim_head=64,
                heads=8,
                flash_attn=True,
                dim_freqs_in=model.bins,
                stft_n_fft=model.fft,
                stft_hop_length=model.hop,
                stft_win_length=model.fft,
                mask_estimator_depth=2,
                attn_dropout=0.1,
                ff_dropout=0.1,
            )
        network.load_state_dict(state, strict=True, assign=True)
        # Rotary caches are non-persistent buffers created on the meta device.
        for module in network.modules():
            for key, buffer in module.named_buffers(recurse=False):
                if buffer.is_meta and (key.startswith("cached_") or key == "dummy"):
                    setattr(module, key, torch.zeros(buffer.shape, dtype=buffer.dtype))
        self.network = network.eval().to(device=self.device, dtype=torch.float32)

    def predict(self, segment: np.ndarray) -> np.ndarray:
        return self.predict_many(segment[None])[0]

    @property
    def peak_allocated_bytes(self):
        if self.device.type == "cuda":
            return self.torch.cuda.max_memory_allocated(self.device)
        return None

    def predict_many(self, segments: np.ndarray) -> np.ndarray:
        torch = self.torch
        tensor = torch.from_numpy(np.ascontiguousarray(segments.transpose(0, 2, 1))).to(self.device)
        with torch.inference_mode():
            result = self.network(tensor)
        if result.device != self.device:
            raise RuntimeError("PyTorch returned audio on an unexpected device")
        return result.reshape(len(segments), 2, -1).transpose(1, 2).cpu().numpy()
