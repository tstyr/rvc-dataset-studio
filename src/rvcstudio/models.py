"""Model metadata and atomic cache management."""

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from rvcstudio.control import Control, pending

KIM_LICENSE = "https://github.com/KimberleyJensen/kmdx-net_music-source-separation/issues/3"
BS_CARD = "https://huggingface.co/xycld/BS-RoFormer-ONNX"
BS_REVISION = "f020228f4d25616c8ff4146c339c33687c0be43f"


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    sha256: str

    def __post_init__(self):
        if not re.fullmatch(r"[\w.-]+", self.name, re.ASCII) or self.name in {".", ".."}:
            raise ValueError("Invalid model filename")
        if urlsplit(self.url).scheme != "https" or not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("Model assets require HTTPS and a SHA-256 digest")


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    family: str
    license: str
    license_url: str
    assets: tuple[Asset, ...]
    fft: int
    hop: int
    bins: int
    frames: int
    gain: float = 1.0

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", self.id):
            raise ValueError("Invalid model ID")
        if self.family not in {"mdx", "bs-onnx", "bs-torch"} or not self.assets:
            raise ValueError("Unsupported model family or missing assets")
        if not self.license or urlsplit(self.license_url).scheme != "https":
            raise ValueError("Document the model license and link to its source")
        if len({asset.name for asset in self.assets}) != len(self.assets):
            raise ValueError("Model files must have distinct names")
        if not (0 < self.hop <= self.fft <= 16384 and 0 < self.bins <= self.fft // 2 + 1):
            raise ValueError("Invalid STFT dimensions")
        if not (2 < self.frames <= 2048 and 0 < self.gain <= 4):
            raise ValueError("Invalid frame count or gain")


FAST = Model(
    "kim-vocal-2",
    "Kim Vocal 2 · MDX",
    "mdx",
    "Author permission (commercial use included)",
    KIM_LICENSE,
    (
        Asset(
            "Kim_Vocal_2.onnx",
            "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
            "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b",
        ),
    ),
    7680,
    1024,
    3072,
    256,
    1.009,
)
QUALITY_ONNX = Model(
    "bs-roformer",
    "viperx 12.97 · BS-RoFormer ONNX",
    "bs-onnx",
    "Conversion code MIT; upstream weight terms unconfirmed. Review before use.",
    BS_CARD,
    (
        Asset(
            "bs_roformer_ep317_sdr12.9755_quantized_uint8.onnx",
            f"{BS_CARD}/resolve/{BS_REVISION}/bs_roformer_ep317_sdr12.9755_quantized_uint8.onnx",
            "b86b6224ff34d6d34c2530e0d41495b6a2c12db46acc1a7a5c7f64d2352807e9",
        ),
    ),
    2048,
    441,
    1025,
    801,
)
TORCH_CARD = "https://huggingface.co/puar-playground/bs-roformer"
TORCH_REVISION = "b1361b816daca507f079d85e935c291bcb0a5351"
QUALITY = Model(
    "bs-roformer-torch",
    "viperx 12.97 · BS-RoFormer PyTorch",
    "bs-torch",
    "MIT model-card label; verify original checkpoint terms before use.",
    TORCH_CARD,
    (
        Asset(
            "bs_roformer.ckpt",
            f"{TORCH_CARD}/resolve/{TORCH_REVISION}/bs_roformer.ckpt",
            "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
        ),
    ),
    2048,
    441,
    1025,
    601,
)


def load_model(data: dict) -> Model:
    model = {**data, "assets": tuple(Asset(**asset) for asset in data["assets"])}
    return Model(**model)


class ModelCache:
    def __init__(self, root: Path | None = None):
        self.root = (
            root or Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "RVCStudio" / "models"
        )

    def catalog(self) -> list[Model]:
        models = {m.id: m for m in (FAST, QUALITY, QUALITY_ONNX)}
        for file in self.root.glob("*/model.json"):
            model = load_model(json.loads(file.read_text(encoding="utf-8")))
            if model.id != file.parent.name:
                raise ValueError(f"Model ID does not match cache directory: {file}")
            models.setdefault(model.id, model)
        return list(models.values())

    def register(self, manifest: Path):
        model = load_model(json.loads(manifest.read_text(encoding="utf-8")))
        if any(current.id == model.id for current in self.catalog()):
            raise ValueError(f"Model ID is already registered: {model.id}")
        with pending(self.root / model.id / "model.json") as temporary:
            temporary.write_text(json.dumps(asdict(model), indent=2), encoding="utf-8")
        return model

    def files(self, model: Model) -> list[Path]:
        return [self.root / model.id / asset.name for asset in model.assets]

    def ensure(self, model: Model, control: Control) -> Path:
        from rvcstudio.media import fingerprint

        for asset, path in zip(model.assets, self.files(model), strict=True):
            if path.is_file() and fingerprint(path, control) == asset.sha256:
                continue
            control.report(f"model {model.name}", None)
            with pending(path) as temporary:
                digest = hashlib.sha256()
                request = Request(asset.url, headers={"User-Agent": "RVC-Dataset-Studio"})
                with urlopen(request, timeout=30) as response, temporary.open("wb") as output:
                    total = int(response.headers.get("Content-Length", 0))
                    done = 0
                    while block := response.read(1024 * 1024):
                        control.checkpoint()
                        digest.update(block)
                        output.write(block)
                        done += len(block)
                        control.report(f"model {model.name}", done / total if total else None)
                if digest.hexdigest() != asset.sha256:
                    raise ValueError(f"Model checksum mismatch: {asset.name}")
        return self.files(model)[0]

    def evict(self, model: Model):
        for path in self.files(model):
            path.unlink(missing_ok=True)
