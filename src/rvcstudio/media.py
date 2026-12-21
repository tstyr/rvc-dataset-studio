"""Acquisition, audio conversion and non-destructive cleanup."""

import hashlib
import os
import re
import shutil
from math import gcd
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from rvcstudio.control import Control, pending, python_console, run_process

ANALYSIS_RATE = 44_100


def tool(name: str) -> str:
    override = os.environ.get(f"RVCSTUDIO_{name.upper()}")
    executable = override or shutil.which(name)
    if not executable:
        raise RuntimeError(f"{name} was not found. Install it or set RVCSTUDIO_{name.upper()}.")
    return executable


def fingerprint(path: Path, control: Control) -> str:
    with path.open("rb") as source:
        digest = hashlib.sha256()
        while block := source.read(1024 * 1024):
            control.checkpoint()
            digest.update(block)
    return digest.hexdigest()


def copy_original(source: Path, destination: Path, control: Control) -> str:
    with pending(destination) as temporary, source.open("rb") as input_file, temporary.open("wb") as output:
        digest = hashlib.sha256()
        while block := input_file.read(1024 * 1024):
            control.checkpoint()
            digest.update(block)
            output.write(block)
        return digest.hexdigest()


def ffmpeg_audio(source: Path, target: Path, control: Control, *, channels=2, filters: str = ""):
    with pending(target) as temporary:
        command = [
            tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(source.resolve()),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(ANALYSIS_RATE),
            "-c:a",
            "pcm_f32le",
        ]
        if filters:
            command.extend(["-af", filters])
        run_process([*command, str(temporary.resolve())], control)
        if sf.info(temporary).frames == 0:
            raise ValueError("The input has no audio samples")


def read_audio(path: Path, *, mono: bool = True) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Empty audio or non-finite samples")
    return (audio.mean(axis=1) if mono else audio), rate


def resample(audio: np.ndarray, original: int, target: int) -> np.ndarray:
    divisor = gcd(original, target)
    if original == target:
        return audio
    return resample_poly(audio, target // divisor, original // divisor, axis=0).astype("float32")


def write_wav(path: Path, audio: np.ndarray, rate: int, *, subtype="PCM_16"):
    with pending(path) as temporary:
        sf.write(temporary, audio, rate, subtype=subtype)


def clean(source: Path, target: Path, control: Control, *, denoise: bool, dereverb: bool):
    filters = []
    if denoise:
        filters.append("afftdn=nr=6:nf=-45:tn=1")
    if dereverb:
        # A gentle expander reduces low-level tails in gaps without attempting to invert room acoustics.
        filters.append("agate=threshold=0.013:ratio=1.35:range=0.35:attack=5:release=110")
    ffmpeg_audio(source, target, control, channels=1, filters=",".join(filters))


def validate_url(url: str) -> str:
    candidate = url.strip()
    parsed = urlsplit(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use an HTTP(S) media URL without embedded credentials")
    return candidate


def download(url: str, folder: Path, control: Control) -> Path:
    url = validate_url(url)
    folder.mkdir(parents=True, exist_ok=True)
    output: list[Path] = []

    def progress(line: str):
        if line.startswith("STUDIO_FILE|"):
            output.append(Path(line.split("|", 1)[1]))
        if line.startswith("STUDIO_PROGRESS|"):
            match = re.search(r"(\d+(?:\.\d+)?)%", line)
            control.report("download " + line.split("|", 1)[1], float(match[1]) / 100 if match else None)

    run_process(
        [
            python_console(),
            "-m",
            "yt_dlp",
            "--ignore-config",
            "--no-playlist",
            "--newline",
            "--progress",
            "--no-simulate",
            "--restrict-filenames",
            "--no-mtime",
            "--no-color",
            "--continue",
            "--no-overwrites",
            "--ffmpeg-location",
            tool("ffmpeg"),
            "--progress-template",
            "download:STUDIO_PROGRESS|%(progress._percent_str)s ETA %(progress._eta_str)s",
            "--print",
            "after_move:STUDIO_FILE|%(filepath)s",
            "-f",
            "bestaudio/best",
            "-o",
            str(folder.resolve() / "%(extractor_key)s-%(id)s.%(ext)s"),
            "--",
            url,
        ],
        control,
        progress,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    if len(output) != 1 or not output[0].is_file() or output[0].resolve().parent != folder.resolve():
        raise RuntimeError("yt-dlp did not produce one audio file")
    return output[0]
