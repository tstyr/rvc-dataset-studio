"""RVC-compatible WAV directory, review metadata, CSV and ZIP export."""

import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from rvcstudio.control import Control
from rvcstudio.media import read_audio, resample, write_wav
from rvcstudio.project import Project

RATES = (32000, 40000, 48000)


def export(
    project: Project,
    destination: Path,
    rate: int,
    control: Control,
    *,
    include_review=False,
    downstream_preprocessing=False,
) -> dict:
    if rate not in RATES:
        raise ValueError("Choose 32000, 40000 or 48000 Hz")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new export path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    as_zip = destination.suffix.lower() == ".zip"
    with (
        project.lock(),
        tempfile.TemporaryDirectory(prefix=".studio-export-", dir=destination.parent) as tmp,
    ):
        state = project.load()
        staging = Path(tmp) / "dataset"
        wavs = staging / "wavs"
        wavs.mkdir(parents=True)
        results = []
        count = 0
        for index, clip in enumerate(state["clips"]):
            control.checkpoint()
            decision = state["decisions"].get(clip["id"])
            accepted = decision == "include" or (
                decision is None
                and (clip["status"] == "include" or (include_review and clip["status"] == "review"))
            )
            row = {
                key: clip[key]
                for key in ("id", "source", "start", "end", "score", "status", "reasons", "duplicate_of")
            }
            row.update(
                speaker_cluster=clip.get("speaker_cluster"),
                speaker_similarity=clip.get("speaker_similarity"),
                decision=decision,
                exported=accepted,
                export_file=None,
            )
            row.update(clip["metrics"])
            if accepted:
                name = f"clip-{count + 1:06}.wav"
                audio, original = read_audio(project.path(clip["file"]))
                audio = resample(audio, original, rate)
                peak = float(np.max(np.abs(audio)))
                if peak > 0.999:
                    audio *= np.float32(0.999 / peak)
                write_wav(wavs / name, audio, rate)
                row["export_file"] = f"wavs/{name}"
                count += 1
            results.append(row)
            control.report("export", (index + 1) / len(state["clips"]))
        if not count:
            raise ValueError("No clips selected for export. Review the clips and choose Include.")
        metadata = {
            "schema": 1,
            "target": "RVC v2 / Applio / rvc-rocm-windows",
            "sample_rate": rate,
            "channels": 1,
            "encoding": "PCM_16",
            "training_input": "wavs",
            "training_preprocess": {
                "cut_preprocess": "Automatic" if downstream_preprocessing else "Skip",
                "normalization_mode": "post" if downstream_preprocessing else "none",
            },
            "studio_settings": {
                key: value
                for key, value in state.get("clip_settings", {}).items()
                if key not in {"speaker_model", "speaker_reference", "speaker_segmentation"}
            },
            "clips": results,
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        columns = [key for key in results[0] if key != "pitch_hz"]
        with (staging / "quality.csv").open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in results:
                writer.writerow({**row, "reasons": "|".join(row["reasons"])})
        training = metadata["training_preprocess"]
        (staging / "RVC-IMPORT.txt").write_text(
            f"Dataset folder: wavs\nSample rate: {rate}\n"
            f"Cut preprocessing: {training['cut_preprocess']}\n"
            f"Normalization mode: {training['normalization_mode']}\n",
            encoding="utf-8",
        )
        if as_zip:
            archive = Path(tmp) / "export.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as output:
                for path in sorted(staging.rglob("*")):
                    control.checkpoint()
                    if path.is_file():
                        with (
                            path.open("rb") as source,
                            output.open(path.relative_to(staging).as_posix(), "w") as target,
                        ):
                            shutil.copyfileobj(source, target, length=1024 * 1024)
            staging = archive
        control.checkpoint()
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
        return {"path": str(destination), "clips": count, "sample_rate": rate}
