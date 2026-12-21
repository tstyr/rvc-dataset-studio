import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rvcstudio.analysis import SliceSettings, split
from rvcstudio.control import Cancelled, Control
from rvcstudio.export import export
from rvcstudio.pipeline import Settings, process
from rvcstudio.project import Project


@pytest.fixture
def media(tmp_path):
    rate = 16000
    t = np.arange(rate * 4, dtype="float32") / rate
    voice = 0.20 * np.sin(2 * np.pi * 205 * t) * (0.72 + 0.28 * np.cos(t * 9))
    signal = np.concatenate([np.zeros(rate // 2), voice, np.zeros(rate // 2), voice, np.zeros(rate // 2)])
    target = tmp_path / "元 音声.wav"
    sf.write(target, signal, rate)
    return target


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is needed to run the pipeline")
def test_project_checkpoint_duplicate_decision_and_export(tmp_path, media):
    control = Control()
    project = Project(tmp_path / "練習 用", create=True)
    original_hash = hashlib.sha256(media.read_bytes()).hexdigest()
    assert len(set(project.add_local([media, media], control))) == 1
    assert hashlib.sha256(media.read_bytes()).hexdigest() == original_hash
    state = process(project, Settings(slicing=SliceSettings("singing"), normalize_db=-22), control)
    assert state["job"]["status"] == "complete"
    assert len(state["clips"]) == 2
    assert all(3 <= clip["metrics"]["seconds"] <= 8 for clip in state["clips"])
    assert state["clips"][1]["duplicate_of"] == state["clips"][0]["id"]
    for clip in state["clips"]:
        project.decide(clip["id"], "include")
    archived = project.path(next(iter(state["sources"].values()))["original"])
    assert archived.read_bytes() == media.read_bytes()
    media.unlink()
    resumed = process(
        Project(project.root), Settings(slicing=SliceSettings("singing"), normalize_db=-22), Control()
    )
    assert set(resumed["decisions"]) == {clip["id"] for clip in resumed["clips"]}
    result = export(project, tmp_path / "書き出し.zip", 40000, control)
    assert result["clips"] == 2
    with zipfile.ZipFile(result["path"]) as archive:
        assert {"wavs/clip-000001.wav", "wavs/clip-000002.wav", "quality.csv"} <= set(archive.namelist())
        manifest = json.loads(archive.read("metadata.json"))
        assert manifest["training_preprocess"] == {"cut_preprocess": "Skip", "normalization_mode": "none"}
        with archive.open("wavs/clip-000001.wav") as audio:
            info = sf.info(audio)
            assert info.channels == 1 and info.samplerate == 40000 and info.subtype == "PCM_16"
    with pytest.raises(FileExistsError):
        export(project, Path(result["path"]), 40000, control)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is needed to convert the source")
def test_cancel_resume_and_report_corrupt_file(tmp_path, media):
    project = Project(tmp_path / "project", create=True)
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"not audio")
    project.add_local([media, bad], Control())
    control = Control(lambda name, _fraction: control.cancel() if name == "clean" else None)
    with pytest.raises(Cancelled):
        process(project, Settings(), control)
    state = project.load()
    assert state["job"]["status"] == "cancelled"
    extracted = [
        project.path(item["products"]["converted"])
        for item in state["sources"].values()
        if "converted" in item["products"]
    ]
    assert len(extracted) == 1
    before = extracted[0].stat().st_mtime_ns
    state = process(project, Settings(), Control())
    assert state["job"]["status"] == "partial"
    assert len(state["job"]["errors"]) == 1
    assert state["clips"] and extracted[0].stat().st_mtime_ns == before


def test_singing_uses_rms_and_marks_forced_boundary():
    rate = 16000
    samples = np.sin(np.arange(rate * 15) * (2 * np.pi * 200 / rate)).astype("float32") * 0.1
    spans = split(samples, rate, SliceSettings(mode="singing"), Control())
    assert len(spans) >= 2
    assert all(0 < span.end - span.start <= rate * 8 for span in spans)
    assert spans[0].forced
    assert split(np.zeros(80000), rate, SliceSettings(mode="singing"), Control()) == []
