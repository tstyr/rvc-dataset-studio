"""Reusable local-to-dataset processing engine."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rvcstudio.analysis import (
    SliceSettings,
    Span,
    acoustic_signature,
    assess,
    content_digest,
    metrics,
    normalize,
    split,
)
from rvcstudio.control import Cancelled, Control
from rvcstudio.media import clean, ffmpeg_audio, fingerprint, read_audio, write_wav
from rvcstudio.models import ModelCache
from rvcstudio.project import Project
from rvcstudio.separation import separate
from rvcstudio.speakers import review_speakers

LOGGER = logging.getLogger(__name__)
PIPELINE_VERSION = 1
STAGES = ("convert", "separate", "clean", "split", "quality", "speakers")


@dataclass(frozen=True)
class Settings:
    slicing: SliceSettings = field(default_factory=SliceSettings)
    model: str = "none"
    backend: str = "auto"
    cpu_fallback: bool = True
    denoise: bool = False
    dereverb: bool = False
    normalize_db: float | None = None
    speaker_model: str | None = None
    speaker_reference: str | None = None
    speaker_threshold: float = 0.60
    speaker_segmentation: str | None = None

    def __post_init__(self):
        from rvcstudio.gpu import BACKENDS

        if self.backend not in ("auto", *BACKENDS):
            raise ValueError("Unknown backend")
        if self.normalize_db is not None and not -35 <= self.normalize_db <= -12:
            raise ValueError("Normalization target must be between -35 and -12 dBFS")
        if not 0.35 <= self.speaker_threshold <= 0.90:
            raise ValueError("Invalid speaker similarity threshold")
        if (self.speaker_reference or self.speaker_segmentation) and not self.speaker_model:
            raise ValueError("Select a speaker embedding model for reference matching or diarization")


def settings_from(data: dict) -> Settings:
    return Settings(**{**data, "slicing": SliceSettings(**data.get("slicing", {}))})


def signature(*items) -> str:
    return hashlib.sha256(json.dumps((PIPELINE_VERSION, items), sort_keys=True).encode()).hexdigest()[:24]


def process(project: Project, options: Settings, control: Control, *, cache=None, until="speakers") -> dict:
    if until not in STAGES:
        raise ValueError("Unknown processing stage")
    last = STAGES.index(until)
    cache = cache or ModelCache()
    with project.lock():
        state = project.load()
        if not state["sources"]:
            raise ValueError("Import at least one source")
        state["settings"] = asdict(options)
        state["job"] = {"status": "running", "until": until}
        project.save(state)
        try:
            failures = {}
            collected = []
            models = (
                {model.id: model for model in cache.catalog()}
                if options.model != "none" and last >= 1
                else {}
            )
            model = models[options.model] if models else None
            weights = cache.ensure(model, control).resolve() if model else None
            for number, (source_id, source) in enumerate(state["sources"].items(), 1):
                control.checkpoint()
                tag = f"{number}/{len(state['sources'])} {source['name']}"
                control.report(tag, (number - 1) / len(state["sources"]))
                try:
                    collected.extend(
                        _process_source(
                            project,
                            state,
                            source_id,
                            source,
                            options,
                            model,
                            weights,
                            control,
                            last,
                        )
                    )
                except Cancelled:
                    raise
                except (OSError, RuntimeError, ValueError) as exc:
                    LOGGER.exception("Source processing failed: %s", source_id)
                    failures[source_id] = str(exc)
            if last >= 4:
                _flag_duplicates(collected)
                if last >= 5 and options.speaker_model and collected:
                    model_path = Path(options.speaker_model)
                    reference = Path(options.speaker_reference) if options.speaker_reference else None
                    if reference:
                        converted = project.path(f"references/{fingerprint(reference, control)}.wav")
                        if not converted.exists():
                            ffmpeg_audio(reference, converted, control, channels=1)
                        reference = converted
                    review_speakers(
                        collected,
                        project.root,
                        model_path,
                        reference,
                        control,
                        options.speaker_threshold,
                        Path(options.speaker_segmentation) if options.speaker_segmentation else None,
                    )
                state["clips"] = collected
                state["clip_settings"] = asdict(options)
            state["job"] = {
                "status": "partial" if failures else "complete",
                "until": until,
                "errors": failures,
            }
            project.save(state)
            control.report("complete", 1.0)
            return state
        except (Exception, KeyboardInterrupt) as exc:
            state["job"] = {
                "status": "cancelled" if isinstance(exc, (Cancelled, KeyboardInterrupt)) else "failed",
                "until": until,
                "error": str(exc),
            }
            project.save(state)
            raise


def _process_source(project, state, source_id, source, settings, model, weights, control, last):
    products = source["products"]
    base = project.path(f"media/{source_id}")
    original = project.path(source["original"])
    converted = base / "converted.wav"
    if not converted.is_file():
        control.report("convert", None)
        ffmpeg_audio(original, converted, control)
    products["converted"] = project.relative(converted)
    project.save(state)
    if last == 0:
        return []

    vocal, bgm = converted, None
    separation_key = "none"
    if model:
        separation_key = signature(asdict(model), settings.backend, settings.cpu_fallback)
        folder = base / separation_key
        folder.mkdir(exist_ok=True)
        vocal, bgm = folder / "vocals.wav", folder / "instrumental.wav"
        separation_info = products.get("separation", {})
        if separation_info.get("key") != separation_key or not vocal.is_file() or not bgm.is_file():
            info = separate(
                model,
                weights,
                converted,
                vocal,
                bgm,
                settings.backend,
                control,
                fallback=settings.cpu_fallback,
            )
            products["separation"] = {
                "key": separation_key,
                "vocals": project.relative(vocal),
                "instrumental": project.relative(bgm),
                **info,
            }
            project.save(state)
    else:
        products.pop("separation", None)
        project.save(state)
    if last == 1:
        return []

    cleaning_key = signature(separation_key, settings.denoise, settings.dereverb)
    cleaned = base / cleaning_key / "cleaned.wav"
    if not cleaned.exists():
        control.report("clean", None)
        clean(vocal, cleaned, control, denoise=settings.denoise, dereverb=settings.dereverb)
    products["cleaned"] = project.relative(cleaned)
    project.save(state)
    if last == 2:
        return []

    clip_key = signature(cleaning_key, asdict(settings.slicing), settings.normalize_db)
    clip_index = base / clip_key / "clips.json"
    if clip_index.is_file():
        cached = json.loads(clip_index.read_text(encoding="utf-8"))
        if all(project.path(clip["file"]).is_file() for clip in cached):
            return cached
    audio, rate = read_audio(cleaned)
    original_audio, _ = read_audio(converted)
    vocal_audio, _ = read_audio(vocal) if vocal != converted else (original_audio, rate)
    instrumental, _ = read_audio(bgm) if bgm else (None, rate)
    clips = []
    boundaries = split(audio, rate, settings.slicing, control)
    from rvcstudio.control import pending

    for index, span in enumerate(boundaries):
        control.checkpoint()
        control.report("split and evaluate", index / len(boundaries))
        identifier = f"{source_id[:16]}-{clip_key[:12]}-{index + 1:05}"
        file = clip_index.parent / f"{identifier}.wav"
        section = slice(span.start, span.end)
        processed = audio[section].copy()
        if settings.normalize_db is not None:
            processed = normalize(processed, settings.normalize_db)
        fade = min(rate // 200, len(processed) // 2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype="float32")
            processed[:fade] *= ramp
            processed[-fade:] *= ramp[::-1]
        raw = vocal_audio[section]
        values = metrics(
            raw,
            processed,
            rate,
            instrumental[section] if instrumental is not None else None,
            settings.slicing.silence_db,
        )
        native = original_audio[section]
        values["mix_clipping_ratio"] = round(float(np.mean(np.abs(native) >= 0.999)), 6)
        write_wav(file, processed, rate, subtype="FLOAT")
        clips.append(
            {
                "id": identifier,
                "source": source_id,
                "file": project.relative(file),
                "start": span.start / rate,
                "end": span.end / rate,
                "forced": span.forced,
                "short": span.short,
                "digest": content_digest(processed, rate),
                "signature": acoustic_signature(processed, rate).tolist(),
                "metrics": values,
            }
        )
    with pending(clip_index) as temporary:
        temporary.write_text(json.dumps(clips, allow_nan=False), encoding="utf-8")
    return clips


def _flag_duplicates(clips: list[dict]):
    digests = {}
    buckets: dict[int, list[dict]] = {}
    for clip in clips:
        duration = clip["metrics"]["seconds"]
        band = round(duration * 10)
        match = digests.get(clip["digest"])
        vector = np.array(clip["signature"])
        if match is None:
            neighbors = [item for key in (band - 1, band, band + 1) for item in buckets.get(key, [])]
            for other in neighbors:
                if (
                    abs(duration - other["metrics"]["seconds"]) <= 0.12
                    and float(np.dot(vector, other["signature"])) >= 0.995
                ):
                    match = other["id"]
                    break
        if match is None:
            digests[clip["digest"]] = clip["id"]
            buckets.setdefault(band, []).append(clip)
        span = Span(0, 1, clip["forced"], clip["short"])
        score, status, reasons = assess(clip["metrics"], span, match)
        clip.update(score=score, status=status, reasons=reasons, duplicate_of=match)
