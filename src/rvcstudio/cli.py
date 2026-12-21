"""Headless Studio workflow and stage diagnostics."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from rvcstudio.analysis import SliceSettings, voice_mask
from rvcstudio.control import Cancelled, Control, python_console, run_process
from rvcstudio.export import RATES, export
from rvcstudio.gpu import BACKENDS, dxgi_adapters
from rvcstudio.media import read_audio, tool
from rvcstudio.models import ModelCache
from rvcstudio.pipeline import STAGES, Settings, process, settings_from
from rvcstudio.project import Project
from rvcstudio.separation import runtime_call, runtime_info


def diagnose(kind: str, control: Control, path: Path | None = None):
    if kind == "gpu":
        return {**runtime_info(), "adapters": dxgi_adapters()}
    if kind in BACKENDS:
        return runtime_call(kind, ["probe"], control)
    if kind == "ffmpeg":
        return run_process([tool("ffmpeg"), "-version"], control)
    if kind == "yt-dlp":
        return run_process([python_console(), "-m", "yt_dlp", "--version"], control)
    if kind == "vad" and path:
        flags = voice_mask(*read_audio(path), control)
        return {"frames": len(flags), "speech_frames": int(flags.sum()), "frame_ms": 30}
    raise ValueError("VAD needs a converted WAV file")


def parser():
    root = argparse.ArgumentParser(prog="rvc-dataset", description="Prepare local RVC v2 datasets")
    root.add_argument("--model-cache", type=Path)
    root.add_argument("--log", type=Path)
    actions = root.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("init")
    setup.add_argument("project", type=Path)

    add = actions.add_parser("add")
    add.add_argument("project", type=Path)
    add.add_argument("paths", type=Path, nargs="+")
    remote = actions.add_parser("download")
    remote.add_argument("project", type=Path)
    remote.add_argument("urls", nargs="+")
    remote.add_argument(
        "--permitted",
        action="store_true",
        required=True,
        help="Confirm permission to download and use these recordings",
    )

    for action in ("run", "resume"):
        job = actions.add_parser(action)
        job.add_argument("project", type=Path)
        job.add_argument("--until", choices=STAGES)
        if action == "resume":
            continue
        job.add_argument("--model", default="none")
        job.add_argument("--accept-model-terms", action="store_true")
        job.add_argument("--backend", choices=("auto", *BACKENDS), default="auto")
        job.add_argument("--no-cpu-fallback", action="store_true")
        job.add_argument("--mode", choices=("speech", "singing"), default="speech")
        job.add_argument("--minimum", type=float, default=3)
        job.add_argument("--maximum", type=float, default=8)
        job.add_argument("--silence-db", type=float, default=-42)
        job.add_argument("--no-vad", action="store_true")
        job.add_argument("--denoise", action="store_true")
        job.add_argument("--dereverb", action="store_true")
        job.add_argument("--normalize-db", type=float)
        job.add_argument("--speaker-model", type=Path)
        job.add_argument("--speaker-reference", type=Path)
        job.add_argument("--speaker-segmentation", type=Path)
        job.add_argument("--speaker-threshold", type=float, default=0.60)

    review = actions.add_parser("decide")
    review.add_argument("project", type=Path)
    review.add_argument("clip")
    review.add_argument("decision", choices=("include", "exclude", "auto"))
    status = actions.add_parser("status")
    status.add_argument("project", type=Path)
    output = actions.add_parser("export")
    output.add_argument("project", type=Path)
    output.add_argument("destination", type=Path)
    output.add_argument("--rate", type=int, default=40000, choices=RATES)
    output.add_argument("--include-review", action="store_true")
    output.add_argument("--training-preprocessing", action="store_true")

    debug = actions.add_parser("debug")
    debug.add_argument("kind", choices=("gpu", *BACKENDS, "ffmpeg", "yt-dlp", "vad"))
    debug.add_argument("audio", type=Path, nargs="?")
    models = actions.add_parser("models")
    models.add_argument("operation", choices=("list", "register", "download", "evict"))
    models.add_argument("value", nargs="?")
    models.add_argument("--accept-model-terms", action="store_true")
    return root


def _dispatch(args, control: Control):
    cache = ModelCache(args.model_cache)
    if args.action == "debug":
        return diagnose(args.kind, control, args.audio)
    if args.action == "models":
        catalog = {model.id: model for model in cache.catalog()}
        if args.operation == "list":
            return [
                {
                    "id": model.id,
                    "name": model.name,
                    "license": model.license,
                    "license_url": model.license_url,
                    "cached": all(p.is_file() for p in cache.files(model)),
                }
                for model in catalog.values()
            ]
        if args.operation == "register":
            return {"registered": cache.register(Path(args.value)).id}
        model = catalog[args.value]
        if args.operation == "evict":
            cache.evict(model)
            return {"evicted": model.id}
        if not args.accept_model_terms:
            raise ValueError(f"Review model terms and use --accept-model-terms: {model.license_url}")
        return {"model": str(cache.ensure(model, control))}
    project = Project(args.project, create=args.action == "init")
    if args.action == "init":
        return {"project": str(project.root)}
    if args.action == "add":
        return {"sources": project.add_local(args.paths, control)}
    if args.action == "download":
        return {"sources": project.add_urls(args.urls, control)}
    if args.action == "status":
        state = project.load()
        return {
            "job": state.get("job"),
            "sources": state["sources"],
            "clips": [
                {key: item.get(key) for key in ("id", "status", "score", "reasons")}
                | {"decision": state["decisions"].get(item["id"])}
                for item in state["clips"]
            ],
        }
    if args.action == "decide":
        project.decide(args.clip, None if args.decision == "auto" else args.decision)
        return {"clip": args.clip, "decision": args.decision}
    if args.action == "export":
        return export(
            project,
            args.destination,
            args.rate,
            control,
            include_review=args.include_review,
            downstream_preprocessing=args.training_preprocessing,
        )
    if args.action == "resume":
        state = project.load()
        if "settings" not in state:
            raise ValueError("This project has no previous job")
        options = settings_from(state["settings"])
        until = args.until or state.get("job", {}).get("until", "speakers")
    else:
        if args.model != "none" and not args.accept_model_terms:
            raise ValueError("Review model terms in the model catalog and use --accept-model-terms")
        options = Settings(
            slicing=SliceSettings(args.mode, args.minimum, args.maximum, args.silence_db, not args.no_vad),
            model=args.model,
            backend=args.backend,
            cpu_fallback=not args.no_cpu_fallback,
            denoise=args.denoise,
            dereverb=args.dereverb,
            normalize_db=args.normalize_db,
            speaker_model=str(args.speaker_model.resolve()) if args.speaker_model else None,
            speaker_reference=str(args.speaker_reference.resolve()) if args.speaker_reference else None,
            speaker_threshold=args.speaker_threshold,
            speaker_segmentation=str(args.speaker_segmentation.resolve())
            if args.speaker_segmentation
            else None,
        )
        until = args.until or "speakers"
    state = process(project, options, control, cache=cache, until=until)
    if state["job"]["status"] == "partial":
        raise RuntimeError(json.dumps(state["job"], ensure_ascii=False))
    return {
        "job": state["job"],
        "clips": len(state["clips"]),
        "backends": [
            source["products"].get("separation")
            for source in state["sources"].values()
            if source["products"].get("separation")
        ],
    }


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and os.name == "nt":
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parser().parse_args(argv)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.log, encoding="utf-8", level=logging.INFO)

    def progress(message, fraction):
        percent = f" {fraction:.0%}" if fraction is not None else ""
        print(f"{message}{percent}", file=sys.stderr)

    try:
        output = _dispatch(args, Control(progress))
    except (KeyboardInterrupt, Cancelled):
        print("Cancelled", file=sys.stderr)
        return 130
    except Exception as exc:
        logging.debug("Detailed failure", exc_info=True)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0
