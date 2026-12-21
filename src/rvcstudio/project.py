"""Project storage and transactional checkpoints."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

from rvcstudio.control import Control, pending
from rvcstudio.media import copy_original, download, fingerprint, validate_url


class Project:
    def __init__(self, root: Path, *, create=False):
        self.root = root.resolve()
        self.file = self.root / "project.json"
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.lock():
                if not self.file.exists():
                    self.save({"schema": 1, "sources": {}, "urls": {}, "decisions": {}, "clips": []})
        self.load()

    @contextmanager
    def lock(self):
        with (self.root / ".project.lock").open("a+b") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError("Another process is working on this project") from exc
            else:
                import fcntl

                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RuntimeError("Another process is working on this project") from exc
            yield

    def load(self) -> dict:
        data = json.loads(self.file.read_text(encoding="utf-8"))
        if data.get("schema") != 1:
            raise ValueError("Unsupported project version")
        return data

    def save(self, data: dict):
        with pending(self.file) as temporary:
            temporary.write_text(
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        path.relative_to(self.root)
        return path

    def _add(self, state: dict, path: Path, control: Control) -> str:
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError("Select an audio or video file")
        digest = fingerprint(path, control)
        for identifier, source in state["sources"].items():
            if source["sha256"] == digest and self.path(source["original"]).is_file():
                return identifier
        identifier = digest
        suffix = path.suffix.lower() if re.fullmatch(r"\.[a-zA-Z0-9]{1,8}", path.suffix) else ".bin"
        original = self.path(f"media/{identifier}/original{suffix}")
        if copy_original(path, original, control) != digest:
            original.unlink(missing_ok=True)
            raise ValueError("The source changed during import")
        state["sources"][identifier] = {
            "name": path.name,
            "sha256": digest,
            "original": self.relative(original),
            "products": {},
        }
        self.save(state)
        return identifier

    def add_local(self, paths: list[Path], control: Control) -> list[str]:
        with self.lock():
            state = self.load()
            return [self._add(state, path, control) for path in paths]

    def add_urls(self, urls: list[str], control: Control) -> list[str]:
        import hashlib

        with self.lock():
            state = self.load()
            ids = []
            for url in dict.fromkeys(validate_url(url) for url in urls):
                control.checkpoint()
                key = hashlib.sha256(url.encode()).hexdigest()
                if key not in state["urls"]:
                    path = download(url, self.path("downloads/assets"), control)
                    state["urls"][key] = self._add(state, path, control)
                    self.save(state)
                ids.append(state["urls"][key])
            return ids

    def decide(self, clip_id: str, decision: str | None):
        if decision not in {None, "include", "exclude"}:
            raise ValueError("Invalid review decision")
        with self.lock():
            state = self.load()
            if not any(clip["id"] == clip_id for clip in state["clips"]):
                raise ValueError("Clip does not exist in the current project")
            if decision:
                state["decisions"][clip_id] = decision
            else:
                state["decisions"].pop(clip_id, None)
            self.save(state)
