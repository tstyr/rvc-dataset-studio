"""Cooperative job control and cancellable subprocesses."""

import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

Progress = Callable[[str, float | None], None]


def python_console() -> str:
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    return str(executable)


class Cancelled(Exception):
    """The job was stopped before its current stage committed."""


class Control:
    def __init__(self, report: Progress | None = None):
        self.report = report or (lambda _message, _fraction: None)
        self.cancelled = threading.Event()
        self.running = threading.Event()
        self.running.set()
        self.pause_file: Path | None = None

    def pause(self):
        self.running.clear()
        if self.pause_file is not None:
            self.pause_file.touch()

    def resume(self):
        self.running.set()
        if self.pause_file is not None:
            self.pause_file.unlink(missing_ok=True)

    def cancel(self):
        self.cancelled.set()
        self.resume()

    def checkpoint(self, *, wait: bool = True):
        if wait:
            while not self.cancelled.is_set() and not self.running.wait(0.1):
                pass
        if self.cancelled.is_set():
            raise Cancelled("Job cancelled")


@contextmanager
def pending(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}{path.suffix}")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_process(
    args: list[str],
    control: Control,
    on_line: Callable[[str], None] | None = None,
    *,
    env: dict | None = None,
) -> str:
    control.checkpoint()
    windows = os.name == "nt"
    process = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        start_new_session=not windows,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    lines: queue.Queue = queue.Queue()

    def read():
        assert process.stdout is not None
        try:
            for line in process.stdout:
                lines.put(line.rstrip())
        finally:
            lines.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    tail: list[str] = []
    try:
        while True:
            control.checkpoint(wait=False)
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            tail = (tail + [line])[-40:]
            if on_line:
                on_line(line)
        if process.wait():
            raise RuntimeError(f"{Path(args[0]).name} exited {process.returncode}\n" + "\n".join(tail))
        control.checkpoint()
        return "\n".join(tail)
    finally:
        if process.poll() is None:
            if windows:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                if process.poll() is None:
                    process.kill()
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
        reader.join(timeout=2)
        if process.stdout:
            process.stdout.close()


def external_checkpoint(pause_file: Path | None):
    while pause_file and pause_file.exists():
        time.sleep(0.1)
