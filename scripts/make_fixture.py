"""Mix generated speech phrases with a synthetic accompaniment into diagnostic fixtures.

Usage: python make_fixture.py OUT_DIR SECONDS [SECONDS ...]
Reads OUT_DIR/phrase-N.wav and writes fixture-<S>s-{mix,speech,accompaniment}.wav
(44.1 kHz stereo 16-bit). The output is deterministic.
"""

import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE = 44100


def read_phrase(path: Path) -> np.ndarray:
    rate, data = wavfile.read(path)
    data = data.astype(np.float32) / np.iinfo(data.dtype).max if data.dtype.kind == "i" else data
    if data.ndim == 2:
        data = data.mean(axis=1)
    divisor = gcd(RATE, rate)
    return resample_poly(data, RATE // divisor, rate // divisor).astype(np.float32)


def speech_track(phrases: list[np.ndarray], samples: int) -> np.ndarray:
    track = np.zeros(samples, dtype=np.float32)
    cursor, index = int(0.3 * RATE), 0
    while cursor < samples:
        phrase = phrases[index % len(phrases)]
        end = min(samples, cursor + len(phrase))
        track[cursor:end] = phrase[: end - cursor]
        cursor = end + int(0.6 * RATE)
        index += 1
    peak = float(np.abs(track).max()) or 1.0
    return track / peak * 0.6


def accompaniment(samples: int) -> np.ndarray:
    rng = np.random.default_rng(1070)
    time = np.arange(samples) / RATE
    chords = (
        (220.0, 277.18, 329.63),
        (196.0, 246.94, 293.66),
        (174.61, 220.0, 261.63),
        (196.0, 246.94, 392.0),
    )
    out = np.zeros((samples, 2), dtype=np.float32)
    bar = int(2 * RATE)
    for start in range(0, samples, bar):
        end = min(samples, start + bar)
        local = time[start:end] - time[start]
        envelope = np.exp(-local * 1.2).astype(np.float32)
        for note, hz in enumerate(chords[(start // bar) % len(chords)]):
            tone = np.sin(2 * np.pi * hz * local) + 0.4 * np.sin(2 * np.pi * 2 * hz * local)
            pan = 0.35 + 0.15 * note
            out[start:end, 0] += (tone * envelope * 0.12 * (1 - pan)).astype(np.float32)
            out[start:end, 1] += (tone * envelope * 0.12 * pan).astype(np.float32)
        bass = np.sin(2 * np.pi * chords[(start // bar) % len(chords)][0] / 2 * local) * 0.2
        out[start:end] += bass[:, None].astype(np.float32)
    beat = int(0.5 * RATE)
    for start in range(0, samples, beat):
        end = min(samples, start + int(0.05 * RATE))
        hat = rng.standard_normal(end - start).astype(np.float32) * np.linspace(
            0.12, 0, end - start, dtype=np.float32
        )
        out[start:end] += hat[:, None]
    return out / max(float(np.abs(out).max()), 1e-6) * 0.5


def write(path: Path, audio: np.ndarray):
    wavfile.write(path, RATE, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


def main():
    out = Path(sys.argv[1])
    phrases = [read_phrase(path) for path in sorted(out.glob("phrase-*.wav"))]
    if not phrases:
        raise SystemExit("No phrase-N.wav files found")
    for value in sys.argv[2:]:
        if not 1 <= float(value) <= 900:
            raise SystemExit(f"Fixture length must be 1-900 seconds: {value}")
        samples = int(float(value) * RATE)
        speech = speech_track(phrases, samples)
        music = accompaniment(samples)
        speech_stereo = np.repeat(speech[:, None], 2, axis=1)
        mix = np.clip(speech_stereo + music, -1, 1)
        stem = f"fixture-{int(float(value))}s"
        write(out / f"{stem}-mix.wav", mix)
        write(out / f"{stem}-speech.wav", speech_stereo)
        write(out / f"{stem}-accompaniment.wav", music)
        print(f"wrote {stem} ({samples / RATE:.1f}s)")


if __name__ == "__main__":
    main()
