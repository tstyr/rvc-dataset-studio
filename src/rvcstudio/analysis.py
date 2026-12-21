"""Speech-aware slicing and explainable, local quality estimates."""

import hashlib
from dataclasses import dataclass

import numpy as np
import webrtcvad
from scipy import fft, signal

from rvcstudio.control import Control
from rvcstudio.media import resample


@dataclass(frozen=True)
class SliceSettings:
    mode: str = "speech"
    minimum: float = 3
    maximum: float = 8
    silence_db: float = -42
    use_vad: bool = True

    def __post_init__(self):
        if self.mode not in {"speech", "singing"} or not 0.3 <= self.minimum <= self.maximum <= 30:
            raise ValueError("Use speech/singing mode and lengths within 0.3 to 30 seconds")
        if not -80 <= self.silence_db <= -12:
            raise ValueError("Silence threshold must be between -80 and -12 dBFS")


def db(value):
    return 20 * np.log10(np.maximum(value, 1e-8))


def envelope(audio: np.ndarray, hop: int) -> np.ndarray:
    padded = np.pad(audio, (0, (-len(audio)) % hop))
    return np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))


def voice_mask(audio: np.ndarray, rate: int, control: Control) -> np.ndarray:
    samples = resample(audio, rate, 16000)
    pcm = np.asarray(np.clip(samples, -1, 0.99997) * 32768, dtype="<i2")
    pcm = np.pad(pcm, (0, (-len(pcm)) % 480))
    detector = webrtcvad.Vad(1)
    detected = []
    for index, frame in enumerate(pcm.reshape(-1, 480)):
        if index % 100 == 0:
            control.checkpoint()
        detected.append(detector.is_speech(frame.tobytes(), 16000))
    return np.array(detected, dtype=bool)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    forced: bool = False
    short: bool = False


def split(audio: np.ndarray, rate: int, settings: SliceSettings, control: Control) -> list[Span]:
    hop = round(rate * 0.03)
    rms = db(envelope(audio, hop))
    active = rms > settings.silence_db
    if settings.mode == "speech" and settings.use_vad:
        voice = voice_mask(audio, rate, control)
        active[: min(len(active), len(voice))] |= voice[: len(active)] & (rms[: len(voice)] > -58)
    hits = np.flatnonzero(active)
    if not hits.size:
        return []
    # Keep brief gaps inside words/phrases. Search for quiet boundaries near the length target.
    gaps = np.flatnonzero(np.diff(hits) >= (10 if settings.mode == "singing" else 7))
    boundaries = [(int(hits[index]) + int(hits[index + 1])) // 2 for index in gaps]
    cursor = max(0, int(hits[0]) - 3)
    finish = min(len(active), int(hits[-1]) + 4)
    minimum = max(1, round(settings.minimum * rate / hop))
    maximum = max(minimum, int(settings.maximum * rate / hop))
    spans = []
    while cursor < finish:
        control.checkpoint()
        limit = min(cursor + maximum, finish)
        forced = False
        if limit == finish:
            boundary = finish
        else:
            valid = [
                point
                for point in boundaries
                if cursor + minimum <= point <= limit and finish - point >= minimum
            ]
            if valid:
                boundary = valid[-1]
            else:
                earlier = max(cursor + minimum, limit - 24)
                if finish - limit < minimum and finish - minimum >= earlier:
                    limit = finish - minimum
                boundary = earlier + int(np.argmin(rms[earlier : limit + 1]))
                forced = bool(active[min(len(active) - 1, boundary)])
        span_active = np.flatnonzero(active[cursor:boundary])
        if span_active.size:
            start = max(cursor, cursor + int(span_active[0]) - 3) * hop
            end = min(boundary, cursor + int(span_active[-1]) + 4) * hop
            end = min(len(audio), end)
            spans.append(Span(start, end, forced, end - start < rate * settings.minimum))
        cursor = boundary
    return spans


def pitch(audio: np.ndarray, rate: int) -> list[float]:
    samples = resample(audio, rate, 8000)
    size, step = 480, 320
    values = []
    for start in range(0, len(samples) - size + 1, step):
        frame = samples[start : start + size]
        if np.sqrt(np.mean(frame**2)) < 0.006:
            continue
        frame = frame - frame.mean()
        corr = signal.correlate(frame, frame, mode="full", method="fft")[size - 1 :]
        corr = corr / max(float(corr[0]), 1e-10)
        peaks, _ = signal.find_peaks(corr[8:146], height=0.53)
        if peaks.size:
            strongest = float(max(corr[peaks + 8]))
            lag = next(int(k + 8) for k in peaks if corr[k + 8] >= strongest * 0.92)
            values.append(round(8000 / lag, 1))
    return values


def content_digest(audio: np.ndarray, rate: int) -> str:
    pcm = (np.clip(resample(audio, rate, 8000), -1, 0.9999) * 32768).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def acoustic_signature(audio: np.ndarray, rate: int) -> np.ndarray:
    pcm = resample(audio, rate, 8000)
    frame = 256
    chunks = np.array_split(pcm, 16)
    vectors = []
    for chunk in chunks:
        usable = len(chunk) // frame * frame
        if not usable:
            vectors.append(np.zeros(12))
            continue
        power = np.abs(fft.rfft(chunk[:usable].reshape(-1, frame) * np.hanning(frame))) ** 2
        bands = [np.log1p(np.mean(band) * 100) for band in np.array_split(power[:, 1:], 12, axis=1)]
        vectors.append(bands - np.mean(bands))
    signature = np.asarray(vectors, dtype="float32").ravel()
    return signature / max(float(np.linalg.norm(signature)), 1e-8)


def metrics(
    raw: np.ndarray, processed: np.ndarray, rate: int, bgm: np.ndarray | None, silence_db: float = -42
) -> dict:
    levels = db(envelope(raw, max(1, round(rate * 0.02))))
    loud = float(db(np.sqrt(np.mean(processed**2))))
    quietest, active = np.percentile(levels, [10, 80])
    endings = np.flatnonzero((levels[:-1] > -28) & (levels[1:] < -30))
    tails = [
        float(np.mean(levels[cut + 1 : cut + 7]))
        for cut in endings
        if cut + 7 <= len(levels) and np.max(levels[cut + 1 : cut + 7]) < -28
    ]
    bgm_match = None
    if bgm is not None and len(bgm) == len(raw) and float(np.linalg.norm(bgm)) > 1e-6:
        bgm_match = float(abs(np.dot(raw, bgm)) / max(np.linalg.norm(raw) * np.linalg.norm(bgm), 1e-8))
    pitches = pitch(processed, rate)
    return {
        "seconds": round(len(raw) / rate, 4),
        "rms_dbfs": round(loud, 2),
        "peak_dbfs": round(float(db(np.max(np.abs(processed)))), 2),
        "clipping_ratio": round(float(np.mean(np.abs(raw) >= 0.999)), 6),
        "silence_ratio": round(float(np.mean(levels < silence_db)), 4),
        "noise_floor_dbfs_est": round(float(quietest), 2),
        "level_contrast_db_est": round(float(active - quietest), 2),
        "tail_dbfs_est": round(float(np.median(tails)), 2) if tails else None,
        "bgm_correlation_est": round(bgm_match, 4) if bgm_match is not None else None,
        "pitch_median_hz": round(float(np.median(pitches)), 1) if pitches else None,
        "pitch_hz": pitches,
    }


def assess(values: dict, span: Span, duplicate: str | None) -> tuple[int, str, list[str]]:
    reasons = []
    score = 100
    if span.short:
        reasons.append("too_short")
        score -= 25
    if duplicate:
        reasons.append("duplicate")
        score -= 35
    if span.forced:
        reasons.append("forced_boundary")
        score -= 10
    for condition, reason, penalty in (
        (values["clipping_ratio"] > 0.002, "clipping", 22),
        (values["rms_dbfs"] < -35, "quiet", 16),
        (values["rms_dbfs"] > -9, "loud", 12),
        (values["silence_ratio"] > 0.45, "silence", 18),
        (values["level_contrast_db_est"] < 10 and values["noise_floor_dbfs_est"] > -45, "noise", 10),
        (values["tail_dbfs_est"] is not None and values["tail_dbfs_est"] > -39, "tail", 8),
        (values["bgm_correlation_est"] is not None and values["bgm_correlation_est"] > 0.24, "bgm", 12),
    ):
        if condition:
            reasons.append(reason)
            score -= penalty
    status = "exclude" if span.short or duplicate else "review" if reasons else "include"
    return max(0, score), status, reasons


def normalize(audio: np.ndarray, target: float) -> np.ndarray:
    current = float(db(np.sqrt(np.mean(audio**2))))
    peak = float(db(np.max(np.abs(audio))))
    gain = min(target - current, -1 - peak, 12)
    return audio * np.float32(10 ** (gain / 20))
