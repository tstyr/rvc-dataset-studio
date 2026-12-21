"""Optional local speaker embeddings and conservative review flags."""

from pathlib import Path

import numpy as np

from rvcstudio.control import Control
from rvcstudio.media import read_audio, resample


class SpeakerEncoder:
    def __init__(self, model: Path):
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("Install the speaker extra to use a sherpa-onnx embedding model") from exc
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2, provider="cpu")
        )

    def embed(self, audio: np.ndarray, rate: int) -> np.ndarray | None:
        stream = self.extractor.create_stream()
        stream.accept_waveform(16000, resample(audio, rate, 16000).tolist())
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        vector = np.array(self.extractor.compute(stream), dtype="float32")
        norm = float(np.linalg.norm(vector))
        if np.isfinite(norm) and norm > 1e-8:
            return vector / norm
        return None


def review_speakers(
    clips: list[dict],
    root: Path,
    model: Path,
    reference: Path | None,
    control: Control,
    threshold: float = 0.60,
):
    encoder = SpeakerEncoder(model)
    target = None
    if reference:
        target = encoder.embed(*read_audio(reference))
        if target is None:
            raise ValueError("The speaker reference needs more audible speech")
    centroids = []
    for index, clip in enumerate(clips):
        control.checkpoint()
        control.report("speaker", index / max(len(clips), 1))
        audio, rate = read_audio(root / clip["file"])
        profile = encoder.embed(audio, rate)
        reasons = list(clip["reasons"])
        clip["speaker_cluster"] = None
        clip["speaker_similarity"] = None
        if profile is None:
            reasons.append("speaker_uncertain")
        else:
            scores = np.array([np.dot(profile, vec) for vec, _ in centroids])
            cluster = int(np.argmax(scores)) if scores.size else -1
            if cluster < 0 or scores[cluster] < threshold:
                cluster = len(centroids)
                centroids.append((profile, 1))
            else:
                previous, count = centroids[cluster]
                vector = previous * count + profile
                centroids[cluster] = (vector / np.linalg.norm(vector), count + 1)
            clip["speaker_cluster"] = cluster + 1
            if target is not None:
                similarity = float(np.dot(target, profile))
                clip["speaker_similarity"] = round(similarity, 4)
                if similarity < threshold - 0.1:
                    reasons.append("speaker_mismatch")
                elif similarity < threshold + 0.08:
                    reasons.append("speaker_uncertain")
            if len(audio) >= rate * 3:
                midpoint = len(audio) // 2
                first = encoder.embed(audio[: midpoint + rate // 4], rate)
                second = encoder.embed(audio[midpoint - rate // 4 :], rate)
                if (
                    first is not None
                    and second is not None
                    and float(np.dot(first, second)) < threshold - 0.1
                ):
                    reasons.append("speaker_change_or_overlap")
        clip["reasons"] = reasons
        if clip["status"] != "exclude":
            if "speaker_mismatch" in reasons:
                clip["status"] = "exclude"
            elif any(reason.startswith("speaker_") for reason in reasons):
                clip["status"] = "review"
