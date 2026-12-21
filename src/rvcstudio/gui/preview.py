"""Playback and lightweight plots for source and clip review."""

from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget
from scipy import signal


def preview_data(path: Path, pitches=()):
    with sf.SoundFile(path) as file:
        rate = file.samplerate
        samples = file.read(min(file.frames, rate * 30), dtype="float32", always_2d=True).mean(axis=1)
    selections = np.array_split(samples, min(max(len(samples), 1), 750))
    envelope = [(float(item.min()), float(item.max())) for item in selections if item.size]
    spectrogram = None
    if len(samples) >= 512:
        _, _, spectrum = signal.stft(samples, rate, nperseg=512, noverlap=256)
        step = max(1, spectrum.shape[1] // 720)
        power = 20 * np.log10(np.maximum(np.abs(spectrum[:116, ::step]), 1e-6))
        index = np.asarray(np.clip((power + 78) / 66, 0, 1)[::-1] * 255, dtype=np.uint8)
        rgb = np.ascontiguousarray(np.stack((index // 3 + 15, index // 2 + 20, index // 4 + 35), axis=-1))
        height, width, _ = rgb.shape
        spectrogram = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    return envelope, spectrogram, list(pitches)


class Plot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.envelope, self.spectrogram, self.pitch = [], None, []
        self.labels = ("Waveform (first 30 s)", "Spectrogram", "Pitch distribution")

    def set_data(self, data):
        self.envelope, self.spectrogram, self.pitch = data
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        fill = QColor("#101c2b")
        for top, height, label in zip((0, 69, 144), (64, 70, 72), self.labels, strict=True):
            painter.fillRect(0, top, self.width(), height, fill)
            painter.setPen(QColor("#d3e2ef"))
            painter.drawText(10, top + 16, label)
        if self.envelope:
            painter.setPen(QPen(QColor("#41d5bf"), 1))
            for index, (low, high) in enumerate(self.envelope):
                x = int(index * self.width() / len(self.envelope))
                painter.drawLine(
                    x, int(42 - np.clip(low, -1, 1) * 18), x, int(42 - np.clip(high, -1, 1) * 18)
                )
        if self.spectrogram:
            from PySide6.QtCore import QRect

            painter.drawImage(QRect(0, 88, self.width(), 50), self.spectrogram)
        if self.pitch:
            # Octave-spaced range with fixed bin edges to compare clips.
            edges = np.geomspace(55, 1000, 25)
            counts, edges = np.histogram(self.pitch, bins=edges)
            tallest = max(int(counts.max()), 1)
            width = self.width() / len(counts)
            for index, count in enumerate(counts):
                height = int(count * 25 / tallest)
                painter.fillRect(
                    int(index * width), 193 - height, max(1, int(width) - 2), height, QColor("#77a8ff")
                )
            painter.setPen(QColor("#d3e2ef"))
            painter.drawText(10, 210, "55 Hz")
            painter.drawText(max(10, self.width() - 64), 210, "1,000 Hz")
        painter.end()


class Player(QWidget):
    def __init__(self):
        super().__init__()
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.55)
        self.media = QMediaPlayer(self)
        self.media.setAudioOutput(self.audio)
        self.play = QPushButton()
        self.pause = QPushButton()
        self.stop = QPushButton()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.elapsed = QLabel("00:00 / 00:00")
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.plot = Plot()
        self.media.durationChanged.connect(self.slider.setMaximum)
        self.media.positionChanged.connect(self._position)
        self.media.errorOccurred.connect(lambda _error, text: self.title.setText(text))
        self.slider.sliderMoved.connect(self.media.setPosition)
        self.play.clicked.connect(self.media.play)
        self.pause.clicked.connect(self.media.pause)
        self.stop.clicked.connect(self.media.stop)
        row = QHBoxLayout()
        for widget in (self.play, self.pause, self.stop, self.slider, self.elapsed):
            row.addWidget(widget, 1 if widget is self.slider else 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addLayout(row)
        layout.addWidget(self.plot)

    def localize(self, japanese):
        self.play.setText("再生" if japanese else "Play")
        self.pause.setText("一時停止" if japanese else "Pause")
        self.stop.setText("停止" if japanese else "Stop")
        self.plot.labels = (
            ("波形（冒頭30秒）", "スペクトログラム", "ピッチ分布")
            if japanese
            else ("Waveform (first 30 s)", "Spectrogram", "Pitch distribution")
        )
        self.plot.update()

    def _position(self, ms):
        with QSignalBlocker(self.slider):
            self.slider.setValue(ms)
        position, duration = ms // 1000, self.media.duration() // 1000
        self.elapsed.setText(
            f"{position // 60:02}:{position % 60:02} / {duration // 60:02}:{duration % 60:02}"
        )

    def set_file(self, path, label):
        self.media.stop()
        self.media.setSource(QUrl.fromLocalFile(str(path)))
        self.title.setText(label)
