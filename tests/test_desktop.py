import os

import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtMultimedia")
pytest.importorskip("PySide6.QtWidgets")


def test_desktop_opens_all_pages_and_builds_audio_preview(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from rvcstudio.gui.main import Studio
    from rvcstudio.gui.preview import preview_data
    from rvcstudio.project import Project

    monkeypatch.setenv("RVCSTUDIO_MODEL_CACHE", str(tmp_path / "models"))
    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    path = tmp_path / "練習 プロジェクト"
    Project(path, create=True)
    window = Studio(path)
    assert window.stack.count() == 11
    window.navigation.setCurrentRow(7)
    assert window.stack.currentIndex() == 7
    window.toggle_language()
    assert window.stack.currentIndex() == 7
    window.toggle_theme()
    file = tmp_path / "音声 サンプル.wav"
    sf.write(file, [0.01] * 16000, 16000)
    envelope, image, pitches = preview_data(file, [120.0, 143.0])
    assert envelope and not image.isNull() and len(pitches) == 2
    window.close()
    app.processEvents()
