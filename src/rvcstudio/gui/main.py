"""Windows desktop entry point and Studio workflow."""

import html
import json
import logging
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rvcstudio.analysis import SliceSettings
from rvcstudio.cli import diagnose
from rvcstudio.export import export
from rvcstudio.gui.pages import PAGES, Pages
from rvcstudio.gui.preview import Player, preview_data
from rvcstudio.gui.style import stylesheet
from rvcstudio.gui.tasks import Task
from rvcstudio.models import ModelCache
from rvcstudio.pipeline import Settings, process, settings_from
from rvcstudio.project import Project
from rvcstudio.separation import runtime_info


class Studio(QMainWindow):
    def __init__(self, root: Path | None = None):
        super().__init__()
        portable_home = os.getenv("RVCSTUDIO_PORTABLE_HOME")
        self.preferences = (
            QSettings(str(Path(portable_home) / "preferences.ini"), QSettings.Format.IniFormat)
            if portable_home
            else QSettings("tstyr", "RVC Dataset Studio")
        )
        self.japanese = self.preferences.value("language", "ja") == "ja"
        self.dark = self.preferences.value("theme", "dark") == "dark"
        override = os.getenv("RVCSTUDIO_MODEL_CACHE")
        self.cache = ModelCache(Path(override) if override else None)
        self.models = self.cache.catalog()
        self.project = Project(root) if root else None
        self.task = None
        self.preview_task = None
        self.pending_preview = None
        self.log_lines = []
        self.state = {}
        self.since = 0.0
        self.last_phase = ""
        self.setWindowTitle("RVC Dataset Studio")
        self.resize(1210, 830)
        self.setMinimumSize(860, 650)
        self.setAcceptDrops(True)
        self.rebuild()

    def t(self, english, japanese):
        return japanese if self.japanese else english

    @staticmethod
    def button(label, action):
        button = QPushButton(label)
        button.clicked.connect(action)
        return button

    def rebuild(self, options=None):
        tab = self.navigation.currentRow() if hasattr(self, "navigation") else 0
        host = QWidget()
        outer = QHBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        sidebar = QWidget(objectName="sidebar")
        sidebar.setFixedWidth(200)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(14, 20, 14, 12)
        side.addWidget(QLabel("RVC Dataset\nStudio", objectName="brand"))
        self.navigation = QListWidget(objectName="navigation")
        self.navigation.addItems([self.t(*page) for page in PAGES])
        side.addWidget(self.navigation)
        outer.addWidget(sidebar)

        body = QVBoxLayout()
        body.setContentsMargins(16, 14, 16, 14)
        toolbar = QWidget(objectName="toolbar")
        bar = QHBoxLayout(toolbar)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel(self.t("Ready", "準備完了"), objectName="status")
        self.status.setMinimumWidth(200)
        self.pause = self.button(self.t("Pause", "一時停止"), self.pause_job)
        self.cancel = self.button(self.t("Cancel", "キャンセル"), self.cancel_job)
        self.pause.setEnabled(False)
        self.cancel.setEnabled(False)
        for widget in (self.status, self.progress, self.pause, self.cancel):
            bar.addWidget(widget, 1 if widget is self.progress else 0)
        body.addWidget(toolbar)
        vertical = QSplitter(Qt.Orientation.Vertical)
        self.stack = QStackedWidget()
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self.stack)
        vertical.addWidget(scroll)
        self.player = Player()
        self.player.localize(self.japanese)
        vertical.addWidget(self.player)
        vertical.setSizes([475, 260])
        body.addWidget(vertical, 1)
        outer.addLayout(body, 1)
        self.setCentralWidget(host)
        self.pages = Pages(self)
        self.pages.make()
        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.navigation.setCurrentRow(max(0, tab))
        self.setStyleSheet(stylesheet(self.dark))
        self.update_model_terms()
        self.refresh()
        if options:
            self.apply(options)
        elif "settings" in self.state:
            self.apply(settings_from(self.state["settings"]))
        self.pages.log.setPlainText("\n".join(self.log_lines))

    def open_project(self):
        path = QFileDialog.getExistingDirectory(
            self, self.t("Open Studio project", "Studioプロジェクトを開く")
        )
        if path:
            self.load_project(Path(path))

    def create_project(self):
        path, _ = QFileDialog.getSaveFileName(
            self, self.t("New project folder", "新しいプロジェクトフォルダ")
        )
        if path:
            self.load_project(Path(path), create=True)

    def load_project(self, root, *, create=False):
        if self.task:
            return
        try:
            self.project = Project(root, create=create)
            self.refresh()
            self.apply(settings_from(self.state["settings"]) if "settings" in self.state else Settings())
        except (OSError, ValueError, RuntimeError) as exc:
            self.notice(str(exc))

    def notice(self, text):
        self.status.setText(text.splitlines()[0][:125])
        self.add_log(text)

    def add_log(self, text):
        text = str(text)
        self.log_lines.append(text)
        self.log_lines = self.log_lines[-1200:]
        self.pages.log.appendPlainText(text)

    def requires_project(self):
        if not self.project:
            self.notice(
                self.t("Create or open a project first.", "先にプロジェクトを作成または開いてください。")
            )
        return self.project and not self.task

    def refresh(self):
        pages = self.pages
        pages.source_table.setRowCount(0)
        pages.table.setRowCount(0)
        pages.detail.clear()
        if not self.project:
            self.state = {}
            label = self.t("No project open", "プロジェクトが開かれていません")
            pages.overview.setText(label)
            pages.project.setText(label)
            return
        self.state = self.project.load()
        pages.project.setText(str(self.project.root))
        self.sources = list(self.state["sources"].values())
        clips = self.state["clips"]
        pages.overview.setText(
            self.t(
                f"{len(self.sources)} recordings · {len(clips)} clips",
                f"音源 {len(self.sources)} 件 · クリップ {len(clips)} 件",
            )
        )
        pages.source_table.setRowCount(len(self.sources))
        backends = []
        for row, source in enumerate(self.sources):
            products = source["products"]
            separation = products.get("separation", {})
            result = (
                self.t("Converted", "変換済み")
                if products.get("converted")
                else self.t("Imported", "登録済み")
            )
            if separation:
                result = separation["backend"]
                peak = separation.get("peak_allocated_bytes")
                memory = f"{separation['vram'] / 1024**3:.2f} GiB"
                if peak is not None:
                    memory = (
                        self.t("Peak allocated", "ピーク割り当て") + f" {peak / 1024**3:.2f} / {memory}"
                    )
                backends.append(
                    f"{separation['name']} · {separation['provider']} · "
                    f"{memory} · "
                    f"RTF {separation['realtime_factor']:.3f}"
                )
            for column, text in enumerate((source["name"], result)):
                pages.source_table.setItem(row, column, QTableWidgetItem(text))
        pages.provider.setText("\n".join(dict.fromkeys(backends)))
        if self.sources:
            pages.source_table.selectRow(0)
        pages.table.setRowCount(len(clips))
        for row, clip in enumerate(clips):
            decision = self.state["decisions"].get(clip["id"], clip["status"])
            cluster = clip.get("speaker_cluster")
            similarity = clip.get("speaker_similarity")
            speaker = (
                "—"
                if cluster is None
                else str(cluster)
                if similarity is None
                else f"{cluster} / {similarity:.2f}"
            )
            values = (
                str(row + 1),
                f"{clip['metrics']['seconds']:.2f}",
                str(clip["score"]),
                self.decision_text(decision),
                speaker,
                self.reason_text(clip["reasons"]),
            )
            for column, value in enumerate(values):
                pages.table.setItem(row, column, QTableWidgetItem(value))

    def decision_text(self, key):
        labels = {
            "include": ("Include", "採用"),
            "exclude": ("Exclude", "除外"),
            "review": ("Review", "要確認"),
        }
        return self.t(*labels.get(key, (key, key)))

    def reason_text(self, reasons):
        translations = {
            "too_short": ("Too short", "最短時間未満"),
            "duplicate": ("Duplicate", "重複"),
            "forced_boundary": ("Active boundary", "発声中の境界候補"),
            "clipping": ("Clipping", "クリッピング"),
            "quiet": ("Quiet", "音量が小さい"),
            "loud": ("Loud", "音量が大きい"),
            "silence": ("Silence", "無音が多い"),
            "noise": ("Noise estimate", "ノイズの推定"),
            "tail": ("Tail estimate", "残響尾の推定"),
            "bgm": ("Stem correlation", "伴奏との相関"),
            "speaker_mismatch": ("Speaker mismatch", "対象話者と不一致"),
            "speaker_uncertain": ("Uncertain speaker", "話者判定が不確実"),
            "speaker_change_or_overlap": ("Change or overlap", "話者交代・重複発話の候補"),
            "speaker_overlap": ("Overlapping speakers", "重複発話の候補"),
        }
        return " / ".join(self.t(*translations.get(key, (key, key))) for key in reasons)

    def options(self):
        p = self.pages
        return Settings(
            SliceSettings(
                p.mode.currentData(),
                p.minimum.value(),
                p.maximum.value(),
                p.silence.value(),
                p.vad.isChecked(),
            ),
            p.model.currentData(),
            p.backend.currentData(),
            p.fallback.isChecked(),
            p.denoise.isChecked(),
            p.dereverb.isChecked(),
            p.target.value() if p.normalize.isChecked() else None,
            p.speaker_model.text().strip() or None,
            p.speaker_reference.text().strip() or None,
            p.threshold.value(),
            p.speaker_segmentation.text().strip() or None,
        )

    def apply(self, options):
        p = self.pages
        for widget, data in (
            (p.model, options.model),
            (p.backend, options.backend),
            (p.mode, options.slicing.mode),
        ):
            widget.setCurrentIndex(max(0, widget.findData(data)))
        for widget, checked in (
            (p.vad, options.slicing.use_vad),
            (p.denoise, options.denoise),
            (p.dereverb, options.dereverb),
            (p.normalize, options.normalize_db is not None),
            (p.fallback, options.cpu_fallback),
        ):
            widget.setChecked(checked)
        for widget, value in (
            (p.minimum, options.slicing.minimum),
            (p.maximum, options.slicing.maximum),
            (p.silence, options.slicing.silence_db),
            (p.target, options.normalize_db or -22),
            (p.threshold, options.speaker_threshold),
        ):
            widget.setValue(value)
        p.speaker_model.setText(options.speaker_model or "")
        p.speaker_reference.setText(options.speaker_reference or "")
        p.speaker_segmentation.setText(options.speaker_segmentation or "")

    def pick_line(self, editor):
        path, _ = QFileDialog.getOpenFileName(self)
        if path:
            editor.setText(path)

    def pick_sources(self):
        if self.requires_project():
            paths, _ = QFileDialog.getOpenFileNames(self, self.t("Import media", "音源を取り込む"))
            self.add_files([Path(path) for path in paths])

    def add_files(self, paths):
        if paths and self.requires_project():
            project = self.project
            self.start(lambda control: project.add_local(paths, control))

    def download_sources(self):
        if not self.requires_project():
            return
        if not self.pages.rights.isChecked():
            self.notice(
                self.t(
                    "Confirm your permission to download these recordings.",
                    "音源の取得・利用許諾を確認してください。",
                )
            )
            return
        urls = [line.strip() for line in self.pages.urls.toPlainText().splitlines() if line.strip()]
        if urls:
            project = self.project
            self.start(lambda control: project.add_urls(urls, control))

    def start(self, worker, done=None):
        if self.task:
            return
        self.last_phase = ""
        self.task = Task(worker, self)
        self.task.progress.connect(self.show_progress)
        self.task.failure.connect(self.notice)
        self.task.cancelled.connect(lambda: self.notice(self.t("Cancelled", "キャンセルしました")))
        self.task.success.connect(done or self.success)
        self.task.finished.connect(self.finish)
        self.stack.setEnabled(False)
        self.pause.setEnabled(True)
        self.cancel.setEnabled(True)
        self.task.start()

    def success(self, summary):
        self.status.setText(self.t("Completed", "完了"))
        if isinstance(summary, dict) and "job" in summary:
            summary = summary["job"]
            if summary["status"] == "partial":
                self.status.setText(self.t("Completed with errors", "一部の音源で失敗"))
        self.add_log(json.dumps(summary, ensure_ascii=False, indent=2, default=str))

    def finish(self):
        self.task.deleteLater()
        self.task = None
        self.stack.setEnabled(True)
        self.pause.setEnabled(False)
        self.cancel.setEnabled(False)
        self.pause.setText(self.t("Pause", "一時停止"))
        self.progress.setRange(0, 100)
        try:
            self.refresh()
        except (OSError, ValueError) as exc:
            self.notice(str(exc))

    def show_progress(self, message, fraction):
        if message != self.last_phase:
            self.since = time.monotonic()
            self.last_phase = message
        eta = ""
        if fraction is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(round(fraction * 100))
            if 0 < fraction < 1:
                remaining = (time.monotonic() - self.since) * (1 / fraction - 1)
                eta = f" · ~{int(remaining)} s"
        self.status.setText(message[:115] + eta)

    def pause_job(self):
        if not self.task:
            return
        if self.task.control.running.is_set():
            self.task.control.pause()
            self.pause.setText(self.t("Resume", "再開"))
            self.status.setText(self.t("Pausing at a checkpoint", "次の処理区切りで一時停止"))
        else:
            self.task.control.resume()
            self.pause.setText(self.t("Pause", "一時停止"))

    def cancel_job(self):
        if self.task:
            self.task.control.cancel()

    def _run(self, options, stage, *, benchmark=False):
        project, cache = self.project, self.cache
        if benchmark:
            from dataclasses import asdict
            from tempfile import TemporaryDirectory

            from rvcstudio.media import ffmpeg_audio
            from rvcstudio.separation import separate

            model = next((item for item in self.models if item.id == options.model), None)
            if not model:
                self.notice(self.t("Select a separation model.", "分離モデルを選択してください。"))
                return
            source = self.selected_source()
            if not source:
                return

            def measure(control):
                with TemporaryDirectory(prefix=".benchmark-", dir=project.root) as folder:
                    sample = Path(folder)
                    data = project.path(source["original"])
                    ffmpeg_audio(data, sample / "input.wav", control)
                    return {
                        "model": asdict(model)["id"],
                        **separate(
                            model,
                            cache.ensure(model, control).resolve(),
                            sample / "input.wav",
                            sample / "v.wav",
                            sample / "i.wav",
                            options.backend,
                            control,
                            fallback=options.cpu_fallback,
                        ),
                    }

            self.start(measure)
        else:
            self.start(lambda control: process(project, options, control, cache=cache, until=stage))

    def run_stage(self, stage, *, benchmark=False):
        if not self.requires_project():
            return
        try:
            options = self.options()
            model = next((item for item in self.models if item.id == options.model), None)
            if stage == "convert" or not model or self.confirm_model(model):
                self._run(options, stage, benchmark=benchmark)
        except ValueError as exc:
            self.notice(str(exc))

    def resume_job(self):
        if not self.requires_project():
            return
        if "settings" in self.state:
            self._run(settings_from(self.state["settings"]), self.state["job"]["until"])
        else:
            self.notice(self.t("No previous job", "再開できるジョブがありません"))

    def selected_model(self):
        return next((model for model in self.models if model.id == self.pages.model.currentData()), None)

    def update_model_terms(self, *_):
        model = self.selected_model()
        if model:
            count = sum(path.is_file() for path in self.cache.files(model))
            cached = self.t("cached files", "キャッシュ済みファイル")
            self.pages.model_terms.setText(
                f"{html.escape(model.license)} · "
                f'<a href="{html.escape(model.license_url)}">{self.t("Terms", "利用条件")}</a>'
                f" · {cached} {count}/{len(model.assets)}"
            )
        else:
            self.pages.model_terms.clear()

    def confirm_model(self, model):
        if not model:
            return False
        key = f"terms/{model.id}/{model.assets[0].sha256}"
        if self.preferences.value(key, False, type=bool):
            return True
        answer = QMessageBox.question(
            self,
            model.name,
            f"{model.license}\n{model.license_url}\n\n"
            + self.t("Use this model under its terms?", "利用条件に従ってこのモデルを使用しますか？"),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.preferences.setValue(key, True)
            return True
        return False

    def fetch_model(self):
        model = self.selected_model()
        if model and self.confirm_model(model):
            self.start(
                lambda control: str(self.cache.ensure(model, control)),
                lambda result: (self.success(result), self.update_model_terms()),
            )

    def evict_model(self):
        model = self.selected_model()
        if not model:
            return
        answer = QMessageBox.question(
            self,
            model.name,
            self.t("Remove downloaded model files?", "取得済みモデルファイルを削除しますか？"),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.cache.evict(model)
            self.update_model_terms()

    def register_model(self):
        file, _ = QFileDialog.getOpenFileName(self, filter="JSON (*.json)")
        if file:
            try:
                previous = self.options()
                model = self.cache.register(Path(file))
                self.models = self.cache.catalog()
                self.rebuild(previous)
                self.pages.model.setCurrentIndex(self.pages.model.findData(model.id))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.notice(str(exc))

    def selected_source(self):
        row = self.pages.source_table.currentRow()
        return self.sources[row] if self.project and 0 <= row < len(self.sources) else None

    def selected_clip(self):
        row = self.pages.table.currentRow()
        clips = self.state.get("clips", [])
        return clips[row] if 0 <= row < len(clips) else None

    def show_details(self):
        clip = self.selected_clip()
        if not clip:
            return
        details = {key: value for key, value in clip["metrics"].items() if key != "pitch_hz"}
        details.update(speaker_similarity=clip.get("speaker_similarity"), duplicate_of=clip["duplicate_of"])
        self.pages.detail.setPlainText(
            self.reason_text(clip["reasons"]) + "\n" + json.dumps(details, indent=2)
        )

    def decide(self, decision):
        clip = self.selected_clip()
        if clip and self.requires_project():
            row = self.pages.table.currentRow()
            try:
                self.project.decide(clip["id"], decision)
                self.refresh()
                self.pages.table.selectRow(row)
            except (OSError, RuntimeError, ValueError) as exc:
                self.notice(str(exc))

    def preview_source(self, kind):
        source = self.selected_source()
        if not source:
            return
        products = source["products"]
        path = products.get(kind) or products.get("separation", {}).get(kind)
        if kind == "converted" and not path:
            path = source["original"]
        if path:
            self.preview(self.project.path(path), f"{source['name']} · {kind}")
        else:
            self.notice(self.t("Run this stage before previewing.", "この工程を実行すると試聴できます。"))

    def preview_clip(self, autoplay=True):
        clip = self.selected_clip()
        if clip:
            self.preview(self.project.path(clip["file"]), clip["id"], clip["metrics"]["pitch_hz"], autoplay)

    def preview(self, path, text, pitches=(), autoplay=False):
        self.player.set_file(path, text)
        if autoplay:
            self.player.media.play()
        self.pending_preview = (path, pitches)
        if not self.preview_task:
            self.next_preview()

    def next_preview(self):
        if not self.pending_preview:
            return
        path, pitches = self.pending_preview
        self.pending_preview = None
        self.preview_task = Task(lambda _: preview_data(path, pitches), self)
        self.preview_task.success.connect(self.show_preview)
        self.preview_task.finished.connect(self.finish_preview)
        self.preview_task.start()

    def show_preview(self, values):
        if not self.pending_preview:
            self.player.plot.set_data(values)

    def finish_preview(self):
        self.preview_task.deleteLater()
        self.preview_task = None
        self.next_preview()

    def export_dataset(self, zipped):
        if not self.requires_project():
            return
        title = self.t(
            "Save ZIP" if zipped else "New dataset folder", "ZIP保存" if zipped else "新規出力フォルダ"
        )
        name, _ = QFileDialog.getSaveFileName(
            self, title, filter="ZIP (*.zip)" if zipped else "All files (*)"
        )
        if not name:
            return
        path = Path(name)
        if zipped and path.suffix.lower() != ".zip":
            path = path.with_suffix(".zip")
        project, rate = self.project, self.pages.rate.currentData()
        include, downstream = self.pages.include_review.isChecked(), self.pages.downstream.isChecked()
        self.start(
            lambda control: export(
                project, path, rate, control, include_review=include, downstream_preprocessing=downstream
            )
        )

    def run_debug(self):
        kind = self.pages.diagnostic.currentData()
        if kind in {"separate", "split", "speakers", "quality"}:
            self.run_stage(kind)
        elif kind == "export":
            self.export_dataset(True)
        elif kind == "benchmark":
            self.run_stage("separate", benchmark=True)
        elif kind == "vad":
            source = self.selected_source()
            wav = source["products"].get("converted") if source else None
            if wav:
                path = self.project.path(wav)
                self.start(lambda control: diagnose(kind, control, path))
            else:
                self.notice(self.t("Select a converted source.", "変換済み音源を選んでください。"))
        else:
            self.start(lambda control: diagnose(kind, control))

    def save_log(self):
        path, _ = QFileDialog.getSaveFileName(
            self, self.t("Save diagnostic log", "診断ログを保存"), filter="Text (*.txt)"
        )
        if path:
            Path(path).write_text(
                json.dumps(runtime_info()) + "\n" + "\n".join(self.log_lines), encoding="utf-8"
            )

    def toggle_theme(self):
        self.dark = not self.dark
        self.preferences.setValue("theme", "dark" if self.dark else "light")
        self.setStyleSheet(stylesheet(self.dark))

    def toggle_language(self):
        try:
            options = self.options()
        except ValueError as exc:
            self.notice(str(exc))
            return
        self.japanese = not self.japanese
        self.preferences.setValue("language", "ja" if self.japanese else "en")
        self.rebuild(options)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and all(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        if len(paths) == 1 and (paths[0] / "project.json").is_file():
            self.load_project(paths[0])
        else:
            self.add_files(paths)
        event.acceptProposedAction()

    def closeEvent(self, event):
        self.pending_preview = None
        if self.task:
            self.task.control.cancel()
        if (self.task and not self.task.wait(1500)) or (
            self.preview_task and not self.preview_task.wait(1500)
        ):
            event.ignore()
        else:
            event.accept()


def main():
    logging.basicConfig(level=logging.INFO)
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI Variable" if sys.platform == "win32" else "Sans Serif"))
    window = Studio(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    window.show()
    return app.exec()
