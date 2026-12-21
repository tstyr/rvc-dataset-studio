"""Stage pages and their controls."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from rvcstudio.export import RATES
from rvcstudio.gpu import BACKENDS

PAGES = (
    ("Home", "ホーム"),
    ("Projects", "プロジェクト管理"),
    ("Sources", "音源取得"),
    ("Separation", "音源分離"),
    ("Cleaning", "クリーニング"),
    ("Speakers", "話者選別"),
    ("Slicing", "音声分割"),
    ("Quality", "品質評価"),
    ("Export", "データセット出力"),
    ("Settings", "設定"),
    ("Diagnostics", "デバッグ"),
)


class Pages:
    def __init__(self, window):
        self.window = window
        self.t = window.t

    def make(self):
        builders = (
            self.home,
            self.projects,
            self.sources,
            self.separation,
            self.cleaning,
            self.speakers,
            self.slicing,
            self.quality,
            self.export,
            self.settings,
            self.debug,
        )
        for (english, japanese), builder in zip(PAGES, builders, strict=True):
            page = QWidget()
            stage = QVBoxLayout(page)
            stage.setContentsMargins(24, 19, 24, 20)
            stage.setSpacing(12)
            title = QLabel(self.t(english, japanese), objectName="heading")
            stage.addWidget(title)
            builder(stage)
            stage.addStretch(1)
            self.window.stack.addWidget(page)

    def note(self, layout, english, japanese):
        note = QLabel(self.t(english, japanese), objectName="muted", wordWrap=True)
        layout.addWidget(note)
        return note

    def buttons(self, layout, *specifications):
        row = QHBoxLayout()
        for english, japanese, callback in specifications:
            row.addWidget(self.window.button(self.t(english, japanese), callback))
        row.addStretch(1)
        layout.addLayout(row)

    def home(self, layout):
        self.overview = QLabel(wordWrap=True)
        layout.addWidget(self.overview)
        self.note(
            layout,
            "Import recordings, choose processing settings, then review clips before exporting WAVs for RVC.",
            "音源を登録し、処理設定を選びます。生成されたクリップを確認してからRVC用WAVを出力できます。",
        )
        self.buttons(
            layout,
            ("Open project", "プロジェクトを開く", self.window.open_project),
            ("Run pipeline", "一括処理", lambda: self.window.run_stage("speakers")),
            ("Resume previous job", "前回のジョブを再開", self.window.resume_job),
        )

    def projects(self, layout):
        self.project = QLabel(wordWrap=True)
        layout.addWidget(self.project)
        self.buttons(
            layout,
            ("Create project", "新規プロジェクト", self.window.create_project),
            ("Open existing", "既存プロジェクトを開く", self.window.open_project),
        )
        self.note(
            layout,
            "Drop a project folder to open it. Drop audio or video files into an open project.",
            "プロジェクトフォルダをドロップして開けます。音声・動画をドロップすると登録できます。",
        )

    def sources(self, layout):
        self.source_table = QTableWidget(0, 2)
        self.source_table.setHorizontalHeaderLabels([self.t("Recording", "音源"), self.t("State", "状態")])
        self.source_table.horizontalHeader().setStretchLastSection(True)
        self.source_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.source_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.source_table.cellDoubleClicked.connect(lambda *_: self.window.preview_source("converted"))
        layout.addWidget(self.source_table)
        self.buttons(
            layout,
            ("Add files", "ファイルを追加", self.window.pick_sources),
            ("Convert with FFmpeg", "FFmpegで変換", lambda: self.window.run_stage("convert")),
            ("Preview source", "元音源を試聴", lambda: self.window.preview_source("converted")),
        )
        self.urls = QPlainTextEdit()
        self.urls.setPlaceholderText(self.t("One supported media URL per line", "対応URLを1行に1件入力"))
        self.urls.setMaximumHeight(84)
        layout.addWidget(self.urls)
        self.rights = QCheckBox(
            self.t(
                "I have permission to download and use these recordings.",
                "この音源の取得・利用に必要な許諾を得ています。",
            )
        )
        layout.addWidget(self.rights)
        self.buttons(layout, ("Download URLs", "URLを一括取得", self.window.download_sources))

    def separation(self, layout):
        form = QFormLayout()
        self.model = QComboBox()
        self.model.addItem(self.t("Skip separation", "音源分離をスキップ"), "none")
        for model in self.window.models:
            self.model.addItem(model.name, model.id)
        form.addRow(self.t("Model", "分離モデル"), self.model)
        self.backend = QComboBox()
        self.backend.addItem(self.t("Automatic", "自動"), "auto")
        for backend in BACKENDS:
            self.backend.addItem(backend, backend)
        form.addRow(self.t("Backend", "バックエンド"), self.backend)
        layout.addLayout(form)
        self.model_terms = QLabel(wordWrap=True, openExternalLinks=True)
        self.model_terms.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        layout.addWidget(self.model_terms)
        self.model.currentIndexChanged.connect(self.window.update_model_terms)
        self.note(
            layout,
            "Kim Vocal 2 is the fast MDX preset. BS-RoFormer is the higher-compute preset.",
            "Kim Vocal 2は高速なMDXプリセットです。BS-RoFormerは計算量の多い高品質プリセットです。",
        )
        self.buttons(
            layout,
            ("Separate stems", "ステムを分離", lambda: self.window.run_stage("separate")),
            ("Download model", "モデルを取得", self.window.fetch_model),
            ("Clear cached files", "キャッシュを削除", self.window.evict_model),
            ("Register manifest", "モデル定義を追加", self.window.register_model),
        )
        self.note(
            layout,
            "Use the source selected on the Sources page for comparison.",
            "音源取得画面で選択した音源について、処理前後を比較できます。",
        )
        self.buttons(
            layout,
            ("Before", "分離前", lambda: self.window.preview_source("converted")),
            ("Vocals", "ボーカル", lambda: self.window.preview_source("vocals")),
            ("Instrumental", "伴奏", lambda: self.window.preview_source("instrumental")),
        )
        self.provider = QLabel(wordWrap=True)
        layout.addWidget(self.provider)

    def cleaning(self, layout):
        self.denoise = QCheckBox(self.t("Light spectral noise reduction", "控えめなスペクトルノイズ除去"))
        self.dereverb = QCheckBox(self.t("Reduce low-level reverb tails", "低レベルの残響尾を抑制"))
        self.normalize = QCheckBox(
            self.t("Normalize clip loudness with peak protection", "ピークを保護してクリップ音量を正規化")
        )
        self.target = number(-35, -12, -22)
        form = QFormLayout()
        for widget in (self.denoise, self.dereverb, self.normalize):
            form.addRow(widget)
        form.addRow(self.t("Target RMS (dBFS)", "目標RMS（dBFS）"), self.target)
        layout.addLayout(form)
        self.buttons(
            layout,
            ("Apply cleaning", "クリーニング実行", lambda: self.window.run_stage("clean")),
            ("Preview cleaned", "処理後を試聴", lambda: self.window.preview_source("cleaned")),
        )
        self.note(
            layout,
            "Review clipping and silence measurements on the Quality page.",
            "クリッピングと無音割合は品質評価画面で確認できます。",
        )

    def speakers(self, layout):
        self.speaker_model = QLineEdit()
        self.speaker_reference = QLineEdit()
        self.speaker_segmentation = QLineEdit()
        self.threshold = number(0.35, 0.90, 0.60, 2)
        form = QFormLayout()
        form.addRow(self.t("Embedding model (.onnx)", "話者埋め込みモデル（.onnx）"), self.speaker_model)
        form.addRow(self.t("Reference audio", "参照音声"), self.speaker_reference)
        form.addRow(
            self.t("Overlap model (.onnx)", "重複発話検出モデル（.onnx）"), self.speaker_segmentation
        )
        form.addRow(self.t("Similarity threshold", "類似度のしきい値"), self.threshold)
        layout.addLayout(form)
        self.buttons(
            layout,
            ("Choose model", "話者モデルを選ぶ", lambda: self.window.pick_line(self.speaker_model)),
            ("Choose reference", "参照音声を選ぶ", lambda: self.window.pick_line(self.speaker_reference)),
            (
                "Choose overlap model",
                "重複発話モデルを選ぶ",
                lambda: self.window.pick_line(self.speaker_segmentation),
            ),
            ("Cluster and review", "クラスタリングと判定", lambda: self.window.run_stage("speakers")),
        )
        self.note(
            layout,
            "Inspect similarity, cluster IDs, and change or overlap candidates on the Quality page.",
            "品質評価画面で、一致度、クラスタ、話者交代・重複発話の候補を確認できます。",
        )

    def slicing(self, layout):
        self.mode = QComboBox()
        self.mode.addItem(self.t("Speech", "会話"), "speech")
        self.mode.addItem(self.t("Singing", "歌唱"), "singing")
        self.minimum = number(0.3, 30, 3)
        self.maximum = number(0.3, 30, 8)
        self.silence = number(-80, -12, -42)
        self.vad = QCheckBox(self.t("Use speech VAD", "会話用VADを使用"))
        self.vad.setChecked(True)
        self.mode.currentIndexChanged.connect(
            lambda: self.vad.setEnabled(self.mode.currentData() == "speech")
        )
        form = QFormLayout()
        form.addRow(self.t("Preset", "プリセット"), self.mode)
        form.addRow(self.t("Minimum seconds", "最短秒数"), self.minimum)
        form.addRow(self.t("Maximum seconds", "最長秒数"), self.maximum)
        form.addRow(self.t("Silence threshold (dBFS)", "無音しきい値（dBFS）"), self.silence)
        form.addRow(self.vad)
        layout.addLayout(form)
        self.buttons(layout, ("Split and evaluate", "分割と評価", lambda: self.window.run_stage("quality")))

    def quality(self, layout):
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                self.t("Clip", "クリップ"),
                self.t("Seconds", "秒数"),
                self.t("Score (estimate)", "推定スコア"),
                self.t("Decision", "判定"),
                self.t("Speaker", "話者"),
                self.t("Reasons", "理由"),
            ]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(lambda *_: self.window.preview_clip())
        layout.addWidget(self.table, 2)
        self.detail = QPlainTextEdit(readOnly=True)
        self.detail.setMaximumHeight(135)
        layout.addWidget(self.detail)
        self.table.itemSelectionChanged.connect(self.window.show_details)
        self.buttons(
            layout,
            ("Play selected clip", "選択音声を試聴", self.window.preview_clip),
            ("Include", "採用", lambda: self.window.decide("include")),
            ("Exclude", "除外", lambda: self.window.decide("exclude")),
            ("Restore automatic", "自動判定に戻す", lambda: self.window.decide(None)),
        )

    def export(self, layout):
        self.rate = QComboBox()
        for rate in RATES:
            self.rate.addItem(f"{rate // 1000} kHz", rate)
        self.rate.setCurrentIndex(1)
        form = QFormLayout()
        form.addRow(self.t("Sample rate (mono PCM WAV)", "サンプルレート（モノラルPCM WAV）"), self.rate)
        layout.addLayout(form)
        self.include_review = QCheckBox(
            self.t("Include pending review clips", "要確認のクリップも出力する")
        )
        self.downstream = QCheckBox(
            self.t(
                "Enable further slicing and normalization in training",
                "学習側で追加の分割・正規化を有効にする",
            )
        )
        layout.addWidget(self.include_review)
        layout.addWidget(self.downstream)
        self.note(
            layout,
            "Point Applio or rvc-rocm-windows to the exported wavs folder.",
            "Applioまたはrvc-rocm-windowsで、出力したwavsフォルダを指定します。",
        )
        self.buttons(
            layout,
            ("Export folder", "フォルダ出力", lambda: self.window.export_dataset(False)),
            ("Export ZIP", "ZIP出力", lambda: self.window.export_dataset(True)),
        )

    def settings(self, layout):
        self.fallback = QCheckBox(self.t("Allow CPU fallback", "CPUフォールバックを許可"))
        self.fallback.setChecked(True)
        layout.addWidget(self.fallback)
        self.buttons(
            layout,
            ("Switch English / 日本語", "日本語 / English 切り替え", self.window.toggle_language),
            ("Switch light / dark", "ライト / ダーク 切り替え", self.window.toggle_theme),
        )
        self.note(
            layout, f"Model cache: {self.window.cache.root}", f"モデルキャッシュ　{self.window.cache.root}"
        )

    def debug(self, layout):
        self.diagnostic = QComboBox()
        for kind in (
            "gpu",
            "rocm",
            "cuda",
            "cuda-legacy",
            "directml",
            "cpu",
            "ffmpeg",
            "yt-dlp",
            "vad",
            "separate",
            "split",
            "speakers",
            "quality",
            "export",
            "benchmark",
        ):
            self.diagnostic.addItem(kind, kind)
        layout.addWidget(self.diagnostic)
        self.buttons(
            layout,
            ("Run selected diagnostic", "検査を実行", self.window.run_debug),
            ("Save log", "ログを保存", self.window.save_log),
        )
        self.log = QPlainTextEdit(readOnly=True)
        self.log.document().setMaximumBlockCount(1200)
        layout.addWidget(self.log, 1)


def number(low, high, value, decimals=1):
    result = QDoubleSpinBox()
    result.setRange(low, high)
    result.setDecimals(decimals)
    result.setValue(value)
    return result
