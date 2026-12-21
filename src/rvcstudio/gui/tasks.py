"""Qt worker ownership and progress signals."""

import traceback

from PySide6.QtCore import QThread, Signal

from rvcstudio.control import Cancelled, Control


class Task(QThread):
    progress = Signal(str, object)
    success = Signal(object)
    failure = Signal(str)
    cancelled = Signal()

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self.control = Control(self.progress.emit)

    def run(self):
        try:
            self.success.emit(self.function(self.control))
        except Cancelled:
            self.cancelled.emit()
        except Exception:
            self.failure.emit(traceback.format_exc())
