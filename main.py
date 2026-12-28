"""Запуск редактора Fluxly."""

import sys
from PySide6.QtWidgets import QApplication
from gui.main_window import Window

if __name__ == "__main__":
    app: QApplication = QApplication(sys.argv)
    app.setStyle("Fusion")
    window: Window = Window()
    window.showMaximized()
    sys.exit(app.exec())
