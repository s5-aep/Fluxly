"""Масштабируемые SVG-кнопки панели инструментов."""

from pathlib import Path
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPaintEvent
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QPushButton

KEYS = ("H", "Q", "F", "B", "P", "Shift+F", "Shift+B", "Shift+P", "L")
FILES = ("hand", "charge", "function", "bezier", "pencil", "area", "loop", "sketch", "probe")


class ToolButton(QPushButton):
    def __init__(self, index: int, title: str) -> None:
        super().__init__()
        self.setObjectName("tool")
        self.setToolTip(f"{title} ({KEYS[index]})")
        self.setAccessibleName(title)
        self.setFixedSize(34, 34)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        svg: bytes = (
            Path(__file__).resolve().parents[1] / "assets" / "icons" / (FILES[index] + ".svg")
        ).read_bytes()
        self.svg = svg
        self.icons = [
            QSvgRenderer(svg.replace(b"#CBD0DA", v), self) for v in (b"#CBD0DA", b"#FFFFFF", b"#8BC5FF")
        ]

    def set_accent(self, color: str) -> None:
        self.icons[2].load(self.svg.replace(b"#CBD0DA", color.encode()))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        self.icons[2 if self.isChecked() else int(self.underMouse())].render(
            painter, QRectF(6, 6, 22, 22)
        )
        painter.end()
