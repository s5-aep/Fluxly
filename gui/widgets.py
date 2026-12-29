from __future__ import annotations
from typing import Callable, Any
import math
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QPushButton,
    QCheckBox,
    QMessageBox,
    QDialog,
    QDialogButtonBox,
)

STYLE = """
QWidget{background:#242529;color:#d9dce3;font-family:'Segoe UI','DejaVu Sans';font-size:12px}
QMainWindow,QSplitter::handle,QWidget#base{background:#111216}
QWidget#bar{background:#292a2f}
QLabel{background:transparent}
QLabel#brand{color:#94baff;font-size:19px;font-weight:700}
QLabel#title{font-weight:600;color:#ecedf4;font-size:13px}
QLabel#hint{color:#9ba6b7;font-size:11px}
QLabel#blue{color:#82b5ff;font-size:12px}
QPushButton{background:#313339;border:1px solid #3c3e44;padding:5px 8px;border-radius:4px}
QPushButton:hover{background:#414652;color:white}
QPushButton:checked,QPushButton#primary{background:#264870;color:#b5d8ff;border-color:#487dc1}
QPushButton#primary:hover{background:#345e93}
QPushButton#tool{background:transparent;border:1px solid transparent;padding:0}
QPushButton#tool:hover{background:#41454c}
QPushButton#tool:checked{background:#253e5a;border-color:#41628a}
QPushButton#preset{text-align:left;padding:7px;background:#2c2e34;border:0}
QPushButton#preset:hover{background:#354966}
QListWidget,QScrollArea{border:0;background:#242529;outline:none}
QListWidget::item{padding:9px 5px;border-bottom:1px solid #303239}
QListWidget::item:selected{background:#354660;color:#e4edff}
QLineEdit,QComboBox{background:#191b20;border:1px solid #41434b;color:#a6cfff;padding:4px;border-radius:3px;min-height:16px}
QLineEdit:focus{border-color:#639fe9}
QComboBox QAbstractItemView{selection-background-color:#335d88}
QCheckBox{spacing:5px}
QCheckBox::indicator{width:12px;height:12px;border:1px solid #62666f;border-radius:3px;background:#181b20}
QCheckBox::indicator:checked{background:#79b4ff;border:2px solid #41699a;width:10px;height:10px}
QScrollBar:vertical{background:#222328;width:9px}
QScrollBar::handle:vertical{background:#50545e;border-radius:4px;min-height:20px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
QToolTip{color:white;background:#2a2d34;border:1px solid #515866}
"""
STEPS = ["Кривые, м", "Фигуры, м", "Поле, м"]


def panel(horizontal: bool = False, pad: int = 9, gap: int = 6) -> tuple[QWidget, Any]:
    widget = QWidget()
    layout = QHBoxLayout(widget) if horizontal else QVBoxLayout(widget)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return widget, layout


def label(title: str, style: str = "title") -> QLabel:
    l = QLabel(title)
    l.setObjectName(style)
    l.setTextFormat(Qt.PlainText)
    return l


def button(title: str, callback: Callable, style: str = "") -> QPushButton:
    b = QPushButton(title)
    b.setObjectName(style)
    b.clicked.connect(lambda _: callback())
    return b


def edit(v: Any, width: int = 0) -> QLineEdit:
    e = QLineEdit(str(v))
    e.setMinimumWidth(36)
    if width:
        e.setFixedWidth(width)
    return e


def number(s: str) -> float:
    val = float(s.replace(",", "."))
    if not math.isfinite(val):
        raise ValueError("Введите конечное число")
    return val


def form() -> QFormLayout:
    f = QFormLayout()
    f.setSpacing(7)
    f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    return f


def dialog(w: QWidget, title: str, items: dict[str, Any], apply: Callable) -> None:
    box = QDialog(w)
    box.setWindowTitle(title)
    box.setMinimumWidth(395)
    layout = QVBoxLayout(box)
    fields = form()
    layout.addLayout(fields)
    edits = {}
    for key, value in items.items():
        if isinstance(value, bool):
            item = QCheckBox()
            item.setChecked(value)
            edits[key] = item
        else:
            edits[key] = edit(value)
    for k, item in edits.items():
        fields.addRow(k, item)
    actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    layout.addWidget(actions)
    actions.rejected.connect(box.reject)

    def commit() -> None:
        try:
            apply(
                [e.isChecked() if isinstance(e, QCheckBox) else e.text().strip() for e in edits.values()]
            )
            box.accept()
        except Exception as exc:
            QMessageBox.warning(box, "Проверьте значения", str(exc))

    actions.accepted.connect(commit)
    box.exec()
