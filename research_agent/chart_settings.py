"""Chart color and style controls for the desktop workbench."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)


STYLES = {"classic": "经典", "grid": "网格", "clean": "简约", "paper": "论文"}


class ChartSample(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(92)
        self.setAccessibleName("图表色预览")
        self.color = QColor("#806c4c")
        self.chart_style = "classic"

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#faf9f7") if self.chart_style == "paper" else QColor("white"))
        left, right, bottom = 22, self.width() - 16, self.height() - 16
        if self.chart_style in {"classic", "grid", "paper"}:
            painter.setPen(QColor("#e3e5e7"))
            for offset in (16, 32, 48, 64):
                painter.drawLine(left, bottom - offset, right, bottom - offset)
        painter.setPen(QColor("#6d7277"))
        painter.drawLine(left, 12, left, bottom)
        painter.drawLine(left, bottom, right, bottom)
        if self.chart_style == "paper":
            painter.drawLine(left, 12, right, 12)
            painter.drawLine(right, 12, right, bottom)
        interval = max(1, (right - left) // 8)
        for i, height in enumerate((16, 35, 29, 47, 39, 61)):
            x = left + interval * (i + 1)
            painter.fillRect(x, bottom - height, max(3, interval // 2), height, self.color)
            if self.chart_style == "paper":
                painter.setPen(QPen(self.color.darker(160)))
                painter.drawRect(x, bottom - height, max(3, interval // 2), height)
        painter.end()


class ChartSettings(QDialog):
    def __init__(self, parent, color, style, fallback_color):
        super().__init__(parent)
        self.setWindowTitle("图表色")
        self.setMinimumWidth(440)
        self.fallback = QColor(fallback_color)
        self.color = color
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        standard = QWidget()
        palette = QVBoxLayout(standard)
        palette.setContentsMargins(14, 12, 14, 12)
        swatches = QGridLayout()
        swatches.setHorizontalSpacing(3)
        swatches.setVerticalSpacing(3)
        for row in range(8):
            for column in range(14):
                if row == 7:
                    channel = round(255 * column / 13)
                    color = QColor(channel, channel, channel)
                else:
                    color = QColor.fromHsv((column * 360 // 14 + 4) % 360, 75 + 27 * row, 246 - 25 * row)
                swatch = QPushButton()
                swatch.setFixedSize(23, 22)
                swatch.setToolTip(color.name().upper())
                swatch.setAccessibleName(swatch.toolTip())
                swatch.setStyleSheet(f"QPushButton {{background:{color.name()};border:1px solid #a7a7a7;border-radius:3px;padding:0;}}"
                                     "QPushButton:hover, QPushButton:focus {border:2px solid #3c658e;}")
                swatch.clicked.connect(lambda _, selected=color: self.select_color(selected))
                swatches.addWidget(swatch, row, column)
        palette.addLayout(swatches)
        default = QPushButton("恢复默认图表色")
        default.clicked.connect(lambda: self.select_color(None))
        palette.addWidget(default, alignment=Qt.AlignmentFlag.AlignLeft)
        tabs.addTab(standard, "标准")

        custom = QWidget()
        custom_form = QFormLayout(custom)
        self.hex_edit = QLineEdit()
        self.hex_edit.setMaxLength(7)
        self.hex_edit.setPlaceholderText("#RRGGBB")
        self.hex_edit.textEdited.connect(self.update_hex)
        custom_form.addRow("十六进制", self.hex_edit)
        self.channels = []
        for label in ("红 R", "绿 G", "蓝 B"):
            channel = QSpinBox()
            channel.setRange(0, 255)
            custom_form.addRow(label, channel)
            channel.valueChanged.connect(self.update_rgb)
            self.channels.append(channel)
        tabs.addTab(custom, "自定义")

        advanced = QWidget()
        style_form = QFormLayout(advanced)
        self.style_picker = QComboBox()
        for key, label in STYLES.items():
            self.style_picker.addItem(label, key)
        self.style_picker.setCurrentIndex(self.style_picker.findData(style))
        style_form.addRow("图表风格", self.style_picker)
        note = QLabel("网格适合读数，简约省略辅助线，论文风格使用完整坐标框和较细线条。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        style_form.addRow(note)
        tabs.addTab(advanced, "高级")

        preview_bar = QHBoxLayout()
        self.preview_label = QLabel()
        preview_bar.addWidget(self.preview_label, 1)
        layout.addLayout(preview_bar)
        self.sample = ChartSample()
        layout.addWidget(self.sample)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.style_picker.currentIndexChanged.connect(self.render_sample)
        self.select_color(QColor(self.color) if self.color else None)

    def update_hex(self, value):
        valid = len(value) == 7 and value.startswith("#") and QColor(value).isValid()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)
        if valid:
            self.select_color(QColor(value), keep_text=True)

    def update_rgb(self, *_):
        self.select_color(QColor(*(channel.value() for channel in self.channels)))

    def select_color(self, color, *, keep_text=False):
        self.color = color.name() if color is not None else None
        current = color if color is not None else self.fallback
        if not keep_text:
            self.hex_edit.setText(current.name().upper())
        for channel, value in zip(self.channels, current.getRgb()):
            with QSignalBlocker(channel):
                channel.setValue(value)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        self.render_sample()

    def render_sample(self):
        self.sample.color = QColor(self.color) if self.color else self.fallback
        self.sample.chart_style = self.style_picker.currentData()
        selected = self.color.upper() if self.color else "默认图表色"
        self.preview_label.setText(f"预览 · {selected} · {self.style_picker.currentText()}")
        self.sample.update()
