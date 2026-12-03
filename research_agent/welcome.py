"""The workbench home and its in-app guide."""
from PySide6.QtCore import QPointF, QRectF, Qt
from math import sin
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from . import APP_NAME
from .desktop_controls import window_icon
from .themes import THEMES, mix


ENTRIES = (
    ("model", "模型配置", "models", "连接模型服务，选择分析时使用的模型。"),
    ("warehouse", "数据集仓库", "datasets", "导入、整理和管理数据，开始新的分析。"),
    ("method-lessons", "方法演绎", "lessons", "通过案例练习统计方法，查看结果和复现代码。"),
    ("guide", "使用说明", "guide", "了解从准备数据到导出报告的完整流程。"),
)


def label(text, name, *, wrap=False):
    widget = QLabel(text)
    widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


class HeroChart(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setFixedWidth(256)
        self.setMinimumHeight(140)

    def paintEvent(self, event):
        theme = THEMES[self.host.theme_name]
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(0, (self.height() - 134) / 2)
            painter.setPen(QPen(QColor(theme.border), 1))
            for y in (20, 47, 74, 101):
                painter.drawLine(12, y, 242, y)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(mix(theme.tint, theme.accent, .23)))
            for x, height in ((28, 25), (72, 41), (116, 35), (160, 61), (204, 76)):
                painter.drawRoundedRect(QRectF(x, 101 - height, 20, height), 3, 3)
            ink = QColor(mix(theme.accent, theme.text, .35))
            points = [QPointF(x, y) for x, y in ((15, 82), (63, 69), (112, 76), (160, 47), (213, 27), (237, 12))]
            painter.setPen(QPen(ink, 2))
            painter.drawPolyline(points)
            painter.setBrush(QColor(theme.surface))
            for point in points:
                painter.drawEllipse(point, 3, 3)


class HomeBackdrop(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host

    def paintEvent(self, event):
        theme = THEMES[self.host.theme_name]
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(theme.canvas))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(mix(theme.canvas, theme.accent, .20)), 1))
            for mirrored in (False, True):
                painter.save()
                if mirrored:
                    painter.translate(self.width(), self.height())
                    painter.rotate(180)
                width = min(self.width() * .42, 520)
                height = min(self.height() * .18, 115)
                if self.host.theme_name in {"科技蓝", "蓝白", "黑白"}:
                    for row in range(5):
                        points = [QPointF(width*i/8, height*(.72-.075*i)+row*9 + 6*sin(i)) for i in range(9)]
                        painter.drawPolyline(points)
                        for point in points[1::3]:
                            painter.drawEllipse(point, 2, 2)
                else:
                    for row in range(8):
                        points = [QPointF(width*i/40, height*(.40+.3*sin(i/10+row/12))-i+row*7)
                                  for i in range(41)]
                        painter.drawPolyline(points)
                painter.restore()


class HomePage(QScrollArea):
    def __init__(self, host):
        super().__init__()
        self.setObjectName("workbenchHome")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = HomeBackdrop(host)
        self.setWidget(body)
        outer = QHBoxLayout(body)
        outer.setContentsMargins(32, 24, 32, 24)
        outer.addStretch(1)
        content = QWidget()
        content.setObjectName("homeContent")
        content.setStyleSheet("QWidget#homeContent {background: transparent;}")
        content.setMaximumWidth(1120)
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        outer.addWidget(content, 24)
        outer.addStretch(1)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(20)
        layout.addStretch(1)

        hero = QWidget()
        hero.setObjectName("homeHero")
        banner = QHBoxLayout(hero)
        banner.setContentsMargins(32, 28, 30, 28)
        banner.setSpacing(20)
        logo = label("", "homeLogo")
        self.logo = logo
        logo.setFixedSize(78, 78)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        banner.addWidget(logo, 0, Qt.AlignmentFlag.AlignVCenter)
        identity = QVBoxLayout()
        identity.setSpacing(6)
        identity.addWidget(label(APP_NAME, "homeBrand"))
        identity.addWidget(label("数据分析工作台", "homeSubtitle"))
        identity.addWidget(label("整理数据、探索规律并生成可复现的分析报告。", "homeDescription", wrap=True))
        banner.addLayout(identity, 1)
        self.chart = HeroChart(host)
        banner.addWidget(self.chart)
        layout.addWidget(hero)

        grid = QGridLayout()
        grid.setSpacing(14)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.cards = {}
        for index, (key, title, icon, description) in enumerate(ENTRIES):
            card = QPushButton()
            card.setObjectName("homeTile")
            card.setAccessibleName(title)
            card.setAccessibleDescription(description)
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            row = QHBoxLayout(card)
            row.setContentsMargins(20, 14, 20, 14)
            row.setSpacing(16)
            symbol = label("", "homeSymbol")
            symbol.setFixedSize(48, 48)
            symbol.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(symbol)
            copy = QVBoxLayout()
            copy.setSpacing(5)
            heading = label(title, "homeTileTitle")
            detail = label(description, "homeDescription", wrap=True)
            copy.addWidget(heading)
            copy.addWidget(detail)
            row.addLayout(copy, 1)
            forward = label("", "homeForward")
            row.addWidget(forward)
            for child in (symbol, heading, detail, forward):
                child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            card.clicked.connect(lambda _checked, panel_key=key: host.focus_panel(host.panels[panel_key]))
            grid.addWidget(card, index // 2, index % 2)
            self.cards[key] = card
        layout.addLayout(grid)
        layout.addStretch(1)
        self.refresh_theme()

    def refresh_theme(self):
        theme = THEMES[self.chart.host.theme_name]
        image = self.chart.host.windowIcon().pixmap(68, 68).toImage()
        if self.chart.host.theme_name != "燕麦":
            ink = theme.text if theme.dark else theme.accent
            palette = [QColor(mix(ink, theme.surface, (i/255)**1.6)) for i in range(256)]
            for y in range(image.height()):
                for x in range(image.width()):
                    pixel = image.pixelColor(x, y)
                    shade = palette[pixel.lightness()]
                    shade.setAlpha(pixel.alpha())
                    image.setPixelColor(x, y, shade)
        self.logo.setPixmap(QPixmap.fromImage(image))
        self.widget().update()
        for key, _, icon, _ in ENTRIES:
            card = self.cards[key]
            card.findChild(QLabel, "homeSymbol").setPixmap(window_icon(icon).pixmap(28, 28))
            card.findChild(QLabel, "homeForward").setPixmap(window_icon("forward").pixmap(20, 20))
        self.chart.update()

