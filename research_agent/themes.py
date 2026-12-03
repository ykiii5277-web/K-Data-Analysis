"""Application-wide color palettes for the Windows workbench."""
from dataclasses import dataclass
from functools import lru_cache
from string import Template

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap


@dataclass(frozen=True)
class Theme:
    canvas: str
    surface: str
    tint: str
    border: str
    text: str
    muted: str
    selected: str
    accent: str
    accent_text: str = "#ffffff"
    dark: bool = False


DEFAULT_THEME = "燕麦"
THEMES = {
    "燕麦": Theme("#f6f2eb", "#fffcf7", "#eee7db", "#d8cfc1", "#3f3b35", "#71675b", "#e8d9c2", "#806b4e"),
    "黑白": Theme("#f4f4f4", "#ffffff", "#e9e9e9", "#cccccc", "#202020", "#575757", "#dddddd", "#303030"),
    "蓝白": Theme("#f3f7fd", "#ffffff", "#e5effd", "#bccfe8", "#1e3558", "#4c6481", "#d4e5fb", "#315e9e"),
    "青绿": Theme("#eaf5f0", "#f8fffc", "#d7eee4", "#abcfc0", "#183e35", "#45675e", "#c1e3d5", "#286b5a"),
    "夏橘": Theme("#fff2e5", "#fffcf6", "#ffe4cc", "#e2c0a1", "#55311d", "#805b43", "#ffd5b1", "#a74e24"),
    "科技蓝": Theme("#101b2e", "#16263e", "#1c304b", "#3b5578", "#eaf3ff", "#a8bbd3", "#294a72", "#3467a5", dark=True),
    "护眼": Theme("#e6ecdc", "#f2f5e8", "#d9e4ce", "#bac9ac", "#354332", "#576450", "#cad8bd", "#526b4c"),
}


def mix(first, second, amount):
    a, b = QColor(first), QColor(second)
    return QColor(*(round(x+(y-x)*amount) for x,y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


STYLE = Template("""
QWidget {font-family:'Microsoft YaHei';font-size:13px;color:$text;background:$canvas;}
QMainWindow {background:$canvas;} QLabel#title {font-size:26px;font-weight:600;color:$text;}
QLabel#muted {color:$muted;}
QLabel#temporaryEmpty {background:$surface;color:$border;font-size:50px;font-weight:600;}
QPushButton {background:$surface;border:1px solid $border;border-radius:5px;padding:8px 15px;min-height:18px;}
QPushButton:hover {background:$hover;} QPushButton:disabled {color:$muted;background:$alternate;}
QPushButton#primary {background:$accent;color:$accent_text;border-color:$accent;}
QPushButton#primary:hover {background:$accent_hover;}
QPushButton#primary:disabled {background:$tint;color:$muted;border-color:$border;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QTextEdit,QTextBrowser {background:$surface;border:1px solid $border;border-radius:5px;padding:6px;selection-background-color:$selected;selection-color:$text;}
QComboBox QAbstractItemView {background:$surface;color:$text;border:1px solid $border;selection-background-color:$selected;selection-color:$text;}
QComboBox#typeChoice {padding:3px 6px;border:1px solid $border;margin:2px 3px;background:$surface;}
QPushButton#variableChoice {background:$surface;text-align:left;padding:6px 23px 6px 7px;}
QPushButton#variableChoice::menu-indicator {subcontrol-position:right center;right:6px;}
QPushButton#rowDetails {padding:3px 8px;margin:2px 4px;min-height:0;}
QTableView,QTableWidget,QTreeWidget#warehouseTree,QTreeWidget#variableRecycle,QListWidget {background:$surface;alternate-background-color:$alternate;gridline-color:$grid;border:1px solid $border;selection-background-color:$selected;selection-color:$text;}
QListWidget#analysisQueue {font-size:15px;}
QListWidget#analysisQueue::item {padding:6px 8px;}
QTreeWidget#methodBrowser {background:$surface;border:1px solid $border;border-radius:5px;}
QTreeWidget#methodBrowser::item {min-height:25px;padding:3px 2px;}
QTreeWidget#methodBrowser::item:hover {background:$hover;}
QTreeWidget#methodBrowser::item:selected {background:$selected;color:$text;}
QToolButton#methodToggle {background:$tint;border:1px solid $border;border-radius:5px;padding:6px 3px;}
QToolButton#methodToggle:hover {background:$hover;}
QLabel#sectionHeading {font-weight:600;}
QHeaderView::section {background:$tint;padding:8px;border:0;border-right:1px solid $grid;font-weight:500;}
QWidget#customPanel,QWidget#datasetActions,QWidget#flowCard {background:$alternate;border:1px solid $border;border-radius:7px;}
QWidget#customPanel QLabel,QWidget#datasetActions QLabel,QWidget#flowCard QLabel {background:transparent;}
QLabel#sectionTitle {font-size:15px;font-weight:600;}
QLabel#summaryValue {font-size:19px;font-weight:600;}
QLabel#stepActive,QLabel#stepComplete,QLabel#stepPending {padding:9px 5px;border-radius:5px;}
QLabel#stepActive {background:$accent;color:$accent_text;font-weight:600;}
QLabel#stepComplete {background:$selected;color:$text;}
QLabel#stepPending {background:$tint;color:$muted;}
QPushButton#stepActive,QPushButton#stepAvailable,QPushButton#stepPending {padding:5px;border:1px solid transparent;}
QPushButton#stepActive {background:$accent;color:$accent_text;font-weight:600;}
QPushButton#stepAvailable {background:$selected;color:$text;}
QPushButton#stepAvailable:hover {background:$hover;border-color:$border;}
QPushButton#stepPending {background:$tint;color:$muted;}
QTabWidget::pane {border:1px solid $border;background:$surface;}
QTabBar::tab {background:$tint;padding:10px 18px;} QTabBar::tab:selected {background:$selected;}
QGroupBox {border:1px solid $border;border-radius:6px;margin-top:14px;padding:14px 10px 8px;}
QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 4px;}
QCheckBox {spacing:7px;padding:3px;} QProgressBar {border:0;background:$tint;max-height:5px;} QProgressBar::chunk {background:$accent;}
QScrollArea {border:0;} QSplitter::handle {background:$border;}
QMainWindow::separator {width:7px;height:7px;background:$border;}
QMainWindow::separator:hover {background:$accent;}
QDockWidget {border:1px solid $border;}
QToolBar#workspaceToolbar {background:$tint;border:none;padding:4px 8px;spacing:4px;}
QToolBar#workspaceToolbar QLabel {background:transparent;}
QWidget#windowRibbonContent,QScrollArea#windowRibbon {background:$tint;}
QToolButton#homeControl {background:$surface;border:1px solid $border;border-radius:6px;padding:7px 9px;}
QToolButton#homeControl:hover,QToolButton#homeControl:focus {background:$selected;border-color:$accent;}
QWidget#homeHero {background:$tint;border:1px solid $border;border-radius:18px;}
QWidget#homeHero QWidget {background:transparent;}
QWidget#homeHero QLabel#homeLogo {background:$surface;border:1px solid $border;border-radius:14px;}
QLabel#homeBrand {font-size:39px;font-weight:700;}
QLabel#homeSubtitle {font-size:18px;font-weight:600;}
QLabel#homeDescription {color:$muted;}
QPushButton#homeTile {background:$surface;border:1px solid $border;border-radius:12px;padding:0;min-height:104px;}
QPushButton#homeTile:hover {background:$alternate;border-color:$accent;}
QPushButton#homeTile:focus {border:2px solid $accent;}
QPushButton#homeTile:pressed {background:$selected;}
QPushButton#homeTile QLabel {background:transparent;}
QPushButton#homeTile QLabel#homeSymbol {background:$tint;border-radius:10px;}
QLabel#homeTileTitle {font-size:17px;font-weight:600;}
QWidget#guideSection {background:$surface;border:1px solid $border;border-radius:9px;}
QWidget#guideSection QLabel {background:transparent;}
QScrollArea#windowRibbon QScrollBar:horizontal {height:7px;background:$tint;}
QScrollArea#windowRibbon QScrollBar::handle:horizontal {background:$muted;border-radius:3px;min-width:24px;}
QScrollArea#windowRibbon QScrollBar::add-line:horizontal,QScrollArea#windowRibbon QScrollBar::sub-line:horizontal {width:0;}
QToolButton#managedWindow,QToolButton#themeControl {background:$surface;border:1px solid $border;border-radius:6px;padding:6px 19px 6px 8px;}
QToolButton#managedWindow:hover,QToolButton#managedWindow:pressed,QToolButton#themeControl:hover,QToolButton#themeControl:pressed {background:$hover;}
QToolButton#managedWindow::menu-indicator,QToolButton#themeControl::menu-indicator {subcontrol-position:right center;right:5px;}
QToolButton#arrangeWindows {background:$selected;border:1px solid $border;border-radius:6px;padding:7px 11px;}
QToolButton#arrangeWindows:hover {background:$hover;}
QMenu {background:$surface;border:1px solid $border;padding:4px;}
QMenu::item {padding:7px 18px 7px 28px;}
QMenu::item:selected {background:$selected;color:$text;}
QWidget#panelTitle {background:$tint;}
QWidget#panelTitle QLabel {background:transparent;font-weight:600;}
QWidget#panelTitle QToolButton {background:transparent;border:0;border-radius:4px;padding:3px;}
QWidget#panelTitle QToolButton:hover {background:$hover;}
QWidget#panelTitle QToolButton#closePanel:hover {background:$danger_bg;}
QPushButton#rowAction,QPushButton#deleteDataset {padding:4px;min-height:20px;}
QPushButton#deleteDataset {background:$danger_bg;color:$danger;border-color:$border;}
QPushButton#deleteDataset:hover {background:$hover;}
QPushButton#warehousePrimary {background:$accent;border:1px solid $accent;color:$accent_text;font-size:15px;font-weight:600;}
QPushButton#warehousePrimary:hover {background:$accent_hover;}
QPushButton#warehousePrimary:disabled {background:$accent;color:$inactive_accent_text;}
QPushButton#warehouseLink {padding:3px 9px;min-height:16px;}
QWidget#warehouseTitle,QWidget#warehouseTitle QLabel {background:transparent;}
QWidget#warehouseTitle QToolButton {background:transparent;border:0;padding:3px;border-radius:4px;}
QWidget#warehouseTitle QToolButton:hover {background:$hover;}
""")


DEFAULT_FONT_SIZE = 15
FONT_SIZES = (11, 12, 13, 14, 15, 16, 17, 18)
STYLE_BASE_FONT_SIZE = 13  # Reference size used by the stylesheet above.


def apply_theme(app, name, font_size=DEFAULT_FONT_SIZE):
    import re

    theme = THEMES[name]
    palette = app.style().standardPalette()
    roles = {"Window":theme.canvas, "WindowText":theme.text, "Base":theme.surface,
             "AlternateBase":mix(theme.surface,theme.tint,.55), "Text":theme.text,
             "Button":theme.tint, "ButtonText":theme.text, "ToolTipBase":theme.surface,
             "ToolTipText":theme.text, "Highlight":theme.selected, "HighlightedText":theme.text,
             "PlaceholderText":theme.muted, "Mid":theme.border, "Link":theme.accent if not theme.dark else "#8bbcff"}
    for role, value in roles.items():
        palette.setColor(getattr(QPalette.ColorRole,role), QColor(value))
    for role in ("WindowText", "Text", "ButtonText"):
        palette.setColor(QPalette.ColorGroup.Disabled,getattr(QPalette.ColorRole,role),QColor(theme.muted))
    app.setProperty("research_agent_theme",name)
    app.setProperty("research_agent_font_size", font_size)
    app.setPalette(palette)
    css = STYLE.substitute(vars(theme) | {
        "hover":mix(theme.selected,theme.tint,.35), "alternate":roles["AlternateBase"],
        "grid":mix(theme.border,theme.surface,.35), "accent_hover":mix(theme.accent,"#000000",.12),
        "inactive_accent_text":mix(theme.accent_text,theme.accent,.36),
        "danger":"#ffb8a7" if theme.dark else "#864033",
        "danger_bg":mix(theme.surface,"#cc5847",.24 if theme.dark else .11),
    })
    app.setStyleSheet(re.sub(r"(font-size:)(\d+)px", lambda match:
                             f"{match[1]}{round(int(match[2])*font_size/STYLE_BASE_FONT_SIZE)}px", css))


@lru_cache(maxsize=None)
def theme_swatch(name):
    theme = THEMES[name]
    pixmap = QPixmap(36, 36)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(theme.border))
    painter.setBrush(QColor(theme.canvas))
    painter.drawRoundedRect(QRectF(1, 1, 16, 16), 4, 4)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(theme.accent))
    painter.drawRoundedRect(QRectF(4, 4, 10, 10), 3, 3)
    painter.end()
    return QIcon(pixmap)
