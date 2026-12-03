"""Window controls shared by the workbench toolbar and dock title bars."""
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (
    QDockWidget, QHBoxLayout, QLabel, QMenu, QScrollArea,
    QSizePolicy, QToolBar, QToolButton, QWidget,
)

from .desktop_controls import window_icon
from .themes import DEFAULT_FONT_SIZE, FONT_SIZES, THEMES, theme_swatch


def icon_button(name, icon, callback):
    button = QToolButton()
    button.setIcon(window_icon(icon))
    button.setIconSize(QSize(18, 18))
    button.setToolTip(name)
    button.setAccessibleName(name)
    button.clicked.connect(callback)
    return button


class PanelDock(QDockWidget):
    def __init__(self, host, key, title, panel, base):
        super().__init__(title, host)
        self.host, self.key, self.panel, self.base = host, key, panel, base
        self.presentation = "visible"
        self.setObjectName(f"panel-{key}")
        self.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        if not base:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        if key == "warehouse":
            self.setWidget(panel)
        else:
            viewport = QScrollArea()
            viewport.setWidgetResizable(True)
            viewport.setMinimumSize(255, 140)
            viewport.setWidget(panel)
            self.setWidget(viewport)
        self.build_title_bar()

    def build_title_bar(self):
        bar = QWidget()
        bar.setObjectName("panelTitle")
        row = QHBoxLayout(bar)
        row.setContentsMargins(11, 3, 6, 3)
        row.setSpacing(4)
        label = QLabel(self.windowTitle())
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.windowTitleChanged.connect(label.setText)
        row.addWidget(label, 1)
        self.minimize_button = None
        if not self.base:
            self.minimize_button = icon_button("最小化", "minimized", lambda: self.host.minimize_panel(self))
            row.addWidget(self.minimize_button)
        self.fullscreen_button = icon_button("全屏", "fullscreen", lambda: self.host.toggle_fullscreen(self))
        row.addWidget(self.fullscreen_button)
        self.close_button = icon_button("关闭", "close", self.close)
        self.close_button.setObjectName("closePanel")
        row.addWidget(self.close_button)
        self.setTitleBarWidget(bar)

    def update_fullscreen_button(self, active):
        title = "退出全屏" if active else "全屏"
        self.fullscreen_button.setIcon(window_icon("restore" if active else "fullscreen"))
        self.fullscreen_button.setToolTip(title)
        self.fullscreen_button.setAccessibleName(title)
        self.close_button.setIcon(window_icon("close"))
        if self.minimize_button:
            self.minimize_button.setIcon(window_icon("minimized"))

    def closeEvent(self, event):
        if not self.host.can_close_panel(self):
            event.ignore()
            return
        self.host.exit_fullscreen()
        super().closeEvent(event)
        if event.isAccepted():
            self.host.panel_closed(self)


class WindowStrip(QToolBar):
    STATE_NAMES = {"visible":"显示中", "minimized":"已最小化", "hidden":"已关闭", "fullscreen":"全屏", "background":"在后台"}

    def __init__(self, host):
        super().__init__("窗口管理", host)
        self.host = host
        self.buttons = {}
        self.setObjectName("workspaceToolbar")
        self.setFloatable(False)
        self.setMovable(False)
        self.home_button = icon_button("返回首页", "home", host.show_home)
        self.home_button.setObjectName("homeControl")
        self.home_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.addWidget(self.home_button)
        self.addWidget(QLabel("窗口管理"))
        ribbon = QScrollArea()
        ribbon.setObjectName("windowRibbon")
        ribbon.setMinimumWidth(80)
        ribbon.setFixedHeight(44)
        ribbon.setWidgetResizable(True)
        ribbon.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        ribbon.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        content = QWidget()
        content.setObjectName("windowRibbonContent")
        self.tools = QHBoxLayout(content)
        self.tools.setSpacing(7)
        self.tools.setContentsMargins(4, 1, 4, 1)
        self.tools.addStretch(1)
        ribbon.setWidget(content)
        self.addWidget(ribbon)
        self.build_theme_menu()
        arrange = icon_button("自动排版", "arrange", host.auto_arrange)
        arrange.setObjectName("arrangeWindows")
        arrange.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        arrange.setText("自动排版")
        self.addWidget(arrange)
        self.arrange_button = arrange

    def build_theme_menu(self):
        self.theme_button = QToolButton()
        self.theme_button.setObjectName("themeControl")
        self.theme_button.setText("设置")
        self.theme_button.setIcon(window_icon("settings"))
        self.theme_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.theme_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.theme_button)
        themes = menu.addMenu("主题")
        group = QActionGroup(themes)
        self.theme_actions = {}
        for name in THEMES:
            action = themes.addAction(theme_swatch(name),name)
            action.triggered.connect(lambda checked=False, theme=name:self.host.set_theme(theme))
            action.setCheckable(True)
            group.addAction(action)
            self.theme_actions[name] = action
        fonts = menu.addMenu("字体")
        sizes = QActionGroup(fonts)
        self.font_actions = {}
        for size in FONT_SIZES:
            action = fonts.addAction(f"{size} px" + ("（默认）" if size == DEFAULT_FONT_SIZE else ""))
            action.setCheckable(True)
            action.triggered.connect(lambda _, value=size: self.host.set_font_size(value))
            sizes.addAction(action)
            self.font_actions[size] = action
        menu.addAction("图表色", self.host.choose_chart_appearance)
        self.theme_button.setMenu(menu)
        self.addWidget(self.theme_button)

    def refresh_theme(self):
        self.home_button.setIcon(window_icon("home"))
        self.theme_button.setIcon(window_icon("settings"))
        self.theme_button.setToolTip(f"{self.host.theme_name} · 字体 {self.host.font_size} px")
        self.theme_actions[self.host.theme_name].setChecked(True)
        self.font_actions[self.host.font_size].setChecked(True)
        self.arrange_button.setIcon(window_icon("arrange"))
        self.refresh()

    def refresh(self):
        for key in list(self.buttons):
            if key not in self.host.panels:
                button = self.buttons.pop(key)
                self.tools.removeWidget(button)
                button.hide()
                button.deleteLater()
        for key, dock in self.host.panels.items():
            button = self.buttons.get(key)
            if button is None:
                button = QToolButton()
                button.setObjectName("managedWindow")
                button.setIconSize(QSize(18, 18))
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                menu = QMenu(button)
                button.setMenu(menu)
                menu.aboutToShow.connect(lambda k=key: self.prepare_menu(k))
                self.tools.insertWidget(self.tools.count()-1, button)
                self.buttons[key] = button
            status = "fullscreen" if self.host.fullscreen_dock is dock else dock.presentation
            title = dock.windowTitle()
            button.setText(button.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, 235).replace("&", "&&"))
            button.setIcon(window_icon("minimized" if status == "background" else status))
            button.setToolTip(f"{title}\n{self.STATE_NAMES[status]}")
            button.setAccessibleName(f"{title}，{self.STATE_NAMES[status]}")
            dock.update_fullscreen_button(status=="fullscreen")

    def prepare_menu(self, key):
        dock = self.host.panels.get(key)
        if dock is None:
            return
        menu = self.buttons[key].menu()
        menu.clear()
        if dock.base or dock.presentation in {"minimized", "background"}:
            menu.addAction(window_icon("visible"), "显示", lambda: self.host.focus_panel(dock))
        else:
            menu.addAction(window_icon("minimized"), "最小化", lambda: self.host.minimize_panel(dock))
        close = menu.addAction(window_icon("close"), "关闭", dock.close)
        close.setEnabled(dock.presentation != "hidden")
