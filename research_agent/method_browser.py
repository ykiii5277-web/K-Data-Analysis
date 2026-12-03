"""Search and browse the executable analysis catalog."""
from PySide6.QtCore import Qt, Signal, QEvent
from PySide6.QtWidgets import (QGroupBox, QLineEdit, QLabel, QStyle, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from .catalog import CATEGORIES, METHODS, method_path


class MethodBrowser(QGroupBox):
    method_selected = Signal(str)
    unavailable = Signal(str)

    def __init__(self):
        super().__init__("选择方法")
        self.setMinimumWidth(176)
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索全部方法")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setObjectName("methodBrowser")
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setIndentation(14)
        layout.addWidget(self.tree, 1)
        self.empty = QLabel("没有匹配的方法")
        self.empty.setObjectName("muted")
        self.empty.hide()
        layout.addWidget(self.empty)
        icons = ("SP_FileDialogDetailedView", "SP_FileDialogContentsView", "SP_DesktopIcon", "SP_FileDialogListView",
                 "SP_DialogApplyButton", "SP_DialogYesButton", "SP_DriveHDIcon", "SP_ComputerIcon",
                 "SP_FileDialogListView", "SP_BrowserReload", "SP_DriveNetIcon", "SP_DialogHelpButton",
                 "SP_DirIcon", "SP_DirOpenIcon", "SP_DialogApplyButton")
        self.categories = {}
        self.methods = {}
        for name, icon in zip(CATEGORIES, icons, strict=True):
            node = QTreeWidgetItem(self.tree, [name])
            node.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = node.font(0)
            font.setBold(True)
            node.setFont(0, font)
            node.setIcon(0, self.style().standardIcon(getattr(QStyle.StandardPixmap, icon)))
            self.categories[name] = node
        for key, method in METHODS.items():
            node = QTreeWidgetItem(self.categories[method.category], [method.label])
            node.setData(0, Qt.ItemDataRole.UserRole, key)
            self.methods[key] = node
        self.blocked = {}
        self.tree.viewport().installEventFilter(self)
        self.expanded_categories = set()
        self.search.textChanged.connect(self.filter)
        self.tree.itemClicked.connect(self.choose_category)
        self.tree.currentItemChanged.connect(self.choose_method)
        self.tree.itemExpanded.connect(lambda item: self.remember_expansion(item, True))
        self.tree.itemCollapsed.connect(lambda item: self.remember_expansion(item, False))

    def set_sample_type(self, design):
        from .manual_parameters import required_sample_type
        names = {"independent":"独立样本", "paired":"配对/重复测量", "unknown":"尚未确认"}
        self.blocked.clear()
        for key, node in self.methods.items():
            required = required_sample_type(key)
            if required != "unknown" and required != design:
                self.blocked[key] = f"「{METHODS[key].label}」需要{names[required]}。当前数据集样本类型为{names.get(design,'尚未确认')}。可在数据集编辑的预览保存页修改。"
            node.setDisabled(key in self.blocked)
            node.setToolTip(0,self.blocked.get(key,""))

    def eventFilter(self, watched, event):
        if watched is self.tree.viewport() and event.type() in (QEvent.Type.MouseButtonPress,QEvent.Type.MouseButtonRelease):
            item=self.tree.itemAt(event.position().toPoint())
            key=item.data(0,Qt.ItemDataRole.UserRole) if item else None
            if key in self.blocked:
                if event.type()==QEvent.Type.MouseButtonRelease:
                    self.unavailable.emit(self.blocked[key])
                return True
        return super().eventFilter(watched,event)

    def remember_expansion(self, item, expanded):
        if self.search.text().strip():
            return
        (self.expanded_categories.add if expanded else self.expanded_categories.discard)(item.text(0))

    def choose_category(self, item, _column):
        if item.parent() is None:
            item.setExpanded(not item.isExpanded())

    def choose_method(self, item, _previous):
        if item and (key := item.data(0, Qt.ItemDataRole.UserRole)):
            self.method_selected.emit(key)

    def select(self, key):
        node = self.methods[key]
        if node.isHidden():
            self.search.clear()
        node.parent().setExpanded(True)
        self.tree.setCurrentItem(node)
        self.tree.scrollToItem(node)

    def filter(self, text):
        query = text.strip().casefold()
        matches = set()
        for key, method in METHODS.items():
            visible = not query or query in f"{method.label} {key} {method_path(key)}".casefold()
            self.methods[key].setHidden(not visible)
            if visible:
                matches.add(method.category)
        for name, category in self.categories.items():
            category.setHidden(name not in matches)
            category.setExpanded(name in matches if query else name in self.expanded_categories)
        self.empty.setVisible(not matches)
