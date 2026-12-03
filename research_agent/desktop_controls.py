"""Shared desktop controls for deliberate selection and readable type labels."""
from functools import lru_cache
import unicodedata

from PySide6.QtCore import QEvent, QItemSelectionModel, QLineF, QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QAbstractItemView, QComboBox, QHBoxLayout, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QPushButton, QSizePolicy, QStackedWidget, QStyle, QStyledItemDelegate,
    QStyleOptionButton, QStyleOptionViewItem, QStylePainter, QTabBar, QVBoxLayout, QWidget, QWidgetAction)


class ChoiceBox(QComboBox):
    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class VariableChoice(QPushButton):
    """A dropdown for roles whose analysis parameters are lists of variable names."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("variableChoice")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(120)
        self.single = False
        self.required = False
        self.options = []
        self.values = []
        self.popup = QMenu(self)
        self.list = QListWidget(self.popup)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.itemClicked.connect(self.choose)
        self.list.installEventFilter(self)
        action = QWidgetAction(self.popup)
        action.setDefaultWidget(self.list)
        self.popup.addAction(action)
        self.popup.aboutToShow.connect(self.prepare_popup)
        self.setMenu(self.popup)
        self.update_caption()

    def set_mode(self, *, single, required):
        self.single, self.required = single, required
        self.set_selected(self.values)

    def set_options(self, options):
        self.options = options
        # The caller refreshes dependent controls once after replacing the available fields.
        self.set_selected(self.values, emit=False)

    def selected(self):
        return self.values.copy()

    def set_selected(self, names, *, emit=True):
        wanted = set(names)
        values = [name for name, _, _ in self.options if name in wanted]
        if self.single:
            values = values[:1]
        if self.values != values:
            self.values = values
            if emit:
                self.changed.emit()
        self.update_caption()

    def update_caption(self):
        caption = "、".join(self.values) if self.values else ("（请选择）" if self.required else "（不选择）")
        self.setToolTip(caption)
        self.setAccessibleDescription(caption)
        metrics = self.fontMetrics()
        width = max(25, self.width() - 34)
        icons = {name: icon for name, icon, _ in self.options}
        self.caption_lines = [[]]
        used = 0
        self.caption_icon_size = max(16, metrics.height() - 2)
        icon_width = self.caption_icon_size + 4
        for name in self.values:
            label = metrics.elidedText(name, Qt.TextElideMode.ElideRight, max(1, width - icon_width))
            space = icon_width + metrics.horizontalAdvance(label) + 9
            if used and used + space - 9 > width:
                self.caption_lines.append([])
                used = 0
            self.caption_lines[-1].append((icons[name], label))
            used += space
        self.setMinimumHeight(metrics.lineSpacing() * len(self.caption_lines) + 14)
        self.setText(caption.replace("&", "&&"))
        self.update()

    def paintEvent(self, event):
        if not self.values:
            return super().paintEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
        painter.setPen(self.palette().color(QPalette.ColorRole.ButtonText))
        metrics = self.fontMetrics()
        size = self.caption_icon_size
        top = (self.height() - metrics.lineSpacing() * len(self.caption_lines)) // 2
        for row in self.caption_lines:
            left = 8
            for icon, label in row:
                icon.paint(painter, left, top + (metrics.lineSpacing() - size) // 2, size, size)
                left += size + 4
                painter.drawText(left, top + metrics.ascent(), label)
                left += metrics.horizontalAdvance(label) + 9
            top += metrics.lineSpacing()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_caption()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, "values"):
            self.update_caption()

    def prepare_popup(self):
        self.list.clear()
        if self.single or not self.options:
            placeholder = "（请选择）" if self.required else "（不选择）"
            item = QListWidgetItem(placeholder if self.options else "没有可选变量", self.list)
            if not self.options:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
        for name, icon, tooltip in self.options:
            item = QListWidgetItem(icon, name, self.list)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setToolTip(tooltip)
            if not self.single:
                item.setCheckState(Qt.CheckState.Checked if name in self.values else Qt.CheckState.Unchecked)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            elif name in self.values:
                self.list.setCurrentItem(item)
        if not self.list.currentItem() and self.list.count():
            self.list.setCurrentRow(0)
        self.popup.setMinimumWidth(self.width())
        row_height = max(24, self.list.sizeHintForRow(0))
        self.list.setFixedHeight(min(self.list.count(), 8) * row_height + 4)

    def choose(self, item):
        name = item.data(Qt.ItemDataRole.UserRole)
        if self.single:
            self.set_selected([name] if name is not None else [])
            self.popup.hide()
        elif name is not None:
            values = set(self.values)
            checking = name not in values
            (values.add if checking else values.remove)(name)
            item.setCheckState(Qt.CheckState.Checked if checking else Qt.CheckState.Unchecked)
            self.set_selected(values)

    def eventFilter(self, source, event):
        if source is self.list and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.list.currentItem():
                self.choose(self.list.currentItem())
                return True
        return super().eventFilter(source, event)


class ProcessingMenu(QMenu):
    def __init__(self, parent, model_panel, local_action, model_action, *, verb="处理", match_width=False):
        super().__init__(parent)
        self.model_panel = model_panel
        self.local_action = local_action
        self.model_action = model_action
        self.verb = verb
        self.setToolTipsVisible(True)
        self.aboutToShow.connect(self.refresh_choices)
        if match_width:
            self.aboutToShow.connect(lambda: self.setFixedWidth(parent.width()))
        self.refresh_choices()

    def refresh_choices(self):
        self.clear()
        self.addAction(f"本机{self.verb}", self.local_action)
        self.addSeparator()
        profiles = self.model_panel.available_models()
        if not profiles:
            self.addAction("请在「模型配置」添加模型").setEnabled(False)
            return
        for name, config in profiles:
            action = self.addAction(f"{name}{self.verb}".replace("&", "&&"),
                                    lambda _checked=False, identifier=config.profile_id: self.run_model(identifier))
            action.setToolTip(f"{config.provider} · {config.model}")

    def run_model(self, identifier):
        config = self.model_panel.saved_provider(identifier)
        if config is not None:
            self.model_action(config)


def update_step_button(button, *, active, available):
    button.setEnabled(available)
    name = "stepActive" if active else "stepAvailable" if available else "stepPending"
    button.setObjectName(name)
    button.style().unpolish(button)
    button.style().polish(button)


class FilteredTabs(QWidget):
    """Place filters immediately after the tab bar and let the page use the full width."""
    currentChanged = Signal(int)

    def __init__(self, filters):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        toolbar = QHBoxLayout()
        self.bar = QTabBar()
        self.bar.setExpanding(False)
        toolbar.addWidget(self.bar)
        toolbar.addWidget(filters, 1)
        toolbar.addStretch(3)
        layout.addLayout(toolbar)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.bar.currentChanged.connect(self.pages.setCurrentIndex)
        self.pages.currentChanged.connect(self.currentChanged)

    def addTab(self, page, title):
        self.pages.addWidget(page)
        return self.bar.addTab(title)

    def currentIndex(self):
        return self.bar.currentIndex()

    def setCurrentIndex(self, index):
        self.bar.setCurrentIndex(index)


class CenteredCheckDelegate(QStyledItemDelegate):
    def indicator_rect(self, option):
        style = option.widget.style()
        width = style.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth, option, option.widget)
        height = style.pixelMetric(QStyle.PixelMetric.PM_IndicatorHeight, option, option.widget)
        return QStyle.alignedRect(option.direction, Qt.AlignmentFlag.AlignCenter, QSize(width, height), option.rect)

    def paint(self, painter, option, index):
        state = index.data(Qt.ItemDataRole.CheckStateRole)
        if state is None:
            return super().paint(painter, option, index)
        style = option.widget.style()
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        cell.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        cell.state &= ~QStyle.StateFlag.State_HasFocus
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, cell, painter, option.widget)
        cell.rect = self.indicator_rect(option)
        cell.state &= ~(QStyle.StateFlag.State_On | QStyle.StateFlag.State_Off | QStyle.StateFlag.State_NoChange)
        if not index.flags() & Qt.ItemFlag.ItemIsUserCheckable:
            cell.state &= ~QStyle.StateFlag.State_Enabled
        cell.state |= QStyle.StateFlag.State_On if Qt.CheckState(state) == Qt.CheckState.Checked else QStyle.StateFlag.State_Off
        style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck, cell, painter, option.widget)

    def editorEvent(self, event, model, option, index):
        mouse_events = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick)
        state = index.data(Qt.ItemDataRole.CheckStateRole)
        if state is not None and not index.flags() & Qt.ItemFlag.ItemIsUserCheckable:
            return False
        if event.type() not in mouse_events or state is None:
            return super().editorEvent(event, model, option, index)
        if event.button() != Qt.MouseButton.LeftButton or not self.indicator_rect(option).contains(event.position().toPoint()):
            return False
        if event.type() == QEvent.Type.MouseButtonRelease:
            next_state = Qt.CheckState.Unchecked if Qt.CheckState(state) == Qt.CheckState.Checked else Qt.CheckState.Checked
            return model.setData(index, next_state, Qt.ItemDataRole.CheckStateRole)
        return True


class VariableFilters(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        from .variable_info import TYPE_LABELS

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索原变量或分析变量名")
        self.search.setAccessibleName("搜索变量名")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(190)
        self.search.setMaximumWidth(320)
        layout.addWidget(self.search, 1)
        self.types = ChoiceBox()
        self.types.setAccessibleName("按变量类型筛选")
        self.types.addItem("全部类型", None)
        for key, label in TYPE_LABELS.items():
            self.types.addItem(type_icon("type", key), label, key)
        layout.addWidget(self.types)
        self.search.textChanged.connect(lambda _: self.changed.emit())
        self.types.currentIndexChanged.connect(lambda _: self.changed.emit())

    def matches(self, name, original, variable_type):
        chosen = self.types.currentData()
        if chosen and chosen != variable_type:
            return False
        query = unicodedata.normalize("NFKC", self.search.text()).strip().casefold()
        return not query or any(query in unicodedata.normalize("NFKC", str(value)).casefold()
                                for value in (name, original))


class LinkedVariables:
    """Keep the same field selected across grids with different field axes."""
    def __init__(self):
        self.key = None
        self._axes = {}
        self._applying = False

    def bind(self, view, keys, *, columns=False):
        if view not in self._axes:
            behavior = QAbstractItemView.SelectionBehavior.SelectColumns if columns else QAbstractItemView.SelectionBehavior.SelectRows
            view.setSelectionBehavior(behavior)
            view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            if columns:
                header = view.horizontalHeader()
                header.setSectionsClickable(True)
                header.sectionClicked.connect(lambda i: self._record(view, i))
        self._axes[view] = (list(keys), columns)
        view.selectionModel().currentChanged.connect(
            lambda index, _previous: self._record(view,index.column() if columns else index.row()))

    def _record(self, view, position):
        keys, columns = self._axes[view]
        hidden = view.isColumnHidden if columns else view.isRowHidden
        if not self._applying and 0<=position<len(keys) and not hidden(position):
            self.key=keys[position]

    def restore(self, view):
        if view not in self._axes:
            return
        keys, columns = self._axes[view]
        hidden = view.isColumnHidden if columns else view.isRowHidden
        index = QModelIndex()
        if self.key is not None and self.key in keys and not hidden(position:=keys.index(self.key)):
            index = view.model().index(0,position) if columns else view.model().index(position,0)
        self._applying=True
        try:
            flag = QItemSelectionModel.SelectionFlag
            axis = flag.Columns if columns else flag.Rows
            if not index.isValid():
                view.clearSelection()
            view.selectionModel().setCurrentIndex(index,flag.ClearAndSelect | axis)
            if index.isValid():
                view.scrollTo(index)
        finally:
            self._applying=False

    def filter(self, view, matches):
        _, columns = self._axes[view]
        hide = view.setColumnHidden if columns else view.setRowHidden
        self._applying=True
        try:
            for position,visible in enumerate(matches):
                hide(position,not visible)
        finally:
            self._applying=False


TYPE_MARKS = {
    "type": {
        "numeric": ("#", "#3b6186"), "duration": ("s", "#895b30"),
        "nominal": ("::", "#6d5381"), "ordinal": ("↑", "#926832"),
        "binary": ("01", "#286c64"), "multiple": ("+", "#4e682f"),
        "text": ("Aa", "#83475b"), "datetime": ("DT", "#496c90"),
        "identifier": ("ID", "#585e6b"), "review": ("?", "#835b55"),
    },
}


@lru_cache(maxsize=None)
def type_icon(group, value):
    mark, color = TYPE_MARKS[group][value]
    pixmap = QPixmap(36, 36)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawRoundedRect(QRectF(0.5, 0.5, 17, 17), 4, 4)
    painter.setPen(QColor("#ffffff"))
    font = QFont("Segoe UI")
    font.setPixelSize(10 if len(mark) > 1 else 12)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(QRectF(0, 0, 18, 18), Qt.AlignmentFlag.AlignCenter, mark)
    painter.end()
    return QIcon(pixmap)


def type_choice(group, choices, value):
    box = ChoiceBox()
    box.setObjectName("typeChoice")
    box.setIconSize(QSize(16, 16))
    for key, label in choices.items():
        box.addItem(type_icon(group, key), label, key)
    if group=="type":
        from .variable_info import VARIABLE_TYPES
        for index,key in enumerate(choices):
            box.setItemData(index,VARIABLE_TYPES[key][3],Qt.ItemDataRole.ToolTipRole)
    box.setCurrentIndex(box.findData(value))
    return box


def window_icon(kind):
    dark=QApplication.palette().color(QPalette.ColorRole.Window).lightness()<100
    return _window_icon(kind,dark)


@lru_cache(maxsize=None)
def _window_icon(kind, dark):
    pixmap = QPixmap(36, 36)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    colors=({"visible":"#a9ddc3", "minimized":"#ffd39a", "hidden":"#a9bdd6", "close":"#ffb8a7"}
            if dark else {"visible":"#4e6d56", "minimized":"#89704a", "hidden":"#766d62", "close":"#805448"})
    color=colors.get(kind,"#cee5ff" if dark else "#65553f")
    pen=QPen(QColor(color))
    pen.setWidthF(1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    if kind == "visible":
        painter.drawRoundedRect(QRectF(3,4,12,10),2,2)
        painter.drawLine(QLineF(4,7,14,7))
    elif kind == "home":
        painter.drawPolyline([QPointF(x,y) for x,y in ((2,8),(9,2.5),(16,8))])
        painter.drawPolyline([QPointF(x,y) for x,y in ((4,7),(4,15),(7.5,15),(7.5,11),
                                                       (10.5,11),(10.5,15),(14,15),(14,7))])
    elif kind == "models":
        painter.drawEllipse(QRectF(7,2,4,4))
        painter.drawEllipse(QRectF(2,11,4,4))
        painter.drawEllipse(QRectF(12,11,4,4))
        painter.drawLines([QLineF(8,6,5,11),QLineF(10,6,13,11),QLineF(6,13,12,13)])
    elif kind == "datasets":
        painter.drawEllipse(QRectF(3,3,12,4))
        painter.drawLines([QLineF(3,5,3,13),QLineF(15,5,15,13)])
        for y in (7,11):
            painter.drawArc(QRectF(3,y,12,4),0,-180*16)
    elif kind == "lessons":
        painter.drawLines([QLineF(3,3,3,15),QLineF(3,15,16,15),QLineF(6,12,9,8),
                           QLineF(9,8,12,10),QLineF(12,10,16,4)])
    elif kind == "guide":
        painter.drawRoundedRect(QRectF(4,2,10,14),1.6,1.6)
        for x,y in ((11,6),(11,9),(9,12)):
            painter.drawLine(QLineF(7,y,x,y))
    elif kind == "forward":
        painter.drawLines([QLineF(3,9,14,9),QLineF(10,5,14,9),QLineF(14,9,10,13)])
    elif kind == "minimized":
        painter.drawLine(QLineF(4,12,14,12))
    elif kind == "hidden":
        painter.drawEllipse(QRectF(4,4,10,10))
        painter.drawLine(QLineF(5,13,13,5))
    elif kind == "close":
        painter.drawLines([QLineF(5,5,13,13),QLineF(13,5,5,13)])
    elif kind == "rename":
        painter.drawLines([QLineF(5,13,6,9), QLineF(6,9,12,3), QLineF(12,3,15,6),
                           QLineF(15,6,9,12), QLineF(9,12,5,13), QLineF(11,4,14,7)])
    elif kind == "arrange":
        for x in (3,10):
            for y in (3,10):painter.drawRoundedRect(QRectF(x,y,5,5),.7,.7)
    elif kind == "settings":
        painter.drawLines([QLineF(3,5,15,5), QLineF(3,9,15,9), QLineF(3,13,15,13),
                           QLineF(7,3,7,7), QLineF(11,7,11,11), QLineF(6,11,6,15)])
    elif kind == "theme":
        painter.drawEllipse(QRectF(3,3,12,12))
        painter.setBrush(QColor(color))
        painter.drawPie(QRectF(3,3,12,12), 90*16, 180*16)
    elif kind in {"fullscreen","restore"}:
        for sx in (1,-1):
            for sy in (1,-1):
                d=6 if kind=="fullscreen" else 2
                e=2 if kind=="fullscreen" else 6
                x,y=9+sx*d,9+sy*d
                painter.drawLines([QLineF(x,y,9+sx*e,y),QLineF(x,y,x,9+sy*e)])
    painter.end()
    return QIcon(pixmap)
