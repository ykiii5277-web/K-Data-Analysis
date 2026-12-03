"""Native plots and evidence panels for the exploratory dashboard."""

from math import isfinite
from html import escape

from PySide6.QtCore import QEvent, QLineF, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QActionGroup, QColor, QPainter, QPalette, QPen, QPolygonF, QTextBlockFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton, QSplitter,
    QSizePolicy, QTableWidget, QTableWidgetItem, QTextBrowser, QTextEdit, QVBoxLayout, QWidget,
)

from .desktop_controls import CenteredCheckDelegate, ChoiceBox
from .exploration import ChartData
from .themes import DEFAULT_THEME, THEMES


class EvidenceReport(QTextBrowser):
    evidence_selected = Signal(str)
    evidence_activated = Signal(str)

    def __init__(self):
        super().__init__()
        self.evidence_blocks = {}
        self.block_ids = {}
        self.selected_evidence = None

    def set_entries(self, groups, footer=()):
        scroll = self.verticalScrollBar().value()
        self.clear()
        self.evidence_blocks.clear()
        self.block_ids.clear()
        cursor = self.textCursor()
        for heading, facts in groups:
            if heading:
                block_format = QTextBlockFormat()
                block_format.setTopMargin(8)
                block_format.setBottomMargin(5)
                if cursor.position() == 0:
                    cursor.setBlockFormat(block_format)
                else:
                    cursor.insertBlock(block_format)
                cursor.insertHtml(f"<b>{escape(heading)}</b>")
            for fact in facts:
                block_format = QTextBlockFormat()
                block_format.setBottomMargin(6)
                cursor.insertBlock(block_format)
                identifier = fact["id"]
                self.evidence_blocks[identifier] = cursor.position()
                self.block_ids[cursor.blockNumber()] = identifier
                status = f"（{escape(fact['review_status'])}）" if fact.get("review_status") else ""
                label = identifier[1:] if identifier.startswith("E") else identifier
                cursor.insertHtml(f"<b>{escape(label)}</b>　{escape(fact['text'])}{status}")
        for paragraph in footer:
            cursor.insertBlock()
            cursor.insertText(paragraph)
        self.highlight(self.selected_evidence)
        self.verticalScrollBar().setValue(scroll)

    def highlight(self, identifier, *, reveal=False):
        self.selected_evidence = identifier
        selections = []
        if identifier in self.evidence_blocks:
            cursor = self.textCursor()
            cursor.setPosition(self.evidence_blocks[identifier])
            if reveal:
                self.setTextCursor(cursor)
                self.ensureCursorVisible()
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
            selection.format.setBackground(self.palette().highlight())
            selection.format.setForeground(self.palette().highlightedText())
            selections.append(selection)
        self.setExtraSelections(selections)

    def evidence_at(self, position):
        cursor = self.cursorForPosition(position)
        block = cursor.block()
        bounds = self.document().documentLayout().blockBoundingRect(block)
        y = position.y() + self.verticalScrollBar().value()
        if bounds.top() <= y <= bounds.bottom():
            return self.block_ids.get(block.blockNumber())

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            identifier = self.evidence_at(event.position().toPoint())
            if identifier:
                self.evidence_selected.emit(identifier)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            identifier = self.evidence_at(event.position().toPoint())
            if identifier:
                self.evidence_activated.emit(identifier)
                return
        super().mouseDoubleClickEvent(event)


class TemporaryStationEmpty(QLabel):
    def __init__(self):
        super().__init__("临时站为空")
        self.setObjectName("temporaryEmpty")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pixels = 0

    def resizeEvent(self, event):
        super().resizeEvent(event)
        pixels = max(16, min(58, self.width() // 8, self.height() // 3))
        if pixels != self._pixels:
            self._pixels = pixels
            self.setStyleSheet(f"font-size:{pixels}px")


class ExplorationAuditView(QWidget):
    def __init__(self, resolve, edit, locate):
        super().__init__()
        self.cases = {}
        layout = QHBoxLayout(self)
        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        menus = QHBoxLayout()
        batch = QPushButton("批量处理")
        batch_menu = QMenu(batch)
        batch_menu.setToolTipsVisible(True)
        batch.setMenu(batch_menu)
        self.toggle_checks = batch_menu.addAction("全选", self.toggle_visible_checks)
        self.batch_actions = {}
        for label, decision in (("保留本机", "保留本机结果"), ("采用复算", "采用复算结果"), ("撤下", "撤下此依据")):
            action = batch_menu.addAction(label)
            action.triggered.connect(lambda _, kind=decision: resolve(self.checked_identifiers(), kind))
            self.batch_actions[decision] = action
        batch.setToolTip("批量处理当前筛选中的已勾选依据")
        menus.addWidget(batch, 1)
        filter_button = QPushButton("结果筛选")
        filter_menu = QMenu(filter_button)
        filter_button.setMenu(filter_menu)
        self.result_filters = QActionGroup(filter_menu)
        self.result_filters.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for label in ("结果相异", "未复算"):
            action = filter_menu.addAction(label)
            action.setCheckable(True)
            self.result_filters.addAction(action)
        self.result_filters.triggered.connect(lambda _: self.filter_cases())
        filter_button.setToolTip("比较本机原结果与独立复算结果。再次点击已选结果可取消筛选。")
        menus.addWidget(filter_button, 1)
        self.summary_plot = ExplorationPlot(compact=True)
        self.summary_plot.setMinimumSize(172, 98)
        self.summary_plot.setFixedHeight(98)
        self.summary_plot.setToolTip("统计结果相异和未核算的依据数量")
        side.addWidget(self.summary_plot)
        side.addLayout(menus)
        self.selection_summary = QLabel()
        self.selection_summary.setObjectName("muted")
        self.selection_summary.setWordWrap(True)
        side.addWidget(self.selection_summary)
        self.case_table = QTableWidget(0, 2)
        self.case_table.setAccessibleName("复核依据")
        self.case_table.setHorizontalHeaderLabels(["选中", "依据"])
        self.case_table.verticalHeader().hide()
        self.case_table.verticalHeader().setDefaultSectionSize(44)
        self.case_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.case_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.case_table.setColumnWidth(0, 50)
        self.case_table.setItemDelegateForColumn(0, CenteredCheckDelegate(self.case_table))
        self.case_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.case_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.case_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.case_table.setAlternatingRowColors(True)
        self.case_table.setWordWrap(False)
        self.case_table.currentCellChanged.connect(self.show_case)
        self.case_table.itemChanged.connect(self.update_batch_actions)
        side.addWidget(self.case_table, 1)
        layout.addWidget(sidebar, 1)

        details = QWidget()
        detail_layout = QVBoxLayout(details)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.local_report, self.model_report = QTextBrowser(), QTextBrowser()
        split.addWidget(self.local_report)
        split.addWidget(self.model_report)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        detail_layout.addWidget(split, 1)
        actions = QHBoxLayout()
        self.edit = QPushButton("编辑模型判断")
        self.edit.clicked.connect(lambda: edit(self.current_identifier()))
        actions.addWidget(self.edit)
        self.locate = QPushButton("依据定位")
        self.locate.clicked.connect(lambda: locate(self.current_identifier()))
        actions.addWidget(self.locate)
        actions.addStretch()
        self.choices = {}
        for label in ("保留本机结果", "采用复算结果", "撤下此依据"):
            control = QPushButton(label)
            control.clicked.connect(lambda _, action=label: resolve([self.current_identifier()], action))
            actions.addWidget(control)
            self.choices[label] = control
        detail_layout.addLayout(actions)
        layout.addWidget(details, 3)
        self.set_cases({})

    def identifier_at(self, row):
        if item := self.case_table.item(row, 1):
            return item.data(Qt.ItemDataRole.UserRole)

    def current_identifier(self):
        return self.identifier_at(self.case_table.currentRow())

    def visible_rows(self):
        return [row for row in range(self.case_table.rowCount()) if not self.case_table.isRowHidden(row)]

    def checked_identifiers(self, *, visible_only=True):
        rows = self.visible_rows() if visible_only else range(self.case_table.rowCount())
        return [self.identifier_at(row) for row in rows
                if self.case_table.item(row, 0).checkState() == Qt.CheckState.Checked]

    def clear_checks(self, identifiers):
        with QSignalBlocker(self.case_table):
            for row in range(self.case_table.rowCount()):
                if self.identifier_at(row) in identifiers:
                    self.case_table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
        self.update_batch_actions()

    def checkable_rows(self):
        return [row for row in self.visible_rows()
                if self.case_table.item(row, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable]

    def toggle_visible_checks(self):
        rows = self.checkable_rows()
        state = Qt.CheckState.Unchecked if len(self.checked_identifiers()) == len(rows) else Qt.CheckState.Checked
        with QSignalBlocker(self.case_table):
            for row in rows:
                self.case_table.item(row, 0).setCheckState(state)
        self.update_batch_actions()

    def update_batch_actions(self):
        selected = self.checked_identifiers()
        available = self.checkable_rows()
        self.toggle_checks.setEnabled(bool(available))
        self.toggle_checks.setText("全不选" if available and len(selected) == len(available) else "全选")
        for decision, action in self.batch_actions.items():
            eligible = sum(self.cases[identifier].can_resolve(decision) for identifier in selected)
            action.setEnabled(eligible > 0)
            action.setToolTip(f"可处理 {eligible} 项，已勾选 {len(selected)} 项")
        active = self.result_filters.checkedAction()
        caption = active.text() if active else "全部依据"
        self.selection_summary.setText(f"{caption} · {len(self.visible_rows())} 项 · 已勾选 {len(selected)} 项"
                                       if self.cases else "暂无需要人工复核的依据。")

    def set_cases(self, cases, *, reset=False):
        selected = None if reset else self.current_identifier()
        checked = set() if reset else set(self.checked_identifiers(visible_only=False))
        if reset and (action := self.result_filters.checkedAction()):
            action.setChecked(False)
        self.cases = cases
        with QSignalBlocker(self.case_table):
            self.case_table.setRowCount(0)
            self.case_table.setRowCount(len(cases))
            for row, (key, case) in enumerate(cases.items()):
                subject = "、".join(case.fact["fields"]) or "数据质量"
                caption = f"{key} · {subject}\n{case.result_status} · {case.title}"
                item = QTableWidgetItem(caption)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setToolTip(caption)
                check = QTableWidgetItem()
                enabled = case.decision != "撤下此依据"
                flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
                check.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable if enabled else flags)
                check.setCheckState(Qt.CheckState.Checked if enabled and key in checked else Qt.CheckState.Unchecked)
                self.case_table.setItem(row, 0, check)
                self.case_table.setItem(row, 1, item)
        labels = ("结果相异", "未核算")
        counts = tuple(sum(case.result_status == result for case in cases.values())
                       for result in ("结果相异", "未复算"))
        self.summary_plot.set_chart(ChartData("复核结果对照", "bar", "", "依据数", x=labels, y=counts))
        self.filter_cases(selected)

    def filter_cases(self, selected=None):
        selected = selected or self.current_identifier()
        active = self.result_filters.checkedAction()
        visible = []
        with QSignalBlocker(self.case_table):
            for row in range(self.case_table.rowCount()):
                case = self.cases[self.identifier_at(row)]
                matches = active is None or case.result_status == active.text()
                self.case_table.setRowHidden(row, not matches)
                if matches:
                    visible.append(row)
            row = next((row for row in visible if self.identifier_at(row) == selected), visible[0] if visible else -1)
            if row >= 0:
                self.case_table.setCurrentCell(row, 1)
            else:
                self.case_table.clearSelection()
                self.case_table.setCurrentItem(None)
        self.show_case()
        self.update_batch_actions()

    def show_case(self):
        case = self.cases.get(self.current_identifier())
        self.edit.setEnabled(bool(case and case.issue and case.decision != "撤下此依据"))
        self.locate.setEnabled(bool(case))
        for label, button in self.choices.items():
            if label == "采用复算结果":
                button.setToolTip("" if case and case.check else "此项需要人工核对统计口径")
            button.setEnabled(bool(case and case.can_resolve(label)))
        if not case:
            self.local_report.clear()
            self.model_report.clear()
            return
        fact, issue, check = case.fact, case.issue, case.check
        adopted = (f"<p><b>当前采用</b> {escape(check.replacement['text'])}</p>"
                   if case.decision == "采用复算结果" else "")
        self.local_report.setHtml(
            f"<h3>本机结果 · {escape(case.title)}</h3>"
            f"<p><b>原结果</b> {escape(fact['text'])}</p>"
            f"<p><b>原统计口径</b> {escape(fact['method'])}</p>{adopted}")
        report = ["<h3>模型结果 · 复核判断</h3>"]
        if issue:
            reason = case.edited_rationale or issue.rationale
            author = "用户修订的判断依据" if case.edited_rationale else "判断依据"
            report.extend((f"<p><b>问题</b> {escape(issue.concern)}</p>",
                           f"<p><b>{author}</b> {escape(reason).replace(chr(10), '<br>')}</p>",
                           f"<p><b>核对方式</b> {escape(issue.check)}</p>"))
        else:
            report.append("<p>此项由本机独立复算发现差异。</p>")
        if check:
            result = "与原结果有差异" if check.differs else "与原结果一致"
            report.append(f"<h3>独立复算 · {result}</h3>"
                          f"<p>{escape(check.replacement['text'])}</p><p>{escape(check.method)}</p>")
            if check.differences:
                details = "".join(f"<li>{escape(item)}</li>" for item in check.differences)
                report.append(f"<ul>{details}</ul>")
        else:
            report.append("<p>需要结合数据和研究设计人工核对这项判断。</p>")
        self.model_report.setHtml("".join(report))


def relative_position(value, low, high):
    if low == high:
        return 0.5
    span = high - low
    if isfinite(span):
        return (value - low) / span
    scale = max(abs(low), abs(high))
    return (value / scale - low / scale) / (high / scale - low / scale)


def tick_text(value):
    size=abs(value)
    if 100 <= size < 100_000:
        return f"{value:.0f}"
    if .01 <= size < 100:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.2g}".replace("e+","e").replace("e-0","e-")


class ExplorationPlot(QWidget):
    def __init__(self, *, compact=False):
        super().__init__()
        self.chart = None
        self.compact = compact
        self.setMinimumSize(212, 210)

    def set_chart(self, chart):
        self.chart = chart
        self.setAccessibleName(chart.title if chart else "探索图表")
        self.update()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self.update()

    def paintEvent(self, _event):
        chart = self.chart
        if chart is None:
            return
        app = QApplication.instance()
        theme = THEMES.get(app.property("research_agent_theme"), THEMES[DEFAULT_THEME])
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.fillRect(self.rect(), QColor(theme.surface))
            self.chart_accent = QColor(app.property("research_agent_chart_color") or theme.accent)
            self.chart_style = app.property("research_agent_chart_style") or "classic"
            if chart.kind == "bar":
                self.paint_bars(painter, chart, theme)
            else:
                self.paint_axes(painter, chart, theme)
        finally:
            painter.end()

    def text(self, painter, bounds, value, alignment=Qt.AlignmentFlag.AlignLeft):
        label = painter.fontMetrics().elidedText(str(value), Qt.TextElideMode.ElideRight, int(bounds.width()))
        painter.drawText(bounds, alignment | Qt.AlignmentFlag.AlignVCenter, label)

    def paint_bars(self, painter, chart, theme):
        left = max(78, min(162, self.width() * .33))
        right = max(left+1, self.width()-56)
        top, bottom = (5, self.height()-21) if self.compact else (10, self.height()-32)
        low, high = min(0, min(chart.y)), max(0, max(chart.y))
        if low == high:
            high = 1
        zero = left + relative_position(0, low, high) * (right-left)
        row_height = (bottom-top) / len(chart.y)
        palette = self.palette()
        for index, (label, value) in enumerate(zip(chart.x, chart.y)):
            y = top + (index+.5)*row_height
            painter.setPen(QColor(theme.text))
            self.text(painter, QRectF(4,y-11,left-10,22), label, Qt.AlignmentFlag.AlignRight)
            if self.chart_style != "clean":
                painter.fillRect(QRectF(left,y-3,right-left,6),QColor(theme.tint))
            endpoint = left + relative_position(value,low,high)*(right-left)
            height = max(2,min(14,row_height*.52))
            bar = QRectF(min(zero,endpoint),y-height/2,max(1,abs(endpoint-zero)),height)
            painter.fillRect(bar,self.chart_accent)
            if self.chart_style == "paper":
                painter.setPen(self.chart_accent.darker(160))
                painter.drawRect(bar)
            painter.setPen(palette.color(QPalette.ColorRole.Text))
            self.text(painter,QRectF(right+6,y-11,48,22),f"{value:.4g}")
        painter.setPen(QColor(theme.border))
        painter.drawLine(QLineF(zero,top,zero,bottom))
        painter.setPen(QColor(theme.muted))
        footer_top, footer_height = (bottom+1, 19) if self.compact else (bottom+4, 23)
        self.text(painter,QRectF(left,footer_top,right-left+50,footer_height),chart.x_label,Qt.AlignmentFlag.AlignRight)

    def paint_axes(self, painter, chart, theme):
        left, top, right, bottom = 54., 23., self.width()-20., self.height()-44.
        x_low, x_high = min(chart.x), max(chart.x)
        y_low = 0. if chart.kind=="histogram" else min(chart.y)
        y_high = max(chart.y)
        if y_low == y_high and chart.kind=="histogram":
            y_high = 1.
        width, height = right-left, bottom-top
        def x_at(value):
            return left + relative_position(value,x_low,x_high)*width
        def y_at(value):
            return bottom - relative_position(value,y_low,y_high)*height

        for i in range(5):
            alpha = i/4
            y=bottom-height*alpha
            x=left+width*alpha
            painter.setPen(QColor(theme.tint))
            if self.chart_style != "clean":
                painter.drawLine(QLineF(left,y,right,y))
            if self.chart_style == "grid" or (chart.kind=="scatter" and self.chart_style != "clean"):
                painter.drawLine(QLineF(x,top,x,bottom))
            painter.setPen(QColor(theme.muted))
            self.text(painter,QRectF(3,y-10,left-10,20),tick_text(y_low*(1-alpha)+y_high*alpha),Qt.AlignmentFlag.AlignRight)
            self.text(painter,QRectF(x-25,bottom+2,50,18),tick_text(x_low*(1-alpha)+x_high*alpha),Qt.AlignmentFlag.AlignHCenter)
        painter.setPen(QColor(theme.border))
        painter.drawLine(QLineF(left,top,left,bottom))
        painter.drawLine(QLineF(left,bottom,right,bottom))
        if self.chart_style == "paper":
            painter.drawLine(QLineF(left,top,right,top))
            painter.drawLine(QLineF(right,top,right,bottom))
        painter.setPen(QColor(theme.muted))
        self.text(painter,QRectF(3,1,right-3,19),chart.y_label)
        self.text(painter,QRectF(left,bottom+21,width,20),chart.x_label,Qt.AlignmentFlag.AlignHCenter)
        accent=QColor(self.chart_accent)
        if chart.kind=="histogram":
            for index, count in enumerate(chart.y):
                x=x_at(chart.x[index])
                bar_width=max(1,x_at(chart.x[index+1])-x-1)
                painter.fillRect(QRectF(x,y_at(count),bar_width,bottom-y_at(count)),accent)
        else:
            accent.setAlpha(135)
            painter.setPen(QPen(accent,4,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            painter.drawPoints(QPolygonF([QPointF(x_at(x),y_at(y)) for x,y in zip(chart.x,chart.y)]))


class ExplorationSection(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8,8,8,8)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        self.chart_panel = QWidget()
        self.chart_panel.setObjectName("flowCard")
        panel_layout = QVBoxLayout(self.chart_panel)
        self.chooser = ChoiceBox()
        self.chooser.setAccessibleName("选择探索图表")
        self.chooser.setSizeAdjustPolicy(ChoiceBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.chooser.setMinimumContentsLength(12)
        panel_layout.addWidget(self.chooser)
        self.plot = ExplorationPlot()
        panel_layout.addWidget(self.plot,1)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        self.chart_footer = QHBoxLayout()
        self.chart_footer.addWidget(self.note, 1, Qt.AlignmentFlag.AlignBottom)
        panel_layout.addLayout(self.chart_footer)
        split.addWidget(self.chart_panel)
        self.report = EvidenceReport()
        self.report.setMinimumWidth(180)
        split.addWidget(self.report)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([480, 360])
        layout.addWidget(split, 1)
        self.chooser.currentIndexChanged.connect(self.show_chart)
        self.charts = []

    def set_charts(self, charts):
        self.charts = charts
        self.chooser.blockSignals(True)
        self.chooser.clear()
        for chart in charts:
            self.chooser.addItem(chart.title)
        self.chooser.blockSignals(False)
        self.chooser.setVisible(len(charts)>1)
        self.chart_panel.setVisible(bool(charts))
        self.show_chart(self.chooser.currentIndex())

    def select_chart(self, chart):
        index = next((index for index, entry in enumerate(self.charts) if entry is chart), -1)
        self.chooser.setCurrentIndex(index)
        self.show_chart(index)

    def show_chart(self, index):
        chart = self.charts[index] if 0<=index<len(self.charts) else None
        self.plot.set_chart(chart)
        self.note.setText(chart.note if chart else "")
        if chart:
            self.chooser.setToolTip(chart.title)
