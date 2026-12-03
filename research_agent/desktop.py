"""Native Qt desktop application. No HTTP server or browser is required."""
from pathlib import Path
from html import escape
from typing import Literal
from sqlite3 import Error as DatabaseError
import json
import os
import re
import shutil
from time import monotonic
from threading import Lock
from dataclasses import replace
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
from PySide6.QtCore import Qt, QAbstractTableModel, QItemSelectionModel, QModelIndex, QObject, Signal, QRunnable, QSignalBlocker, QThreadPool, QUrl, QTimer
from PySide6.QtGui import QFont, QIcon, QPixmap, QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QStackedWidget, QFileDialog, QMessageBox, QTableView, QHeaderView,
    QLineEdit, QTextEdit, QTextBrowser, QFormLayout, QGroupBox, QCheckBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QDialog, QDialogButtonBox, QInputDialog,
    QScrollArea, QSpinBox, QDoubleSpinBox, QProgressBar, QMenu, QSplitter, QTabBar, QToolButton)

from .analysis import run_analysis
from .analysis_code import step_execution_code
from .advanced_controls import AdvancedParameters
from .analysis_workflow import (DESIGN_LABELS, NoExecutableStudyError, ScheduledStep, automatic_step_label, local_study_proposal,
                                model_study_proposal, step_design, step_explanation, step_plan,
                                validate_study_step)
from .charts import create_charts
from .data import EXCEL_ENGINES, IMPORT_FILTER, MAX_BYTES, excel_sheets, read_dataset
from .discovery import model_cleaning
from .exploration import (ExplorationReview, calendar_category, explore, local_research_directions,
                          model_exploration, model_research_directions)
from .exploration_audit import ExplorationCase, revise_evidence, verify_exploration
from .exploration_views import EvidenceReport, ExplorationAuditView, ExplorationSection, TemporaryStationEmpty
from .export import save_snapshot, save_study, interpretation, fmt, render_conclusion_review
from .report_export import REPORT_FORMATS, export_report, report_target
from .result_review import conclusion_context, review_conclusion, study_conclusion_context
from .step_history import StepHistory, PREVIEW_HISTORIES, record_label
from .models import AnalysisPlan, KIND_LABELS
from .manual_parameters import (ALPHA_METHODS, CLASSIFICATION_ONLY, FIELD_ROLES, PLAN_PARAMETERS, SEED_METHODS,
                                SUMMARY_METHODS, design_hint, parameter_captions,
                                selection_limits, validate_manual_inputs, variable_label)
from .catalog import METHODS, method_path
from .method_browser import MethodBrowser
from .flow_guidance import guide_button
from .providers import PROVIDERS, ProviderConfig, load_model_profiles, save_model_profiles, validate_endpoint
from .workspace import Workspace


class AnalysisQueue(QListWidget):
    reordered = Signal()

    def __init__(self, can_reorder):
        super().__init__()
        self.can_reorder = can_reorder
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)

    def dropEvent(self, event):
        if not self.can_reorder():
            event.ignore()
            return
        with QSignalBlocker(self):
            super().dropEvent(event)
        if event.isAccepted():
            self.reordered.emit()
from .themes import apply_theme, DEFAULT_THEME
from .preprocessing_flow import PreprocessingFlowMixin
from .desktop_controls import ChoiceBox as QComboBox, LinkedVariables, ProcessingMenu, TYPE_MARKS, VariableChoice, type_icon, update_step_button
from .variable_info import TYPE_LABELS,VARIABLE_TYPES,dictionary_frame,infer_dictionary,variable_type
from .survey import labeled_frame,labeled_series
from .analysis_types import (REQUIREMENTS, SCALE_METHODS, categorized_covariates, eligible, needs_outcome, ordered_values,
                             prepare_variable_data, role_requirement)

TYPE_COLUMNS={"变量类型":("type",{label:key for key,label in TYPE_LABELS.items()})}
EXPLORATION_GROUPS = {
    "quality": (("完整性与编码", {"quality"}), ("缺失情况", {"missing"})),
    "distribution": (("数值分布", {"numeric"}), ("类别构成", {"calendar", "category"}), ("多选构成", {"multiple"})),
    "relationships": (("相关性", {"association"}), ("分组差异", {"groups"})),
}
ANALYSIS_LOCK = Lock()
LONG_FORM_PAIRING = {"paired_t", "group_comparison", "wilcoxon", "friedman", "repeated_anova"}



class FrameModel(QAbstractTableModel):
    def __init__(self, frame):
        super().__init__()
        self.frame = frame

    def rowCount(self, parent=QModelIndex()):
        return len(self.frame)

    def columnCount(self, parent=QModelIndex()):
        return len(self.frame.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role==Qt.ItemDataRole.DecorationRole:
            column=self.frame.columns[index.column()]
            if column in TYPE_COLUMNS:
                group,labels=TYPE_COLUMNS[column];value=str(self.frame.iat[index.row(),index.column()])
                key=labels.get(value,value)
                if key in TYPE_MARKS[group]:return type_icon(group,key)
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self.frame.iat[index.row(), index.column()]
            return "" if pd.isna(value) else fmt(value)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role in (Qt.ItemDataRole.DisplayRole,Qt.ItemDataRole.ToolTipRole):
            return str(self.frame.columns[section]) if orientation == Qt.Orientation.Horizontal else str(section+1)


def table(frame, *, expand_cells=True):
    widget = QTableView()
    widget.setModel(FrameModel(frame))
    widget.setAlternatingRowColors(True)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    widget.horizontalHeader().setDefaultSectionSize(145)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setMinimumHeight(160)
    configure_grid(widget, expand_cells=expand_cells)
    return widget


def show_cell_text(text,parent,*,title="完整内容",code=False):
    dialog=QDialog(parent);dialog.setWindowTitle(title);dialog.resize(850,420)
    layout=QVBoxLayout(dialog);view=QTextEdit();view.setReadOnly(True);view.setPlainText(str(text));view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
    if code:view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn);view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn);layout.addWidget(view)
    row=QHBoxLayout();row.addWidget(button("复制代码" if code else "复制全文",lambda:QApplication.clipboard().setText(str(text))));row.addStretch();row.addWidget(button("关闭",dialog.accept));layout.addLayout(row);dialog.exec()


def show_processing_code(parent,record,language):
    from .processing_code import displayed_code
    if snippet:=displayed_code(record,language):
        name="Python" if language=="python" else "R"
        show_cell_text(snippet,parent,title=f"{name} 代码 · {'、'.join(record['outputs'])}",code=True)


def configure_grid(widget, *, expand_cells=True):
    widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    widget.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel);widget.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    widget.setAlternatingRowColors(True);widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    widget.horizontalHeader().setStretchLastSection(False);widget.horizontalHeader().setDefaultSectionSize(180);widget.horizontalHeader().setMaximumSectionSize(1600)
    if expand_cells and not isinstance(widget, QTableWidget):
        widget.doubleClicked.connect(lambda index: show_cell_text(index.data() or "", widget))
    widget.horizontalHeader().sectionDoubleClicked.connect(lambda section:show_cell_text(widget.model().headerData(section,Qt.Orientation.Horizontal),widget))
    widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    def menu(position):
        index=widget.indexAt(position)
        if not index.isValid():return
        content=index.data() or "";popup=QMenu(widget);popup.addAction("查看全文",lambda:show_cell_text(content,widget));popup.addAction("复制内容",lambda:QApplication.clipboard().setText(str(content)));popup.exec(widget.viewport().mapToGlobal(position))
    widget.customContextMenuRequested.connect(menu)


def fill_table(widget, frame):
    widget.setModel(FrameModel(frame))


def button(text, callback, primary=False):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(callback)
    return b


def processing_button(text, model_panel, local_action, model_action, primary=False, *, match_width=False):
    control = button(text, lambda: None, primary)
    control.setMenu(ProcessingMenu(control, model_panel, local_action, model_action, match_width=match_width))
    return control


def result_summary(result, plan):
    lines = interpretation(result, plan)
    if result.warnings:
        lines += ["需核实事项", *result.warnings]
    if result.diagnostics or result.notes:
        lines += ["处理与诊断", *(f"{key}: {fmt(value)}" for key, value in result.diagnostics.items()), *result.notes]
    return "\n\n".join(lines)


def result_overview_html(result, plan):
    method = f"采用{result.method}。"
    first, *findings = interpretation(result, plan)
    lines = [f"<p><b>{escape(method)}</b>{escape(first.removeprefix(method))}</p>"]
    lines.extend(f"<p>{escape(text)}</p>" for text in findings)
    if result.warnings:
        lines.append("<h3>需核实事项</h3><ul>")
        lines.extend(f"<li>{escape(warning)}</li>" for warning in result.warnings)
        lines.append("</ul>")
    if result.diagnostics or result.notes:
        lines.append("<h3>处理与诊断</h3>")
        lines.extend(f"<p><b>{escape(key)}</b>　{escape(fmt(value))}</p>"
                     for key, value in result.diagnostics.items())
        for note in result.notes:
            label, separator, detail = note.partition("　")
            if separator:
                lines.append(f"<p><b>{escape(label)}</b>　{escape(detail).replace(chr(10), '<br>')}</p>")
            else:
                lines.append(f"<p>{escape(note).replace(chr(10), '<br>')}</p>")
    return "".join(lines)


def add_result_tables(tabs, result, *, compact=False):
    if result.metrics:
        metrics = pd.DataFrame(((key, fmt(value)) for key, value in result.metrics.items()), columns=["指标", "结果"])
        grid = table(metrics)
        if compact:
            grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tabs.addTab(grid, "检验结果")
    for name, frame in result.tables.items():
        grid = table(frame)
        if compact:
            header = grid.horizontalHeader()
            header.setResizeContentsPrecision(60)
            header.setMaximumSectionSize(270)
            header.resizeSections(QHeaderView.ResizeMode.ResizeToContents)
        tabs.addTab(grid, name)


def result_charts(pixmaps, width=850):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    layout = QVBoxLayout(content)
    for pixmap in pixmaps:
        if not pixmap.isNull():
            label = QLabel()
            label.setPixmap(pixmap.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation))
            layout.addWidget(label)
    layout.addStretch()
    scroll.setWidget(content)
    return scroll


def conclusion_review_html(review, context, model_name):
    return render_conclusion_review(
        {"model": model_name, "context": context, "review": review.model_dump()}, title="结论复核")


def page(title, subtitle=""):
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setContentsMargins(24, 20, 24, 20)
    heading = QLabel(title)
    heading.setObjectName("title")
    layout.addWidget(heading)
    if subtitle:
        label = QLabel(subtitle)
        label.setObjectName("muted")
        label.setWordWrap(True)
        layout.addWidget(label)
    return w, layout


class Signals(QObject):
    done = Signal(object)
    error = Signal(str)


class Job(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function, self.signals = function, Signals()

    def run(self):
        try:
            self.signals.done.emit(self.function())
        except Exception as exc:
            if isinstance(exc, ValueError):
                message = str(exc)
            else:
                # Provider error bodies and URLs can contain credentials; do not persist them.
                message = f"任务未完成（{type(exc).__name__}）。模型任务请核对地址、模型、密钥和余额；本地分析请核对变量及数据条件。"
            self.signals.error.emit(message)


def show_step_preview(parent, number, plan, result, images, model_report, *, data=None):
    dialog = QDialog(parent)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    step = f"第 {number} 步 · " if number else ""
    dialog.setWindowTitle(f"临时结果 · {step}{result.method}")
    dialog.resize(950, 620)
    layout = QVBoxLayout(dialog)
    status = QLabel(f"{result.method} · 共 {result.n_input:,} 条记录 · 纳入 {result.n_used:,} 条 · 排除 {result.n_dropped:,} 条")
    status.setWordWrap(True)
    layout.addWidget(status)
    tabs = QTabWidget()
    populate_step_tabs(tabs, plan, result, images, model_report, data=data)
    layout.addWidget(tabs, 1)
    layout.addWidget(button("关闭预览", dialog.accept), alignment=Qt.AlignmentFlag.AlignRight)
    dialog.open()

def populate_step_tabs(tabs, plan, result, images, model_report, *, data=None, brief=False):
    if not brief:
        summary = QTextBrowser()
        summary.setPlainText(result_summary(result, plan))
        tabs.addTab(summary, "结果摘要")
    add_result_tables(tabs, result, compact=brief)
    if brief and result.warnings:
        notes = QTextBrowser()
        notes.setPlainText("\n\n".join(result.warnings))
        tabs.addTab(notes, "计算提示")
    if images:
        pixmaps = []
        for image_data in images:
            pixmap = QPixmap()
            pixmap.loadFromData(image_data)
            pixmaps.append(pixmap)
        tabs.addTab(result_charts(pixmaps, max(190, tabs.width() - 30) if brief else 850), "图表")
    if model_report:
        model = QTextBrowser()
        model.setHtml(model_report)
        tabs.addTab(model, "模型解读")
    code = QWidget()
    code_layout = QVBoxLayout(code)
    languages = QTabWidget()
    code_layout.addWidget(languages, 1)
    for name, source in zip(("Python", "R"), step_execution_code(plan)):
        view = QTextEdit()
        view.setReadOnly(True)
        view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        view.setPlainText(source)
        languages.addTab(view, name)
    row = QHBoxLayout()

    def copy_code():
        QApplication.clipboard().setText(languages.currentWidget().toPlainText())

    row.addWidget(button("复制代码", copy_code))
    if data is not None:
        row.addWidget(button("导出复现输入", lambda: export_step_input(tabs, data)))
    row.addStretch()
    code_layout.addLayout(row)
    tabs.addTab(code, "执行代码")

def export_step_input(parent, data):
    filename, _ = QFileDialog.getSaveFileName(parent, "导出此步骤的复现输入", "input_snapshot.json", "精确输入 (*.json);;CSV 数据表 (*.csv)")
    if filename:
        try:
            if Path(filename).suffix.lower() == ".csv":
                data.to_csv(filename, index=False, encoding="utf-8-sig")
            else:
                save_snapshot(data, Path(filename))
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(parent, "导出失败", str(exc))


class WorkPanel(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.home, self.store = host.home, host.store
        self.busy = False
        self.jobs = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.progress = QProgressBar()
        self.reminders_seen = set()
        self.task_times = {}
        self.progress.setRange(0, 100)
        self.progress.hide()
        layout.addWidget(self.progress)

    def record_activity(self, action, detail, entry=None):
        info=entry or getattr(self,"active_dataset_info",None) or getattr(self,"draft_info",None)
        if info:
            try:
                self.store.record_activity(info["id"], "数据处理" if isinstance(self,ProcessingPanel) else "分析操作", action, detail)
            except OSError as exc:
                self.notify(f"历史记录写入失败：{exc}")

    def remind_once(self,key,filled,text):
        if key not in self.reminders_seen:
            self.reminders_seen.add(key)
            if not filled:
                self.notify(text)

    def notify(self, message):
        self.host.notify(message)

    def model_consent(self,config,*,encoding=False,generation=False,exploration=False,directions=False,conclusion=False,planning=False):
        return self.host.model.model_consent(config, encoding=encoding,
                                             generation=generation, exploration=exploration,
                                             directions=directions, conclusion=conclusion, planning=planning)

    def add_stack(self):
        self.stack = QStackedWidget()
        self.layout().addWidget(self.stack, 1)

    def execute(self, function, on_done, task_label="任务"):
        if self.busy:
            self.notify("当前任务仍在进行，请稍候。")
            return
        self.busy = True
        activity_entry = getattr(self,"active_dataset_info",None) or getattr(self,"draft_info",None)
        started = monotonic()
        expected = self.task_times.get(task_label, 18.0)
        timer = QTimer(self)
        def update_progress():
            elapsed = monotonic() - started
            percent = min(95, max(1, round(100 * elapsed / (elapsed + expected * .35))))
            self.progress.setValue(percent)
            self.progress.setFormat("预估 %p%")
            self.host.statusBar().showMessage(f"正在处理：{task_label}… 预估 {percent}%")
        timer.timeout.connect(update_progress)
        timer.start(500)
        update_progress()
        self.progress.show()
        job = Job(function)
        self.jobs.add(job)
        def finish(value):
            timer.stop();timer.deleteLater()
            self.task_times[task_label] = max(.5, monotonic()-started)
            self.progress.setValue(100)
            self.busy = False
            self.progress.hide()
            self.jobs.discard(job)
            try:
                on_done(value)
            except Exception as exc:
                self.host.statusBar().showMessage("任务未完成。")
                return self.notify(str(exc))
            self.record_activity(task_label,"完成",activity_entry)
            self.host.statusBar().showMessage("任务完成 · 100%。")
        def fail(message):
            self.record_activity(task_label,"未完成 · "+message,activity_entry)
            timer.stop();timer.deleteLater()
            self.busy = False
            self.progress.hide()
            self.jobs.discard(job)
            self.host.statusBar().showMessage("任务未完成。")
            self.notify(f"{task_label}\n{message}" if task_label != "任务" else message)
        job.signals.done.connect(finish, Qt.ConnectionType.QueuedConnection)
        job.signals.error.connect(fail, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)


class ProcessingPanel(PreprocessingFlowMixin, WorkPanel):
    def __init__(self, host, title):
        super().__init__(host)
        self.dataset_id = None
        self.suggested_name = title
        self.add_stack()
        self.build_preprocessing()

    def import_data(self):
        if self.busy:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "载入调查或研究数据", "", IMPORT_FILTER)
        if not filename:
            return
        path = Path(filename)
        suffix = path.suffix.lower()
        try:
            with path.open("rb") as stream:
                content = stream.read(MAX_BYTES + 1)
            sheet = 0
            if suffix in EXCEL_ENGINES:
                sheets = excel_sheets(content, suffix)
                if sheets:
                    sheet = sheets[0]
                if len(sheets) > 1:
                    sheet, ok = QInputDialog.getItem(self, "工作表", "选择工作表", sheets, 0, False)
                    if not ok:
                        return
            options = self.text_import_options() if suffix == ".txt" else {}
            if options is None:
                return
            frame, codebook = read_dataset(content, path.name, sheet=sheet, **options)
            self.accept_data(frame, path.name, content, codebook=codebook, sheet=sheet if suffix in EXCEL_ENGINES else None)
        except Exception as exc:
            self.notify(str(exc))

    def text_import_options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("TXT 导入设置")
        layout = QFormLayout(dialog)
        encoding = QComboBox()
        for name, value in (
            ("自动识别", "自动"), ("UTF-8", "utf-8-sig"), ("GB18030（含 GBK）", "gb18030"),
            ("UTF-16（带字节标记）", "utf-16"), ("UTF-16 LE", "utf-16-le"),
            ("UTF-16 BE", "utf-16-be"), ("Windows-1252", "cp1252"),
        ):
            encoding.addItem(name, value)
        separator = QComboBox()
        for name, value in (
            ("自动识别", "自动"), ("制表符", "\t"), ("逗号", ","), ("分号", ";"),
            ("竖线", "|"), ("按空白分列", r"\s+"), ("每行作为单列", "\x1f"),
        ):
            separator.addItem(name, value)
        header = QCheckBox("首行是列名")
        header.setChecked(True)
        layout.addRow("编码", encoding)
        layout.addRow("分隔符", separator)
        layout.addRow(header)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("导入")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return {"encoding": encoding.currentData(), "separator": separator.currentData(),
                    "has_header": header.isChecked()}


class ManualAnalysisMixin:
    def build_manual_planning(self, *, practice=False):
        self.practice_mode = practice
        self.manual_planning = QWidget()
        page_layout = QVBoxLayout(self.manual_planning)
        self.manual_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.manual_splitter.setChildrenCollapsible(False)
        page_layout.addWidget(self.manual_splitter, 1)
        picker = QWidget()
        picker_layout = QHBoxLayout(picker)
        picker_layout.setContentsMargins(0, 0, 0, 0)
        picker_layout.setSpacing(3)
        self.method_browser = MethodBrowser()
        if not practice:
            self.manual_history = StepHistory(self.home / PREVIEW_HISTORIES[0][0])
            self.method_browser.layout().insertWidget(1, button("生成记录", lambda: self.show_step_history(manual=True)))
        picker_layout.addWidget(self.method_browser, 1)
        self.method_toggle = QToolButton()
        self.method_toggle.setObjectName("methodToggle")
        self.method_toggle.setArrowType(Qt.ArrowType.LeftArrow)
        self.method_toggle.setToolTip("收起选择方法")
        self.method_toggle.setAccessibleName("收起选择方法")
        self.method_toggle.clicked.connect(self.toggle_method_browser)
        picker_layout.addWidget(self.method_toggle, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.manual_splitter.addWidget(picker)

        self.manual_method = None
        self.manual_revision = 0
        self.loaded_manual_plan = None
        parameters = QGroupBox("参数设置")
        parameters.setMinimumWidth(235)
        parameter_layout = QVBoxLayout(parameters)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        parameter_layout.addWidget(scroll, 1)
        self.manual_form = QWidget()
        field_layout = QVBoxLayout(self.manual_form)
        field_layout.setContentsMargins(3, 3, 3, 3)
        self.manual_method_title = QLabel()
        self.manual_method_title.setObjectName("sectionTitle")
        self.manual_method_title.setWordWrap(True)
        field_layout.addWidget(self.manual_method_title)
        self.reuse_notice = QLabel()
        self.reuse_notice.setObjectName("muted")
        self.reuse_notice.setWordWrap(True)
        self.reuse_notice.hide()
        field_layout.addWidget(self.reuse_notice)
        self.method_help = QLabel()
        self.method_help.setWordWrap(True)
        self.method_help.setObjectName("muted")
        field_layout.addWidget(self.method_help)
        self.manual_design_hint = QLabel()
        self.manual_design_hint.setWordWrap(True)
        self.manual_design_hint.setObjectName("muted")
        field_layout.addWidget(self.manual_design_hint)
        self.form = QFormLayout()
        self.parameters_form = QFormLayout()
        for form in (self.form, self.parameters_form):
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setVerticalSpacing(9)
            field_layout.addLayout(form)
        self.outcome, self.group, self.batch = [QComboBox() for _ in range(3)]
        self.predictors, self.covariates, self.variables = [VariableChoice() for _ in range(3)]
        self.corr = QComboBox()
        self.corr.addItems(["pearson", "spearman"])
        self.unit = QLineEdit()
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(.001, .2)
        self.alpha.setDecimals(3)
        self.alpha.setValue(.05)
        self.seed = QSpinBox()
        self.seed.setMaximum(2147483647)
        self.seed.setValue(42)
        self.components = QSpinBox()
        self.components.setRange(1, 20)
        self.components.setValue(2)
        self.reference = QDoubleSpinBox()
        self.reference.setRange(-1e12, 1e12)
        self.reference.setDecimals(4)
        self.scale_points = QSpinBox()
        self.scale_points.setRange(0, 1000)
        self.scale_points.setSpecialValueText("请选择类别数")
        self.positive = QComboBox()
        self.time_column,self.event_column=QComboBox(),QComboBox()
        self.instruments, self.costs = VariableChoice(), VariableChoice()
        self.task_type=QComboBox(); self.task_type.addItem("分类","classification"); self.task_type.addItem("回归","regression")
        self.test_fraction=QDoubleSpinBox(); self.test_fraction.setRange(.1,.5); self.test_fraction.setSingleStep(.05); self.test_fraction.setValue(.25)
        self.forecast_steps=QSpinBox(); self.forecast_steps.setRange(1,100); self.forecast_steps.setValue(10)
        self.lags=QSpinBox(); self.lags.setRange(1,12); self.lags.setValue(2)
        self.season=QSpinBox(); self.season.setRange(2,365); self.season.setValue(12)
        self.arima_order=QLineEdit("1,0,0")
        self.bootstrap=QSpinBox(); self.bootstrap.setRange(200,3000); self.bootstrap.setValue(500)
        self.quantile=QDoubleSpinBox(); self.quantile.setRange(.05,.95); self.quantile.setValue(.5)
        self.penalty=QDoubleSpinBox(); self.penalty.setDecimals(4); self.penalty.setRange(.0001,100); self.penalty.setValue(1.)
        self.support=QDoubleSpinBox(); self.support.setRange(.01,.9); self.support.setValue(.1)
        self.weights=QLineEdit(); self.weights.setPlaceholderText("留空为等权；按所选指标顺序填逗号分隔的非负权重")
        self.category_order=QLineEdit(); self.category_order.setPlaceholderText("按从低到高填写，逗号分隔")
        self.manual_fields = {
            "outcome": self.outcome, "variables": self.variables, "group": self.group, "predictors": self.predictors,
            "covariates": self.covariates, "batch": self.batch, "time": self.time_column, "event": self.event_column,
            "instruments": self.instruments, "costs": self.costs,
        }
        for widget in self.manual_fields.values():
            self.form.addRow(QLabel(), widget)
        self.parameters = {
            "task": ("任务类型 · 默认分类", self.task_type),
            "corr": ("相关方法 · 默认 Pearson", self.corr),
            "positive": ("事件类别 · 必选", self.positive),
            "order_categories": ("类别顺序 · 须确认", self.category_order),
            "alpha": ("显著性水平 α · 默认 0.05", self.alpha),
            "seed": ("随机种子 · 默认 42", self.seed),
            "unit": ("结果单位 · 选填", self.unit),
            "components": ("成分数 · 默认 2", self.components),
            "reference": ("检验参考值 · 默认 0", self.reference),
            "scale_points": ("量尺类别数 · 必填", self.scale_points),
            "holdout": ("测试集比例 · 默认 0.25", self.test_fraction),
            "forecast": ("预测步数 · 默认 10", self.forecast_steps),
            "lags": ("最大滞后 · 默认 2", self.lags),
            "season": ("每周期观测数 · 默认 12", self.season),
            "order": ("ARIMA 阶数 p,d,q · 默认 1,0,0", self.arima_order),
            "bootstrap": ("重抽样次数 · 默认 500", self.bootstrap),
            "quantile": ("分位点 · 默认 0.5", self.quantile),
            "penalty": ("正则强度 · 默认 1", self.penalty),
            "support": ("最小支持度 · 默认 0.1", self.support),
            "weights": ("指标权重 · 选填，默认等权", self.weights),
        }
        for label, widget in self.parameters.values():
            self.parameters_form.addRow(label, widget)
        self.manual_scale = QCheckBox("已核实题项计分和方向")
        field_layout.addWidget(self.manual_scale)
        self.advanced_parameters = AdvancedParameters()
        self.advanced_parameters.changed.connect(self.manual_inputs_changed)
        field_layout.addWidget(self.advanced_parameters)
        field_layout.addStretch()
        scroll.setWidget(self.manual_form)
        if practice:
            self.manual_run_button = button("运行示例", self.run_manual_result, primary=True)
            self.add_manual_button = button("恢复推荐配置", self.reset_example)
        else:
            self.manual_run_button = processing_button("生成计算结果", self.host.model,
                                                       lambda: self.run_manual_result(), self.run_manual_result, True)
            self.add_manual_button = button("加入执行清单", self.add_manual_step)
        parameter_layout.addWidget(self.manual_run_button)
        parameter_layout.addWidget(self.add_manual_button)
        self.manual_splitter.addWidget(parameters)

        results = QGroupBox("案例与结果" if practice else "计算结果")
        results.setMinimumWidth(220)
        results_layout = QVBoxLayout(results)
        self.manual_result_status = QLabel()
        self.manual_result_status.setWordWrap(True)
        self.manual_result_status.setObjectName("muted")
        results_layout.addWidget(self.manual_result_status)
        self.manual_result_tabs = QTabWidget()
        results_layout.addWidget(self.manual_result_tabs, 1)
        self.manual_splitter.addWidget(results)
        self.manual_splitter.setSizes([210, 330, 460])
        self.manual_splitter.setStretchFactor(0, 0)
        self.manual_splitter.setStretchFactor(1, 1)
        self.manual_splitter.setStretchFactor(2, 2)

        self.method_browser.unavailable.connect(self.notify)
        self.method_browser.method_selected.connect(self.select_manual_method)
        self.outcome.currentTextChanged.connect(self.outcome_changed)
        self.variables.changed.connect(self.populate_cost_fields)
        self.corr.currentIndexChanged.connect(self.populate_fields)
        self.task_type.currentIndexChanged.connect(self.populate_fields)
        self.task_type.currentIndexChanged.connect(self.configure_advanced_parameters)
        if not practice:
            self.scale_confirmed.toggled.connect(lambda _: self.analysis_confirmed.setChecked(False))
        for widget in (self.outcome, self.group, self.batch, self.design, self.corr, self.positive,
                       self.time_column, self.event_column, self.task_type):
            widget.currentIndexChanged.connect(self.manual_inputs_changed)
        for widget in (self.predictors, self.covariates, self.variables, self.instruments, self.costs):
            widget.changed.connect(self.manual_inputs_changed)
        if not practice:
            self.design.currentIndexChanged.connect(self.sample_type_changed)
        self.manual_scale.toggled.connect(self.manual_inputs_changed)
        for widget in (self.unit, self.arima_order, self.weights, self.category_order):
            widget.textChanged.connect(self.manual_inputs_changed)
        for widget in (self.alpha, self.seed, self.components, self.reference, self.scale_points, self.test_fraction,
                       self.forecast_steps, self.lags, self.season, self.bootstrap, self.quantile, self.penalty, self.support):
            widget.valueChanged.connect(self.manual_inputs_changed)

    def toggle_method_browser(self):
        expanded = self.method_browser.isHidden()
        if not expanded:
            self.manual_expanded_sizes = self.manual_splitter.sizes()
        self.method_browser.setVisible(expanded)
        panel = self.manual_splitter.widget(0)
        if expanded:
            panel.setMaximumWidth(16777215)
            self.manual_splitter.setSizes(self.manual_expanded_sizes)
        else:
            width = self.method_toggle.sizeHint().width()
            panel.setMaximumWidth(width)
            _, params, results = self.manual_expanded_sizes
            self.manual_splitter.setSizes([width, params, results + self.manual_expanded_sizes[0] - width])
        label = "收起选择方法" if expanded else "展开选择方法"
        self.method_toggle.setArrowType(Qt.ArrowType.LeftArrow if expanded else Qt.ArrowType.RightArrow)
        self.method_toggle.setToolTip(label)
        self.method_toggle.setAccessibleName(label)

    def select_manual_method(self, kind):
        if kind in self.method_browser.blocked:
            return self.notify(self.method_browser.blocked[kind])
        if kind == self.manual_method:
            return
        self.manual_method = kind
        self.manual_scale.setChecked(False)
        self.method_changed()
        self.manual_inputs_changed()

    def manual_inputs_changed(self, *_):
        self.loaded_manual_plan = None
        self.reuse_notice.hide()
        self.manual_revision += 1
        self.clear_manual_result()
        if not self.practice_mode:
            self.analysis_confirmed.setChecked(False)

    def clear_manual_result(self):
        while self.manual_result_tabs.count():
            widget = self.manual_result_tabs.widget(0)
            self.manual_result_tabs.removeTab(0)
            widget.deleteLater()
        self.manual_result_tabs.hide()
        self.manual_result_status.clear()

    def populate_fields(self):
        frame,book=self.workspace.data,self.workspace.codebook
        method=self.manual_method or "frequency"
        def choices(role):
            need=role_requirement(method,role,correlation=self.corr.currentText(),task=self.task_type.currentData())
            return [c for c in frame if eligible(frame[c],book.get(c,{}),need)]
        for widget,role in [(self.outcome,"outcome"),(self.group,"group"),(self.batch,"batch"),
                            (self.time_column,"time"),(self.event_column,"event")]:
            current = widget.currentData()
            widget.blockSignals(True)
            widget.clear()
            minimum, _ = selection_limits(method, role)
            widget.addItem("（请选择）" if minimum else "（不选择）", None)
            for c in choices(role):
                key=variable_type(book[c])
                widget.addItem(type_icon("type",key),c,c)
                widget.setItemData(widget.count()-1,TYPE_LABELS[key],Qt.ItemDataRole.ToolTipRole)
            widget.setCurrentIndex(max(0,widget.findData(current)))
            widget.blockSignals(False)
        for widget,role in [(self.predictors,"predictors"),(self.covariates,"covariates"),(self.variables,"variables"),
                            (self.instruments,"instruments")]:
            widget.set_options(self.variable_choices(choices(role)))
        self.populate_cost_fields()
        self.outcome_changed()

    def variable_choices(self, columns):
        options = []
        for column in columns:
            key = variable_type(self.workspace.codebook[column])
            options.append((column, type_icon("type", key), VARIABLE_TYPES[key][3]))
        return options

    def populate_cost_fields(self):
        self.costs.set_options(self.variable_choices([name for name in self.variables.selected()
                                                       if name in self.workspace.codebook]))

    def outcome_changed(self):
        c = self.outcome.currentData()
        selected = self.positive.currentData() if c == self.positive.property("outcome") else None
        self.positive.setProperty("outcome", c)
        self.positive.clear()
        self.positive.addItem("请选择事件类别", None)
        if c in self.workspace.data:
            values = sorted(self.workspace.data[c].dropna().astype(str).unique())
            if len(values) == 2:
                for value in values:
                    self.positive.addItem(value, value)
        self.positive.setCurrentIndex(max(0, self.positive.findData(selected)))
        self.unit.setText(self.workspace.codebook.get(c, {}).get("unit", ""))

    def method_changed(self):
        kind = self.manual_method
        method = METHODS.get(kind)
        roles = set(method.roles) if method else set()
        if not self.practice_mode:
            guide_button(self.manual_run_button,method is not None)
        self.manual_form.setVisible(method is not None)
        self.manual_method_title.setText(method_path(kind) if method else "")
        self.manual_scale.setVisible(kind in SCALE_METHODS)
        self.method_help.setText(method.help if method else "")
        hint = design_hint(kind) if method and not self.practice_mode else ""
        self.manual_design_hint.setText(hint)
        self.manual_design_hint.setVisible(bool(hint))
        self.add_manual_button.setEnabled(method is not None)
        self.manual_run_button.setEnabled(method is not None)
        if method and kind in CLASSIFICATION_ONLY:
            self.task_type.setCurrentIndex(self.task_type.findData("classification"))
            roles.discard("task")
            self.method_help.setText(method.help + " 此算法使用分类任务。")
        self.configure_advanced_parameters()
        if method and kind.startswith("ml_") and kind not in {"ml_svm", "ml_logistic"}:
            roles.discard("penalty")
        if kind == "rwg":
            roles.discard("reference")
            roles.add("scale_points")
        if kind in ALPHA_METHODS:
            roles.add("alpha")
        if method and (kind in SEED_METHODS or kind.startswith("ml_")):
            roles.add("seed")
        manual_outcome = method and kind not in SUMMARY_METHODS and needs_outcome(kind)
        if manual_outcome:
            roles.update({"outcome", "unit"})
        for role, widget in self.manual_fields.items():
            visible = role in roles
            self.form.setRowVisible(widget, visible)
            if visible:
                minimum, maximum = selection_limits(kind, role)
                status = "必选" if minimum else "选填"
                if isinstance(widget, VariableChoice):
                    widget.set_mode(single=maximum == 1, required=bool(minimum))
                    if maximum == 1:
                        status += " 1 项"
                    elif maximum is not None and minimum == maximum:
                        status += f" {minimum} 项"
                    elif maximum is not None:
                        status += f" {minimum}–{maximum} 项"
                    elif minimum:
                        status += f"，至少 {minimum} 项"
                label = variable_label(kind, role)
                field_label = self.form.labelForField(widget)
                field_label.setText(f"{label} · {status}")
                requirement = role_requirement(kind, "cost_variables" if role == "costs" else role,
                                               correlation=self.corr.currentText(), task=self.task_type.currentData())
                field_label.setToolTip(f"可用字段：{REQUIREMENTS[requirement]}")
                widget.setAccessibleName(label)
        for role, (label, widget) in self.parameters.items():
            self.parameters_form.setRowVisible(widget, role in roles)
            self.parameters_form.labelForField(widget).setText(label)
        if kind in {"kmeans", "hierarchical"}:
            self.parameters_form.labelForField(self.components).setText("簇数 · 默认 2")
        self.components.setMinimum(2 if kind in {"kmeans", "hierarchical"} else 1)
        if kind == "dbscan":
            self.parameters_form.labelForField(self.penalty).setText("邻域半径 eps · 默认 1")
        elif kind in {"ml_svm", "ml_logistic"}:
            self.parameters_form.labelForField(self.penalty).setText("正则参数 C · 默认 1")
        if kind in {"permutation", "mediation"}:
            label = "置换次数" if kind == "permutation" else "Bootstrap 次数"
            self.parameters_form.labelForField(self.bootstrap).setText(f"{label} · 默认 500")
        self.populate_fields()
        if not self.practice_mode:
            self.analysis_confirmed.setChecked(False)

    def configure_advanced_parameters(self):
        self.advanced_parameters.configure(self.manual_method, self.task_type.currentData())

    def make_plan(self):
        kind = self.manual_method
        if kind in self.method_browser.blocked:
            raise ValueError(self.method_browser.blocked[kind])
        if kind not in METHODS:
            raise ValueError("请选择类别及可用的分析方法。")
        if self.loaded_manual_plan:
            workspace, data, plan = self.loaded_manual_plan
            if (workspace is self.workspace and data is self.workspace.data and plan.kind == kind
                    and plan.design == self.design.currentData() and plan.chart_color == self.host.chart_color
                    and plan.chart_style == self.host.chart_style
                    and (kind not in LONG_FORM_PAIRING or plan.subject == self.study_pairing_field())):
                return plan
        roles = set(METHODS[kind].roles)
        fields = {}
        for role, widget in self.manual_fields.items():
            if role in roles:
                fields["cost_variables" if role == "costs" else role] = (
                    widget.selected() if isinstance(widget, VariableChoice) else widget.currentData())
        variables = fields.get("variables", [])
        outcome = self.outcome.currentData() if kind not in SUMMARY_METHODS and needs_outcome(kind) else None
        if variables and (kind in SUMMARY_METHODS or not needs_outcome(kind)):
            outcome = variables[0]
        if needs_outcome(kind, variables) and not outcome and kind not in SUMMARY_METHODS:
            raise ValueError("请选择主要变量。")

        parameters = {}
        for role, (name, _) in PLAN_PARAMETERS.items():
            widget = self.parameters[role][1]
            if role in roles and isinstance(widget, (QSpinBox, QDoubleSpinBox)) and self.parameters_form.isRowVisible(widget):
                parameters[name] = widget.value()
        if "order" in roles:
            try:
                order = tuple(int(value) for value in self.arima_order.text().replace("，", ",").split(","))
            except ValueError as exc:
                raise ValueError("请按 p,d,q 填写三个整数，例如 1,0,0。") from exc
            if len(order) != 3:
                raise ValueError("请按 p,d,q 填写三个整数，例如 1,0,0。")
            parameters["order"] = order
        if "weights" in roles:
            try:
                parameters["weights"] = [float(value) for value in self.weights.text().replace("，", ",").split(",") if value.strip()]
            except ValueError as exc:
                raise ValueError("指标权重请用逗号分隔的数字填写，留空使用等权。") from exc
        if kind == "ordinal" and outcome:
            order = [value.strip() for value in self.category_order.text().replace("，", ",").split(",") if value.strip()]
            if not order:
                series = self.workspace.data[outcome]
                ranked = ordered_values(series)
                if ranked is not None:
                    order = list(dict.fromkeys(series.loc[ranked.dropna().sort_values().index].astype(str)))
            parameters["category_order"] = order
        if kind == "rwg":
            parameters["test_value"] = self.scale_points.value()
        plan = AnalysisPlan(kind=kind, outcome=outcome or "", **fields, **parameters,
            categorical_covariates=categorized_covariates(fields.get("covariates", []), self.workspace.codebook),
            subject=self.study_pairing_field() if kind in LONG_FORM_PAIRING else None, design=self.design.currentData(),
            correlation_method=self.corr.currentText() if "corr" in roles else "pearson",
            unit=(self.unit.text().strip() or "未提供") if self.form.isRowVisible(self.outcome) else "未提供",
            alpha=self.alpha.value() if kind in ALPHA_METHODS else .05,
            seed=self.seed.value() if self.parameters_form.isRowVisible(self.seed) else 42,
            positive_class=self.positive.currentData() if "positive" in roles else None,
            task=self.task_type.currentData() if "task" in roles else "classification",
            options=self.advanced_parameters.values(),
            scale_confirmed=self.manual_scale.isChecked(), duplicates_acknowledged=True,
            question=self.saved_direction_text())
        validate_manual_inputs(plan, self.workspace.data)
        return plan

    def load_manual_form(self, plan, *, restore_unlisted=False):
        self.method_browser.select(plan.kind)
        self.select_manual_method(plan.kind)
        self.task_type.setCurrentIndex(self.task_type.findData(plan.task))
        self.corr.setCurrentText(plan.correlation_method)
        self.populate_fields()
        for role in FIELD_ROLES:
            widget = self.manual_fields["costs" if role == "cost_variables" else role]
            value = getattr(plan, role)
            if isinstance(widget, VariableChoice):
                if restore_unlisted:
                    names = list(dict.fromkeys([*value, *(name for name, _, _ in widget.options)]))
                    widget.set_options(self.variable_choices(names))
                widget.set_selected(value)
            else:
                widget.setCurrentIndex(max(0, widget.findData(value)))
        self.positive.setCurrentIndex(max(0, self.positive.findData(plan.positive_class)))
        for role, (_, widget) in self.parameters.items():
            if role in {"task", "corr", "positive"}:
                continue
            key = {"scale_points": "test_value"}.get(role, PLAN_PARAMETERS.get(role, (role, ""))[0])
            value = getattr(plan, key)
            if isinstance(widget, QLineEdit):
                widget.setText(",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value))
            else:
                widget.setValue(int(value) if isinstance(widget, QSpinBox) else value)
        self.manual_scale.setChecked(plan.scale_confirmed)
        self.advanced_parameters.set_values(plan.options)
        self.manual_inputs_changed()
        self.loaded_manual_plan = (self.workspace, self.workspace.data, plan)


class AnalysisPanel(ManualAnalysisMixin, WorkPanel):
    def __init__(self, host, *, show_selection=True):
        super().__init__(host)
        self.dataset_id = None
        self.workspace = Workspace()
        self.active_dataset_info = None
        self.options = None
        self.scheduled_steps = []
        self.adopted_proposal = None
        self.run_directory = None
        self.exploration = None
        self.pairing_field = None
        self.explore_review = None
        self.explore_cases = {}
        self.explore_config = None
        self.explore_directions = []
        self.direction_source = ""
        self.custom_evidence = {}
        self.withdrawn_evidence = set()
        self.selected_evidence = None
        self.result_review_context = None
        self.result_review_view = None
        self.selection_allowed = show_selection
        self.analysis_steps = []
        steps = QHBoxLayout()
        steps.setContentsMargins(18, 10, 18, 0)
        for index, name in enumerate(("选择数据", "初步探索", "确定方案", "分析结果")):
            step = button(name, lambda _,target=index:self.navigate_analysis(target))
            step.setFixedHeight(34)
            steps.addWidget(step, 1)
            self.analysis_steps.append(step)
        self.layout().addLayout(steps)
        self.analysis_steps[0].setVisible(show_selection)
        self.add_stack()
        self.build_selection()
        self.build_exploration()
        self.build_planning()
        self.build_results()
        self.set_analysis_stage(0)

    def build_selection(self):
        widget, layout = page("选择数据", "选择要分析的数据集，然后查看初步探索。")
        self.analysis_dataset = QComboBox()
        self.analysis_dataset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.analysis_dataset.setMinimumContentsLength(16)
        layout.addWidget(self.analysis_dataset)
        self.selection_button = button("开始初步探索", self.select_dataset, True)
        layout.addWidget(self.selection_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.analysis_dataset.currentIndexChanged.connect(lambda: self.selection_button.setEnabled(bool(self.analysis_dataset.currentData())))
        layout.addStretch()
        self.stack.addWidget(widget)
        self.refresh_selection()

    def refresh_selection(self):
        selected = self.dataset_id or self.analysis_dataset.currentData()
        self.analysis_dataset.clear()
        self.analysis_dataset.addItem("请选择数据集", None)
        for entry in self.store.datasets():
            self.analysis_dataset.addItem(f"{entry['name']} · {entry['rows']:,} 行", self.store.key(entry))
        self.analysis_dataset.setCurrentIndex(max(0, self.analysis_dataset.findData(selected)))
        self.selection_button.setEnabled(bool(self.analysis_dataset.currentData()))

    def select_dataset(self):
        identifier = self.analysis_dataset.currentData()
        if identifier:
            self.host.bind_analysis(self, identifier)

    def activate_dataset(self, entry):
        workspace, info = self.store.load(entry["id"])
        workspace.confirmed = True
        workspace.source = info["name"]
        self.exploration = explore(workspace.data, workspace.codebook)
        self.exploration_chosen = False
        self.explore_snapshot = (workspace.data, {name: info.copy() for name, info in workspace.codebook.items()})
        self.explore_review = None
        self.explore_cases = {}
        self.explore_audit_view.set_cases({}, reset=True)
        self.explore_config = None
        self.explore_directions = []
        self.direction_source = ""
        self.custom_evidence = {}
        self.withdrawn_evidence = set()
        self.selected_evidence = None
        self.saved_explore_directions.clear()
        for column, field in workspace.codebook.items():
            if field.get("level") != "日期时间" and calendar_category(column, field):
                field.update(level="定类", answer_kind="单选", level_manual=True,
                             answer_kind_manual=True, variable_type="nominal")
        dataset_frame = workspace.data
        workspace.data = labeled_frame(workspace.data, workspace.codebook, nominal_only=True)
        self.dataset_id = self.store.key(info)
        self.workspace, self.active_dataset_info = workspace, info
        self.scheduled_steps = []
        self.pairing_field = None
        self.set_quality_issues(self.exploration["duplicate_groups"], self.exploration["counts"][2])
        self.scale_confirmed.setChecked(False)
        self.design.setCurrentIndex(max(0,self.design.findData(info.get("sample_type","unknown"))))
        self.sample_type_changed()
        self.design.setToolTip("")
        self.update_saved_directions_view()
        self.manual_inputs_changed()
        self.planning_tabs.setCurrentWidget(self.proposal_tabs)
        self.proposal_tabs.setCurrentIndex(0)
        self.invalidate()
        self.refresh()
        self.explore_variables.key = None
        data_table = labeled_frame(dataset_frame, workspace.codebook)
        variable_table = dictionary_frame(dataset_frame, workspace.codebook)
        for data_view, variable_view in ((self.explore_data_view, self.explore_variables_view),
                                         (self.planning_data_view, self.planning_variables_view)):
            fill_table(data_view, data_table)
            fill_table(variable_view, variable_table)
            self.explore_variables.bind(data_view, dataset_frame.columns, columns=True)
            self.explore_variables.bind(variable_view, dataset_frame.columns)
        for label, total in zip(self.explore_counts, self.exploration["counts"]):
            label.setText(f"{total:,}")
        self.refresh_exploration_charts()
        self.explore_tabs.setCurrentIndex(1 if self.exploration["charts"]["distribution"] else 0)
        self.explore_button.setEnabled(bool(self.exploration["evidence"]))
        self.render_exploration()
        self.set_analysis_stage(1)

    def set_analysis_stage(self, index):
        if index and self.dataset_id is None:return
        if index==3 and self.run_directory is None:return
        self.stack.setCurrentIndex(index)
        if index==0 and self.selection_allowed:
            self.refresh_selection()
        for i, step in enumerate(self.analysis_steps):
            unlocked = (self.selection_allowed if i==0 else
                        self.dataset_id is not None if i<3 else self.run_directory is not None)
            update_step_button(step, active=i==index, available=abs(i-index)==1 and unlocked)
            guide_button(step, i==index+1 and unlocked)

    def navigate_analysis(self, index):
        if not self.busy and self.analysis_steps[index].isEnabled():
            if index==2:
                self.remind_once("explore",self.explore_config or getattr(self,"exploration_chosen",False),
                                 "可选：在初步探索中选择模型复核统计依据。继续后可随时返回补做。")
            self.set_analysis_stage(index)

    def hide_dataset_selection(self):
        self.selection_allowed = False
        self.analysis_steps[0].hide()
        self.set_analysis_stage(max(1, self.stack.currentIndex()))

    def guard(self, confirmed=False):
        if self.workspace.data.empty:
            self.notify("请先选择要分析的数据集。")
            return False
        return True

    def invalidate(self, *, reason="数据已更新。"):
        self.options = None
        self.adopted_proposal = None
        self.scheduled_steps = [replace(item, source="自主分析") for item in self.scheduled_steps if item.proposal is None]
        if hasattr(self, "proposal_report"):
            self.render_study_proposal()
            self.refresh_scheduled_steps()
        if hasattr(self, "result_tabs"):
            with QSignalBlocker(self.result_step_picker):
                self.result_step_picker.clear()
            self.result_step_picker.hide()
            self.result_steps = []
            self.clear_result_tabs()
            self.result_text.setPlainText(f"{reason} 请重新确认分析方案后生成结果。")
            self.review_conclusion_button.setEnabled(False)
        self.result_review_context = None
        self.result_review_view = None
        self.final_model_review = None
        self.run_directory = None

    def refresh(self):
        df = self.workspace.data
        if not df.empty:self.workspace.codebook=infer_dictionary(df,self.workspace.codebook)
        self.populate_fields()
        self.analysis_confirmed.setChecked(False)

    def build_exploration(self):
        w, l = page("初步探索")
        overview=QHBoxLayout()
        self.explore_counts=[]
        for caption in ("记录数","变量数","缺失单元格","完全重复记录"):
            card=QWidget();card.setObjectName("flowCard")
            card_layout=QVBoxLayout(card);card_layout.setContentsMargins(12,8,12,8);card_layout.setSpacing(2)
            label=QLabel(caption);label.setObjectName("muted");label.setWordWrap(True)
            value=QLabel();value.setObjectName("summaryValue")
            card_layout.addWidget(label);card_layout.addWidget(value)
            self.explore_counts.append(value);overview.addWidget(card,1)
        l.addLayout(overview)
        heading = QHBoxLayout()
        self.more_evidence = QCheckBox("显示更多统计依据")
        self.more_evidence.toggled.connect(self.render_exploration)
        heading.addWidget(self.more_evidence)
        heading.addStretch()
        self.explore_button = processing_button("生成初步探索", self.host.model,
                                                self.show_local_exploration, self.generate_exploration)
        self.explore_button.setEnabled(False)
        heading.addWidget(self.explore_button)
        l.addLayout(heading)
        self.explore_tabs=QTabWidget()
        self.explore_sections={}
        for key,name in (("quality","数据质量"),("distribution","变量分布"),("relationships","变量关系")):
            section=ExplorationSection()
            section.report.evidence_selected.connect(self.select_exploration_evidence)
            section.report.evidence_activated.connect(self.locate_exploration_evidence)
            self.explore_sections[key]=section
            self.explore_tabs.addTab(section,name)
        self.build_quality_issues()
        self.explore_audit_view = ExplorationAuditView(
            self.resolve_exploration_cases, self.edit_exploration_case, self.locate_exploration_evidence)
        self.corrections_tab = self.explore_tabs.addTab(self.explore_audit_view, "待复核单")
        self.explore_tabs.setTabVisible(self.corrections_tab, False)
        self.explore_variables = LinkedVariables()
        self.explore_data_view = table(pd.DataFrame())
        self.explore_variables_view = table(pd.DataFrame())
        self.explore_table_tabs = QTabBar()
        self.explore_table_tabs.setAccessibleName("数据集表格")
        self.explore_table_tabs.setExpanding(False)
        self.explore_table_tabs.setDrawBase(False)
        # 隐藏的空页签表示当前显示左侧的探索页面。
        self.explore_table_tabs.addTab("")
        self.explore_table_pages = {}
        for view, caption in ((self.explore_data_view, "数据表"), (self.explore_variables_view, "变量表")):
            right_index = self.explore_table_tabs.addTab(caption)
            page_index = self.explore_tabs.addTab(view, caption)
            self.explore_tabs.setTabVisible(page_index, False)
            self.explore_table_pages[right_index] = page_index
        self.explore_table_tabs.setTabVisible(0, False)
        self.explore_tabs.setCornerWidget(self.explore_table_tabs, Qt.Corner.TopRightCorner)
        self.explore_table_tabs.currentChanged.connect(self.select_exploration_table)
        self.explore_tabs.currentChanged.connect(self.sync_exploration_tabs)
        self.sync_exploration_tabs(self.explore_tabs.currentIndex())
        l.addWidget(self.explore_tabs,1)
        self.stack.addWidget(w)

    def select_exploration_table(self, index):
        if index in self.explore_table_pages:
            self.explore_tabs.setCurrentIndex(self.explore_table_pages[index])

    def build_quality_issues(self):
        section = self.explore_sections["quality"]
        self.quality_edit_button = button("返回编辑数据集", lambda: self.host.return_analysis_to_editor(self))
        section.chart_footer.addWidget(self.quality_edit_button, alignment=Qt.AlignmentFlag.AlignBottom)
        self.quality_edit_button.hide()
        self.quality_issues = QWidget()
        self.quality_issues.setObjectName("flowCard")
        layout = QVBoxLayout(self.quality_issues)
        layout.setContentsMargins(10, 8, 10, 8)
        self.duplicate_table = table(pd.DataFrame(), expand_cells=False)
        self.duplicate_table.setMinimumHeight(90)
        self.duplicate_table.setMaximumHeight(215)
        self.duplicate_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.duplicate_table.doubleClicked.connect(self.locate_duplicate_cell)
        layout.addWidget(self.duplicate_table)
        self.duplicate_footer = QHBoxLayout()
        self.duplicate_caption = QLabel()
        self.duplicate_caption.setWordWrap(True)
        self.duplicate_footer.addWidget(self.duplicate_caption, 1)
        layout.addLayout(self.duplicate_footer)
        section.layout().addWidget(self.quality_issues)
        self.quality_issues.hide()

    def set_quality_issues(self, groups, missing):
        rows = [(index, group[0], duplicate) for index, group in enumerate(groups, 1) for duplicate in group[1:]]
        fill_table(self.duplicate_table, pd.DataFrame(rows, columns=["组", "首行位置", "重复行位置"]))
        self.duplicate_caption.setText(f"检测到 {len(rows):,} 条完全重复记录。双击行号可定位。")
        self.quality_issues.setVisible(bool(rows))
        footer = self.explore_sections["quality"].chart_footer if missing else self.duplicate_footer
        if footer.indexOf(self.quality_edit_button) == -1:
            footer.addWidget(self.quality_edit_button, alignment=Qt.AlignmentFlag.AlignBottom)
        self.quality_edit_button.setVisible(bool(rows or missing))

    def locate_duplicate_cell(self, index):
        if not index.isValid() or index.column() == 0:
            return
        row_number = int(self.duplicate_table.model().frame.iat[index.row(), index.column()])
        self.explore_tabs.setCurrentWidget(self.explore_data_view)
        cell = self.explore_data_view.model().index(row_number - 1, 0)
        self.explore_data_view.setCurrentIndex(cell)
        self.explore_data_view.selectionModel().select(
            cell, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        self.explore_data_view.scrollTo(cell, QAbstractItemView.ScrollHint.PositionAtCenter)
        self.explore_data_view.setFocus()

    def sync_exploration_tabs(self, page_index):
        right_index = next((index for index, page in self.explore_table_pages.items() if page == page_index), 0)
        with QSignalBlocker(self.explore_table_tabs):
            self.explore_table_tabs.setCurrentIndex(right_index)
        if right_index:
            self.explore_variables.restore(self.explore_tabs.widget(page_index))

    def show_local_exploration(self):
        if self.busy:
            return
        self.record_activity("初步探索","本机处理")
        self.exploration_chosen = True
        self.explore_review = None
        self.explore_config = None
        self.explore_tabs.setTabVisible(self.corrections_tab, False)
        if self.explore_tabs.currentIndex() == self.corrections_tab:
            self.explore_tabs.setCurrentIndex(0)
        self.render_exploration()

    def generate_exploration(self, config):
        if self.busy or not self.exploration or not self.exploration["evidence"]:
            return
        if not self.model_consent(config, exploration=True):
            return
        self.explore_config = config
        self.explore_tabs.setTabVisible(self.corrections_tab, True)
        self.request_exploration_review()

    def refresh_exploration_charts(self):
        for key, section in self.explore_sections.items():
            section.set_charts(self.exploration["charts"][key])

    def request_exploration_review(self):
        summary = self.exploration
        config = self.explore_config
        if not config or not summary["evidence"]:
            return
        frame, book = self.explore_snapshot

        def review_data():
            checks = verify_exploration(summary, frame, book)
            try:
                review = model_exploration(summary, config, checks)
                return review, checks, ""
            except Exception:
                if not any(check.differs for check in checks.values()):
                    raise
                return ExplorationReview(findings=[]), checks, "模型复核未完成。可先查看本机独立复算发现的差异。"

        def done(result):
            if summary is not self.exploration:
                return
            review, checks, message = result
            self.record_activity("模型复核",{"模型":config.label or config.model,"复核内容":review.model_dump(),"完成情况":message or "已完成"})
            self.explore_review = review
            issues = {issue.evidence_id: issue for issue in reversed(review.issues)}
            before = self.disputed_exploration_evidence()
            for fact in summary["evidence"]:
                identifier = fact["id"]
                check = checks.get(identifier)
                if check and not check.differs:
                    continue
                issue = issues.get(identifier)
                case = self.explore_cases.get(identifier)
                if (issue or (check and check.differs)) and case is None:
                    self.explore_cases[identifier] = ExplorationCase(fact, check, issue)
                elif case is not None and not case.decision and issue:
                    self.explore_cases[identifier] = replace(case, issue=issue)
            self.explore_audit_view.set_cases(self.explore_cases)
            newly_pending = self.disputed_exploration_evidence() - before
            if newly_pending:
                self.conclusions_changed(newly_pending)
            else:
                self.render_exploration()
            self.explore_tabs.setCurrentIndex(self.corrections_tab)
            if message:
                self.notify(message)

        self.execute(review_data, done, f"{config.model} · 统计复核")

    def resolve_exploration_cases(self, identifiers, decision):
        if self.busy or self.exploration is None:
            return
        cases = self.explore_cases.copy()
        summary = self.exploration
        current_evidence = {fact["id"]: fact for fact in summary["evidence"]}
        resolved, changed = set(), set()
        for identifier in dict.fromkeys(identifiers):
            case = cases.get(identifier)
            current = current_evidence.get(identifier)
            if case is None or current is None or not case.can_resolve(decision):
                continue
            replacement = None
            if decision == "采用复算结果":
                replacement = case.check.replacement
            elif decision == "保留本机结果":
                replacement = case.fact
            else:
                self.withdrawn_evidence.add(identifier)
                replacement = dict(current, review_status="已撤下")
            disputed = decision == "保留本机结果" and case.check and case.check.differs
            if replacement is not None:
                status = ("已撤下" if decision == "撤下此依据" else
                          f"{decision}（原值与独立复算仍有差异）" if disputed else decision)
                replacement = dict(replacement, review_status=status)
                if case.edited_rationale:
                    replacement["review_note"] = case.edited_rationale
            if decision == "撤下此依据" or current.get("metrics") != replacement.get("metrics") or disputed:
                changed.add(identifier)
            cases[identifier] = replace(case, decision=decision)
            summary = revise_evidence(summary, current, replacement)
            resolved.add(identifier)
        if not resolved:
            return
        self.record_activity("依据复核",{"处理":decision,"依据":sorted(resolved)})
        self.explore_cases = cases
        self.exploration = summary
        self.explore_audit_view.clear_checks(resolved)
        self.refresh_exploration_charts()
        self.conclusions_changed(changed)

    def edit_exploration_case(self, identifier):
        if self.busy or identifier not in self.explore_cases:
            return
        case = self.explore_cases[identifier]
        if not case.issue:
            return
        note, accepted = QInputDialog.getMultiLineText(
            self, "编辑模型判断", "修改判断依据。下次生成研究方向时可使用已认可的修订内容。",
            case.edited_rationale or case.issue.rationale)
        note = note.strip()
        if not accepted or not note:
            return
        if len(note) > 420:
            return self.notify("判断依据最多可填写 420 个字符。")
        self.record_activity("编辑模型判断",{"依据":identifier,"修订内容":note})
        self.explore_cases[identifier] = replace(case, edited_rationale=note)
        self.exploration = dict(self.exploration, evidence=[
            dict(fact, review_note=note) if fact["id"] == identifier else fact
            for fact in self.exploration["evidence"]
        ])
        self.conclusions_changed({identifier})

    def conclusions_changed(self, identifiers):
        if identifiers:
            self.remove_disputed_directions(identifiers)
        self.explore_directions = []
        self.direction_source = ""
        self.invalidate(reason="研究依据已调整。")
        self.analysis_confirmed.setChecked(False)
        self.set_analysis_stage(self.stack.currentIndex())
        self.explore_audit_view.set_cases(self.explore_cases)
        self.explore_button.setEnabled(bool(self.exploration["evidence"]))
        self.render_exploration()

    def exploration_evidence(self, identifier):
        if identifier in self.custom_evidence:
            return self.custom_evidence[identifier]
        fact = next((fact for fact in self.exploration["evidence"] if fact["id"] == identifier), None)
        if fact is not None:
            return fact
        case = self.explore_cases.get(identifier)
        if case is not None and case.decision == "撤下此依据":
            return dict(case.fact, chart=None, review_status="已撤下")

    def select_exploration_evidence(self, identifier):
        fact = self.exploration_evidence(identifier)
        if fact is None:
            return
        self.selected_evidence = identifier
        if fact["kind"] != "custom":
            section = self.evidence_section(fact["kind"])
            if identifier not in section.report.evidence_blocks:
                self.render_exploration_sections()
        self.sync_evidence_selection()

    def locate_exploration_evidence(self, identifier):
        self.select_exploration_evidence(identifier)
        fact = self.exploration_evidence(identifier)
        if fact is not None and fact["kind"] != "custom":
            section = self.evidence_section(fact["kind"])
            self.set_analysis_stage(1)
            self.explore_tabs.setCurrentWidget(section)
            section.report.highlight(identifier, reveal=True)

    def evidence_section(self, kind):
        return next(self.explore_sections[key] for key, groups in EXPLORATION_GROUPS.items()
                    if any(kind in kinds for _, kinds in groups))

    def sync_evidence_selection(self):
        for section in self.explore_sections.values():
            section.report.highlight(self.selected_evidence)
        self.explore_evidence_report.highlight(self.selected_evidence)
        self.temporary_evidence_report.highlight(self.selected_evidence)
        self.update_conclusion_buttons()
        fact = self.exploration_evidence(self.selected_evidence)
        if fact and fact["kind"] not in {"quality", "missing", "custom"}:
            self.evidence_section(fact["kind"]).select_chart(fact.get("chart"))

    def render_exploration_sections(self):
        summary = self.exploration
        facts = summary["evidence"]
        review = self.explore_review
        highlights = set(review.findings) if review else set()
        selected = self.exploration_evidence(self.selected_evidence)
        more = False
        for section, groups in EXPLORATION_GROUPS.items():
            report, footer = [], []
            for heading, kinds in groups:
                entries = [fact for fact in facts if fact["kind"] in kinds]
                if selected and selected["kind"] in kinds and selected.get("review_status") == "已撤下":
                    entries.append(selected)
                if not entries:
                    continue
                ordered = sorted(entries, key=lambda fact: fact["id"])
                more |= len(ordered) > 3
                if self.more_evidence.isChecked():
                    visible = ordered
                else:
                    prioritized = sorted(ordered, key=lambda fact: (
                        not (fact["kind"] == "quality" and fact["fields"]), fact["id"] not in highlights))
                    ids = {fact["id"] for fact in prioritized[:3]} | {self.selected_evidence}
                    visible = [fact for fact in ordered if fact["id"] in ids]
                report.append((heading, visible))
            if not report:
                empty={"quality":"本次检查未发现缺失、完全重复或已识别的时间编码问题。",
                       "distribution":"当前变量缺少可汇总的有效值或明确类型。",
                       "relationships":"当前样本未达到展示变量关系或分组差异的条件。"}
                withdrew = any(case.decision == "撤下此依据" for case in self.explore_cases.values()
                               if any(case.fact["kind"] in kinds for _, kinds in groups))
                footer.append("相应统计依据已在复核中撤下。" if withdrew else empty[section])
            if section == "relationships":
                footer.append(summary["note"])
            self.explore_sections[section].report.set_entries(report, footer)
        self.more_evidence.setVisible(more)
        self.sync_evidence_selection()

    def disputed_exploration_evidence(self):
        return {key for key, case in self.explore_cases.items() if not case.decision}

    def accepted_evidence(self):
        unavailable = self.disputed_exploration_evidence() | self.withdrawn_evidence
        facts = (self.exploration or {}).get("evidence", [])
        return [fact for fact in (*facts, *self.custom_evidence.values()) if fact["id"] not in unavailable]

    def render_conclusions(self):
        accepted = self.accepted_evidence()
        temporary = [fact for key in sorted(self.withdrawn_evidence)
                     if (fact := self.exploration_evidence(key)) is not None]
        self.explore_evidence_report.set_entries([(None, accepted)], [] if accepted else ["暂无认可依据。"])
        self.temporary_evidence_report.set_entries([(None, temporary)])
        self.temporary_evidence_page.setCurrentIndex(int(bool(temporary)))
        self.conclusion_tabs.setTabText(0, f"认可依据 ({len(accepted)})")
        self.conclusion_tabs.setTabText(1, f"临时站 ({len(temporary)})")
        self.generate_direction_button.setEnabled(bool(accepted))
        self.update_conclusion_buttons()

    def update_conclusion_buttons(self, *_):
        temporary = self.conclusion_tabs.currentIndex() == 1
        self.withdraw_evidence_button.setVisible(not temporary)
        self.restore_evidence_button.setVisible(temporary)
        self.withdraw_evidence_button.setEnabled(self.selected_evidence in self.explore_evidence_report.evidence_blocks)
        self.restore_evidence_button.setEnabled(self.selected_evidence in self.temporary_evidence_report.evidence_blocks)

    def select_conclusion_citation(self, identifier):
        self.conclusion_tabs.setCurrentIndex(0)
        self.select_exploration_evidence(identifier)
        self.explore_evidence_report.highlight(identifier, reveal=True)

    def add_custom_evidence(self):
        if self.busy or self.exploration is None:
            return
        text, ok = QInputDialog.getMultiLineText(self, "自定义依据", "依据内容")
        text = text.strip()
        if not ok or not text:
            return
        if len(text) > 600:
            return self.notify("每条自定义依据最多 600 个字符。")
        key = f"U{len(self.custom_evidence) + 1:03d}"
        self.custom_evidence[key] = {"id": key, "kind": "custom", "fields": [], "text": text,
                                     "method": "用户添加"}
        self.record_activity("添加依据",self.custom_evidence[key])
        self.selected_evidence = key
        self.conclusion_tabs.setCurrentIndex(0)
        self.conclusions_changed(set())

    def withdraw_conclusion_evidence(self):
        key = self.selected_evidence
        if not self.busy and key in self.explore_evidence_report.evidence_blocks:
            self.record_activity("撤下依据",key)
            self.withdrawn_evidence.add(key)
            self.conclusions_changed({key})

    def restore_conclusion_evidence(self):
        key = self.selected_evidence
        if self.busy or key not in self.withdrawn_evidence:
            return
        self.record_activity("恢复依据",key)
        self.withdrawn_evidence.remove(key)
        case = self.explore_cases.get(key)
        if case and case.decision == "撤下此依据":
            self.explore_cases[key] = replace(case, decision="已恢复依据")
            self.exploration = dict(self.exploration, evidence=[
                dict(fact, review_status="已恢复依据") if fact["id"] == key else fact
                for fact in self.exploration["evidence"]])
        self.conclusions_changed(set())

    def generate_local_directions(self):
        if not self.busy:
            self.set_research_directions(local_research_directions(self.accepted_evidence()), "本机建议")

    def generate_model_directions(self, config):
        facts = self.accepted_evidence()
        if self.busy or not facts or not self.model_consent(config, directions=True):
            return
        snapshot = self.explore_snapshot

        def done(result):
            if snapshot is self.explore_snapshot and facts == self.accepted_evidence():
                self.set_research_directions(result, config.label or config.model)

        self.execute(lambda: model_research_directions(facts, config), done, f"{config.model} · 生成研究方向")

    def set_research_directions(self, directions, source):
        self.record_activity("生成研究方向",{"来源":source,"方向":[item.model_dump() for item in directions]})
        self.explore_directions, self.direction_source = directions, source
        self.render_exploration()
        self.show_study_design()

    def render_exploration(self):
        if self.exploration is None:
            return
        self.render_exploration_sections()
        self.render_conclusions()
        prior = self.explore_direction.currentData()
        self.explore_direction.blockSignals(True)
        self.explore_direction.clear()
        for index, item in enumerate(self.explore_directions, 1):
            self.explore_direction.addItem(f"{index}. {item.question}", item.question)
        index = self.explore_direction.findData(prior)
        if index >= 0:
            self.explore_direction.setCurrentIndex(index)
        self.explore_direction.blockSignals(False)
        self.use_explore_direction_button.setEnabled(bool(self.explore_directions))
        self.explore_tabs.setTabVisible(self.corrections_tab, self.explore_config is not None)
        self.render_exploration_direction(self.explore_direction.currentIndex())

    def render_exploration_direction(self, index):
        if not 0 <= index < len(self.explore_directions):
            self.explore_direction_report.clear()
            return
        direction = self.explore_directions[index]
        ids = "、".join(f'<a href="evidence:{escape(key)}">{escape(key)}</a>' for key in direction.evidence_ids)
        rationale = f"<p><b>解读</b> {escape(direction.rationale)}</p>" if direction.rationale else ""
        self.explore_direction_report.setHtml(
            f"<h3>{escape(self.direction_source)}</h3>"
            f"<h4>{escape(direction.question)}</h4>{rationale}"
            f"<p><b>依据</b> {ids}</p>"
            f"<p><b>下一步</b> {escape(direction.next_step)}</p>"
            f"<p><b>待核对</b> {escape(direction.check)}</p>")

    def use_exploration_direction(self):
        index = self.explore_direction.currentIndex()
        if index >= 0:
            item = self.explore_directions[index]
            self.add_saved_direction(item.question, item.evidence_ids)

    def saved_direction_items(self):
        return [self.saved_explore_directions.item(row) for row in range(self.saved_explore_directions.count())]

    def saved_direction_text(self):
        return "\n\n".join(item.text() for item in self.saved_direction_items())

    def saved_directions_changed(self):
        self.record_activity("更新已添加的研究方向",self.saved_direction_text() or "已清空")
        self.update_saved_directions_view()
        self.planning_text_changed()
        self.manual_inputs_changed()

    def update_saved_directions_view(self):
        selected = self.saved_explore_directions.currentRow() >= 0
        self.edit_saved_direction_button.setEnabled(selected)
        self.remove_saved_direction_button.setEnabled(selected)

    def add_saved_direction(self, text, evidence_ids=()):
        rows = self.saved_explore_directions
        if duplicates := rows.findItems(text, Qt.MatchFlag.MatchExactly):
            rows.setCurrentItem(duplicates[0])
            return
        item = QListWidgetItem(text)
        item.setData(Qt.ItemDataRole.UserRole, list(evidence_ids))
        rows.addItem(item)
        rows.setCurrentItem(item)
        self.saved_directions_changed()

    def edit_saved_direction(self, *, add=False):
        item = None if add else self.saved_explore_directions.currentItem()
        if not add and item is None:
            return
        title = "自定义研究方向" if add else "编辑研究方向"
        text, accepted = QInputDialog.getMultiLineText(self, title, "研究问题", item.text() if item else "")
        text = text.strip()
        if not accepted or not text:
            return
        if add:
            self.add_saved_direction(text)
        else:
            item.setText(text)
            item.setData(Qt.ItemDataRole.UserRole, [])
            self.saved_directions_changed()

    def remove_saved_direction(self):
        self.saved_explore_directions.takeItem(self.saved_explore_directions.currentRow())
        self.saved_directions_changed()

    def remove_disputed_directions(self, identifiers):
        previous = self.saved_direction_text()
        rows = self.saved_explore_directions
        for index in reversed(range(rows.count())):
            if not identifiers.isdisjoint(rows.item(index).data(Qt.ItemDataRole.UserRole)):
                rows.takeItem(index)
        if self.saved_direction_text() != previous:
            self.saved_directions_changed()
            return True
        return False

    def build_planning(self):
        w, layout = page("确定方案")
        self.planning_tabs = QTabWidget()
        layout.addWidget(self.planning_tabs, 1)
        self.build_proposal_tabs()
        self.build_queue_planning()
        self.build_manual_planning()
        self.planning_tabs.addTab(self.manual_planning, "自主分析")
        self.planning_tabs.addTab(self.queue_planning, "执行清单")
        self.planning_data_view = table(pd.DataFrame())
        self.planning_variables_view = table(pd.DataFrame())
        views = (self.planning_data_view, self.planning_variables_view)
        self.planning_tables = QTabBar()
        self.planning_tables.setAccessibleName("对照数据集")
        self.planning_tables.setExpanding(False)
        self.planning_tables.setDrawBase(False)
        self.planning_tables.addTab("")
        for view, label in zip(views, ("数据表", "变量表")):
            view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectColumns if view is views[0]
                                      else QAbstractItemView.SelectionBehavior.SelectRows)
            index = self.planning_tabs.addTab(view, label)
            self.planning_tabs.setTabVisible(index, False)
            self.planning_tables.addTab(label)
        self.planning_tables.setTabVisible(0, False)
        self.planning_tabs.setCornerWidget(self.planning_tables, Qt.Corner.TopRightCorner)
        self.planning_tables.currentChanged.connect(
            lambda index: self.planning_tabs.setCurrentWidget(views[index - 1]) if index > 0 else None)

        def sync_tables(index):
            view = self.planning_tabs.widget(index)
            with QSignalBlocker(self.planning_tables):
                self.planning_tables.setCurrentIndex(views.index(view) + 1 if view in views else 0)
            if view in views:
                self.explore_variables.restore(view)

        self.planning_tabs.currentChanged.connect(sync_tables)
        sync_tables(self.planning_tabs.currentIndex())
        self.stack.addWidget(w)
        self.render_study_proposal()
        self.refresh_scheduled_steps()
        self.method_changed()
        self.manual_inputs_changed()

    def build_proposal_tabs(self):
        self.proposal_tabs = QTabWidget()
        self.planning_tabs.addTab(self.proposal_tabs, "生成方案")
        study_design = QWidget()
        study_layout = QVBoxLayout(study_design)
        study_layout.setContentsMargins(14, 14, 14, 14)
        study_layout.setSpacing(10)
        self.design = QComboBox()
        for key, label in DESIGN_LABELS.items():
            self.design.addItem(label, key)
        self.design.setParent(study_design)
        self.design.hide()
        self.build_study_directions(study_layout)
        self.proposal_tabs.addTab(study_design, "研究设计")
        self.proposal_report = QTextBrowser()
        self.proposal_report.setOpenLinks(False)
        self.proposal_report.anchorClicked.connect(self.open_plan_evidence)
        self.proposal_details = QWidget()
        details_layout = QVBoxLayout(self.proposal_details)
        actions = QHBoxLayout()
        self.adopt_plan_button = button("采用方案", self.adopt_option, True)
        actions.addWidget(self.adopt_plan_button)
        actions.addWidget(button("自行设定", self.choose_manual_planning))
        actions.addStretch()
        details_layout.addLayout(actions)
        details_layout.addWidget(self.proposal_report, 1)
        self.proposal_tabs.addTab(self.proposal_details, "方案详情")

    def build_study_directions(self, direction_layout):
        direction_controls=QHBoxLayout()
        self.generate_direction_button = QPushButton("生成研究方向")
        self.generate_direction_button.setMenu(ProcessingMenu(self.generate_direction_button, self.host.model,
            self.generate_local_directions, self.generate_model_directions, verb="生成"))
        direction_controls.addWidget(self.generate_direction_button)
        self.explore_direction = QComboBox()
        self.explore_direction.setMinimumContentsLength(14)
        self.explore_direction.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.explore_direction.setAccessibleName("选择研究方向")
        self.explore_direction.currentIndexChanged.connect(self.render_exploration_direction)
        direction_controls.addWidget(self.explore_direction, 1)
        self.use_explore_direction_button = QPushButton("添加为研究方向")
        self.use_explore_direction_button.clicked.connect(self.use_exploration_direction)
        direction_controls.addWidget(self.use_explore_direction_button)
        direction_controls.addWidget(button("自定义添加", lambda: self.edit_saved_direction(add=True)))
        direction_layout.addLayout(direction_controls)
        comparison = QSplitter(Qt.Orientation.Horizontal)
        comparison.setChildrenCollapsible(False)
        conclusion = QWidget()
        conclusion_layout = QVBoxLayout(conclusion)
        conclusion_layout.setContentsMargins(0, 0, 0, 0)
        corner = QWidget()
        toolbar = QHBoxLayout(corner)
        toolbar.setContentsMargins(4, 0, 0, 0)
        toolbar.setSpacing(6)
        add_evidence = QPushButton("新增")
        add_menu = QMenu(add_evidence)
        add_menu.addAction("自定义依据", self.add_custom_evidence)
        add_menu.addAction("从临时站恢复", lambda: self.conclusion_tabs.setCurrentIndex(1))
        add_evidence.setMenu(add_menu)
        toolbar.addWidget(add_evidence)
        self.withdraw_evidence_button = button("撤下", self.withdraw_conclusion_evidence)
        self.restore_evidence_button = button("恢复", self.restore_conclusion_evidence)
        toolbar.addWidget(self.withdraw_evidence_button)
        toolbar.addWidget(self.restore_evidence_button)
        self.conclusion_tabs = QTabWidget()
        self.conclusion_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.explore_evidence_report = EvidenceReport()
        self.explore_evidence_report.setAccessibleName("认可的依据")
        self.explore_evidence_report.evidence_selected.connect(self.select_exploration_evidence)
        self.explore_evidence_report.evidence_activated.connect(self.locate_exploration_evidence)
        self.temporary_evidence_report = EvidenceReport()
        self.temporary_evidence_report.evidence_selected.connect(self.select_exploration_evidence)
        self.temporary_evidence_report.evidence_activated.connect(self.locate_exploration_evidence)
        self.temporary_evidence_page = QStackedWidget()
        self.temporary_evidence_empty = TemporaryStationEmpty()
        self.temporary_evidence_page.addWidget(self.temporary_evidence_empty)
        self.temporary_evidence_page.addWidget(self.temporary_evidence_report)
        self.conclusion_tabs.addTab(self.explore_evidence_report, "认可依据")
        self.conclusion_tabs.addTab(self.temporary_evidence_page, "临时站")
        self.conclusion_tabs.currentChanged.connect(self.update_conclusion_buttons)
        conclusion_layout.addWidget(self.conclusion_tabs, 1)
        self.explore_direction_report = QTextBrowser()
        self.explore_direction_report.setAccessibleName("研究方向建议")
        self.explore_direction_report.setOpenLinks(False)
        self.explore_direction_report.anchorClicked.connect(lambda url: self.select_conclusion_citation(url.path()))
        comparison.addWidget(conclusion)
        comparison.addWidget(self.explore_direction_report)
        comparison.setStretchFactor(0, 1)
        comparison.setStretchFactor(1, 1)
        direction_layout.addWidget(comparison, 1)
        saved_panel = QWidget()
        saved_layout = QVBoxLayout(saved_panel)
        saved_layout.setContentsMargins(0, 0, 0, 0)
        saved_actions = QHBoxLayout()
        saved_actions.addWidget(QLabel("已添加的研究方向"))
        saved_actions.addStretch()
        self.edit_saved_direction_button = button("编辑", self.edit_saved_direction)
        self.remove_saved_direction_button = button("移除", self.remove_saved_direction)
        saved_actions.addWidget(self.edit_saved_direction_button)
        saved_actions.addWidget(self.remove_saved_direction_button)
        self.compare_plan_button = button("生成分析方案", self.require_sample_type, True)
        self.compare_plan_menu = ProcessingMenu(self.compare_plan_button, self.host.model,
                                                self.generate_local_options, self.generate_ai_options)
        saved_actions.addWidget(self.compare_plan_button)
        saved_layout.addLayout(saved_actions)
        self.saved_explore_directions = QListWidget()
        self.saved_explore_directions.setAccessibleName("已添加的研究方向")
        self.saved_explore_directions.setMaximumHeight(110)
        self.saved_explore_directions.setWordWrap(True)
        self.saved_explore_directions.currentRowChanged.connect(self.update_saved_directions_view)
        self.saved_explore_directions.itemDoubleClicked.connect(lambda _: self.edit_saved_direction())
        saved_layout.addWidget(self.saved_explore_directions)
        direction_layout.addWidget(saved_panel)
        self.update_saved_directions_view()

    def build_queue_planning(self):
        self.step_history = StepHistory(self.home / PREVIEW_HISTORIES[1][0])
        self.queue_planning = QWidget()
        queue_layout = QVBoxLayout(self.queue_planning)
        queue_actions = QHBoxLayout()
        queue_actions.addWidget(button("添加自主分析", lambda: self.planning_tabs.setCurrentWidget(self.manual_planning)))
        queue_actions.addWidget(button("执行记录", self.show_step_history))
        queue_actions.addStretch()
        queue_layout.addLayout(queue_actions)
        self.plan_queue = AnalysisQueue(lambda: not self.busy)
        self.plan_queue.setObjectName("analysisQueue")
        self.plan_queue.currentRowChanged.connect(self.show_scheduled_step)
        self.plan_queue.reordered.connect(self.reorder_scheduled_steps)
        self.plan_queue.setToolTip("按住并拖动步骤可调整计算和报告顺序")
        self.scheduled_report = QTextBrowser()
        self.scheduled_report.setOpenLinks(False)
        self.scheduled_report.anchorClicked.connect(self.open_plan_evidence)
        steps = QSplitter(Qt.Orientation.Horizontal)
        steps.setChildrenCollapsible(False)
        step_panel = QWidget()
        step_layout = QVBoxLayout(step_panel)
        step_layout.setContentsMargins(0, 0, 3, 0)
        step_layout.addWidget(self.plan_queue, 1)
        self.selection_actions = QWidget()
        selection_layout = QHBoxLayout(self.selection_actions)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        self.execute_step_button = processing_button("执行选中步骤", self.host.model, lambda: self.preview_scheduled_step(),
                                                     self.preview_scheduled_step, True, match_width=True)
        self.remove_plan_step_button = button("移除选中步骤", self.remove_scheduled_step)
        self.load_plan_step_button = button("载入自主分析", self.load_scheduled_step)
        selection_layout.addWidget(self.remove_plan_step_button, 1)
        selection_layout.addWidget(self.load_plan_step_button, 1)
        selection_layout.addWidget(self.execute_step_button, 1)
        self.selection_actions.hide()
        step_layout.addWidget(self.selection_actions)
        steps.addWidget(step_panel)
        steps.addWidget(self.scheduled_report)
        steps.setStretchFactor(0, 2)
        steps.setStretchFactor(1, 3)
        queue_layout.addWidget(steps, 1)
        self.scale_confirmed = QCheckBox("已核实执行清单中题项的计分、方向与适用条件")
        queue_layout.addWidget(self.scale_confirmed)
        self.analysis_confirmed = QCheckBox("已确认执行清单、研究设计和待核实事项")
        self.analysis_confirmed.setToolTip("每一步按该方法所需字段齐全的记录计算。")
        action_bar = QWidget()
        action_bar.setObjectName("flowCard")
        footer = QHBoxLayout(action_bar)
        footer.setContentsMargins(10, 6, 10, 6)
        footer.addWidget(self.analysis_confirmed, 1)
        self.run_button = button("计算最终结果", self.require_sample_type, True)
        self.run_menu = ProcessingMenu(self.run_button, self.host.model, self.compute, self.compute)
        footer.addWidget(self.run_button)
        queue_layout.addWidget(action_bar)

    def planning_context(self):
        items = self.saved_direction_items()
        directions = [item.text() for item in items]
        selected = {key for item in items for key in item.data(Qt.ItemDataRole.UserRole)}
        evidence = []
        for fact in self.accepted_evidence():
            key = fact["id"]
            case = self.explore_cases.get(key)
            entry = {field: fact[field] for field in ("id", "kind", "fields", "text", "method")}
            if case and case.decision:
                entry["decision"] = case.decision
            if fact.get("review_note"):
                entry["review_note"] = fact["review_note"]
            entry["supports_selected_direction"] = key in selected
            evidence.append(entry)
        evidence.sort(key=lambda item: (not item["supports_selected_direction"],
                                        not bool(item.get("decision"))))
        return directions, evidence

    def design_activated(self, _index):
        if self.design.currentData() == "paired":
            self.choose_pairing_field()
        else:
            self.design.setToolTip("")

    def choose_pairing_field(self):
        frame, book = self.workspace.data, self.workspace.codebook
        fields = [column for column in frame if eligible(frame[column], book[column], "subject")]
        if not fields:
            self.notify("配对分析需要能够识别同一对象的字段。请先在编辑数据中将该字段设为「标识」。")
            return False
        previous = fields.index(self.pairing_field) if self.pairing_field in fields else 0
        field, accepted = QInputDialog.getItem(self, "配对设置", "选择同一对象在各条件下共用的标识字段",
                                               fields, previous, False)
        if accepted and field in fields:
            if field != self.pairing_field:
                self.pairing_field = field
                self.planning_text_changed()
            self.design.setToolTip(f"配对标识字段：{field}")
            return True
        return False

    def ensure_pairing(self, kind):
        if self.design.currentData()=="paired" and kind in LONG_FORM_PAIRING and not self.pairing_field:
            return self.choose_pairing_field()
        return True

    def study_pairing_field(self):
        return self.pairing_field if self.design.currentData() == "paired" else None

    def show_study_design(self):
        self.set_analysis_stage(2)
        self.planning_tabs.setCurrentWidget(self.proposal_tabs)
        self.proposal_tabs.setCurrentIndex(0)

    def require_sample_type(self):
        if self.design.currentData() in {"independent", "paired"}:
            return True
        if self.guard():
            self.show_study_design()
            self.notify("该数据集尚未确认样本类型。请从仓库点击「编辑 → 预览保存 → 修改样本类型」，保存后重新打开分析。")
        return False

    def sample_type_changed(self):
        self.method_browser.set_sample_type(self.design.currentData())
        if self.manual_method in self.method_browser.blocked:
            self.manual_method = None
            self.method_browser.tree.setCurrentItem(None)
            self.method_changed()
        has_design = self.design.currentData() in {"independent", "paired"}
        guide_button(self.compare_plan_button)
        guide_button(self.adopt_plan_button)
        guide_button(self.run_button)
        self.compare_plan_button.setMenu(self.compare_plan_menu if has_design else None)
        self.run_button.setMenu(self.run_menu if has_design else None)
        self.planning_text_changed()

    def open_plan_evidence(self, url):
        if not self.busy and url.scheme() == "evidence":
            identifier = url.path()
            if identifier in self.custom_evidence:
                self.show_study_design()
                self.select_conclusion_citation(identifier)
            else:
                self.locate_exploration_evidence(identifier)

    def planning_text_changed(self):
        self.analysis_confirmed.setChecked(False)
        if self.options or self.adopted_proposal:
            self.invalidate(reason="研究方向或设计说明已更新。")

    def study_step_html(self, step, plan=None):
        plan = plan or step_plan(step, "", self.workspace.codebook)
        plan = plan.model_copy(update={"design": self.design.currentData(), "subject": self.study_pairing_field()})
        sections = [(label, escape(value)) for label, value in step_explanation(step, plan) if value]
        if step.evidence_ids:
            links = "、".join(f'<a href="evidence:{escape(key)}">{escape(key)}</a>' for key in step.evidence_ids)
            sections.insert(1 if sections and sections[0][0] == "前提条件" else 0, ("探索依据", links))
        return "".join(f"<p><b>{label}</b>　{value}</p>" for label, value in sections)

    def render_study_proposal(self):
        self.adopt_plan_button.setEnabled(bool(self.options and self.options.steps))
        if not self.options:
            self.proposal_report.clear()
            return
        lines = [f"<h3>{escape(self.option_source)}</h3><p>{escape(self.options.question).replace(chr(10), '<br>')}</p>"]
        if self.options.assessment:
            lines.append("<h4>方法选择依据</h4><ul>")
            lines.extend(f"<li>{escape(item)}</li>" for item in self.options.assessment)
            lines.append("</ul>")
        if self.options.question_limits:
            lines.append("<h4>研究问题的可执行范围</h4><ul>")
            for key, value in self.options.question_limits.items():
                index = int(key[1:]) - 1
                if 0 <= index < len(self.options.questions):
                    lines.append(f"<li><b>{escape(self.options.questions[index])}</b><br>{escape(value)}</li>")
            lines.append("</ul>")
        for index, step in enumerate(self.options.steps, 1):
            prefix = "现状参考 · " if step.supporting_only else ""
            lines.append(f"<h4>{index}. {prefix}{escape(automatic_step_label(step))}</h4>{self.study_step_html(step)}")
        if self.options.checks:
            lines.append("<h4>待核实事项</h4><ul>")
            lines.extend(f"<li>{escape(item)}</li>" for item in self.options.checks)
            lines.append("</ul>")
        self.proposal_report.setHtml("".join(lines))

    def set_options(self, options, source):
        self.record_activity("生成方案",{"来源":source,"方案":options.model_dump()})
        self.options = options
        self.option_source = source
        self.render_study_proposal()
        self.planning_tabs.setCurrentWidget(self.proposal_tabs)
        self.proposal_tabs.setCurrentWidget(self.proposal_details)

    def generate_local_options(self):
        if self.busy or not self.guard(confirmed=True) or not self.require_sample_type():
            return
        self.remind_once("directions", self.saved_direction_text().strip(),
                         "可选：在研究设计中添加研究方向。此次未填写，方案将依据数据集和已认可的统计依据生成。")
        if self.design.currentData()=="paired" and not self.pairing_field and any(
                eligible(self.workspace.data[c],self.workspace.codebook[c],"subject") for c in self.workspace.data):
            self.choose_pairing_field()
        directions, evidence = self.planning_context()
        try:
            options = local_study_proposal(self.workspace.data, self.workspace.codebook, directions, evidence,
                                           self.design.currentData(), self.study_pairing_field())
        except ValueError as exc:
            return self.notify(str(exc))
        self.set_options(options, "本机方案")

    def generate_ai_options(self, config):
        if self.busy or not self.guard(confirmed=True) or not self.require_sample_type():
            return
        self.remind_once("directions", self.saved_direction_text().strip(),
                         "可选：在研究设计中添加研究方向。此次未填写，方案将依据数据集和已认可的统计依据生成。")
        if self.design.currentData()=="paired" and not self.pairing_field and any(
                eligible(self.workspace.data[c],self.workspace.codebook[c],"subject") for c in self.workspace.data):
            self.choose_pairing_field()
        if not self.model_consent(config, planning=True):
            return
        workspace = self.workspace
        data = workspace.data.copy()
        book = {name: dict(info) for name, info in workspace.codebook.items()}
        directions, evidence = self.planning_context()
        design, subject = self.design.currentData(), self.study_pairing_field()

        def generate():
            try:
                return model_study_proposal(data, book, directions, evidence, "", design, subject, config), False
            except NoExecutableStudyError as exc:
                try:
                    fallback = local_study_proposal(data, book, directions, evidence, design, subject)
                except ValueError as local_error:
                    raise ValueError(f"{exc}\n{local_error}") from local_error
                fallback.checks = [str(exc), *fallback.checks]
                return fallback, True

        def done(result):
            if (workspace is not self.workspace or (directions, evidence) != self.planning_context()
                    or (design, subject) != (self.design.currentData(), self.study_pairing_field())):
                return self.notify("研究方向、依据或设计已更新，请重新生成方案。")
            options, used_fallback = result
            title = "本机备选方案" if used_fallback else f"{config.label or config.model} · 分析方案"
            self.set_options(options, title)

        self.execute(generate, done, f"{config.model} · 分析方案")

    def adopt_option(self):
        if self.busy or not self.options or not self.options.steps:
            return
        try:
            generated = []
            for step in self.options.steps:
                validate_study_step(self.workspace.data, self.workspace.codebook, step,
                                    self.design.currentData(), self.study_pairing_field())
                plan = step_plan(step, self.options.question, self.workspace.codebook)
                generated.append(ScheduledStep(plan, self.option_source, step))
        except ValueError as exc:
            return self.notify(str(exc))
        self.record_activity("采用方案",self.option_source)
        self.adopted_proposal = self.options
        self.scheduled_steps = generated + [replace(item, source="补充分析") for item in self.scheduled_steps
                                           if item.proposal is None]
        self.refresh_scheduled_steps()
        self.planning_tabs.setCurrentWidget(self.queue_planning)
        self.analysis_confirmed.setChecked(False)

    def choose_manual_planning(self):
        if self.busy:
            return
        self.record_activity("自行设定","进入自主分析，保留手动添加的步骤")
        self.adopted_proposal = None
        self.scheduled_steps = [replace(item, source="自主分析") for item in self.scheduled_steps if item.proposal is None]
        self.refresh_scheduled_steps()
        self.planning_tabs.setCurrentWidget(self.manual_planning)
        self.analysis_confirmed.setChecked(False)

    def add_manual_step(self):
        if self.busy or not self.guard():
            return
        if not self.ensure_pairing(self.manual_method):
            return
        try:
            plan = self.make_plan()
            prepare_variable_data(self.workspace.data, plan, self.workspace.codebook, final=False)
        except ValueError as exc:
            return self.notify(str(exc))
        source = "补充分析" if self.adopted_proposal else "自主分析"
        self.record_activity("加入执行清单",{"方法":method_path(plan.kind),"参数":plan.model_dump(exclude_defaults=True)})
        self.scheduled_steps.append(ScheduledStep(plan, source))
        self.refresh_scheduled_steps()
        self.planning_tabs.setCurrentWidget(self.queue_planning)
        self.analysis_confirmed.setChecked(False)

    def refresh_scheduled_steps(self, selected_row=-1):
        with QSignalBlocker(self.plan_queue):
            self.plan_queue.clear()
            for index, item in enumerate(self.scheduled_steps, 1):
                label = automatic_step_label(item.proposal) if item.proposal else method_path(item.plan.kind)
                entry = QListWidgetItem(f"{index}. {item.source} · {label} · {item.plan.outcome}")
                entry.setData(Qt.ItemDataRole.UserRole, index - 1)
                entry.setFlags(entry.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
                self.plan_queue.addItem(entry)
            self.plan_queue.setCurrentRow(selected_row)
        self.show_scheduled_step(self.plan_queue.currentRow())
        self.update_plan_confirmations()
        self.run_button.setEnabled(bool(self.scheduled_steps))

    def reorder_scheduled_steps(self):
        order = [self.plan_queue.item(row).data(Qt.ItemDataRole.UserRole) for row in range(self.plan_queue.count())]
        expected = list(range(len(self.scheduled_steps)))
        if len(order) != len(expected) or set(order) != set(expected):
            self.refresh_scheduled_steps()
        elif order != expected:
            selected_row = self.plan_queue.currentRow()
            self.scheduled_steps = [self.scheduled_steps[index] for index in order]
            self.record_activity("调整执行顺序",[method_path(item.plan.kind) for item in self.scheduled_steps])
            self.refresh_scheduled_steps(selected_row)

    def update_plan_confirmations(self):
        self.scale_confirmed.setVisible(any(item.plan.kind in SCALE_METHODS for item in self.scheduled_steps))

    def remove_scheduled_step(self):
        row = self.plan_queue.currentRow()
        if not self.busy and row >= 0:
            removed=self.scheduled_steps.pop(row)
            self.record_activity("移除执行步骤",f"第 {row+1} 步 · {method_path(removed.plan.kind)}")
            if all(item.proposal is None for item in self.scheduled_steps):
                self.adopted_proposal = None
                self.scheduled_steps = [replace(item, source="自主分析") for item in self.scheduled_steps]
            self.refresh_scheduled_steps()
            self.analysis_confirmed.setChecked(False)

    def show_scheduled_step(self, row):
        self.remove_plan_step_button.setEnabled(row >= 0)
        self.execute_step_button.setEnabled(row >= 0)
        self.load_plan_step_button.setEnabled(row >= 0)
        self.selection_actions.setVisible(row >= 0)
        if not 0 <= row < len(self.scheduled_steps):
            self.scheduled_report.clear()
            return
        item = self.scheduled_steps[row]
        plan = item.plan
        if item.proposal is not None:
            self.scheduled_report.setHtml(self.study_step_html(item.proposal, plan))
        else:
            fields = [plan.outcome, plan.group, plan.batch, plan.time, plan.event,
                      *plan.predictors, *plan.covariates, *plan.variables, *plan.instruments]
            self.scheduled_report.setPlainText(
                f"{method_path(plan.kind)}\n{'、'.join(dict.fromkeys(field for field in fields if field))}\n"
                f"\n{METHODS[plan.kind].help}\n\n{' · '.join(parameter_captions(plan))}".rstrip())

    def load_scheduled_step(self):
        row = self.plan_queue.currentRow()
        if self.busy or not 0 <= row < len(self.scheduled_steps):
            return
        try:
            _, plan = self.prepare_scheduled_step(self.scheduled_steps[row])
        except ValueError as exc:
            return self.notify(str(exc))
        self.load_manual_form(plan, restore_unlisted=True)
        self.reuse_notice.setText("已载入步骤原配置。直接生成可复现该步骤；编辑参数后按表单当前设置计算。\n"
                                  + " · ".join(parameter_captions(plan)))
        self.reuse_notice.show()
        self.planning_tabs.setCurrentWidget(self.manual_planning)

    def calculate_scheduled_step(self, item, data, plan):
        result = run_analysis(data, plan)
        if item.proposal:
            result.notes.extend(f"{label}　{value}" for label, value in step_explanation(item.proposal, plan) if value)
            if item.proposal.evidence_ids:
                result.notes.append("探索依据　" + "、".join(item.proposal.evidence_ids))
        return result

    def preview_scheduled_step(self, config=None):
        row = self.plan_queue.currentRow()
        if self.busy or row < 0 or not self.guard(confirmed=True):
            return
        item = self.scheduled_steps[row]
        if not self.ensure_pairing(item.plan.kind):
            return
        try:
            data, plan = self.prepare_scheduled_step(item)
        except ValueError as exc:
            return self.notify(str(exc))
        if config and not self.model_consent(config, conclusion=True):
            return
        workspace = self.workspace
        dataset = self.dataset_id
        processor = (config.label or config.model) if config else "本机"

        def calculate():
            result, images, model_report = self.calculate_step_preview(item, data, plan, config)
            try:
                self.step_history.save(dataset, row + 1, processor, plan, result, images, model_report)
            except Exception as exc:
                result.warnings.append(f"本次预览未能保存到执行记录。{exc}")
            return result, images, model_report

        def done(value):
            if self.workspace is workspace and any(step is item for step in self.scheduled_steps):
                show_step_preview(self, row + 1, plan, *value, data=data)

        self.execute(calculate, done, f"{processor} · 第 {row + 1} 步预览")

    def run_manual_result(self, config=None):
        if self.busy or not self.guard(confirmed=True):
            return
        if not self.ensure_pairing(self.manual_method):
            return
        try:
            item = ScheduledStep(self.make_plan(), "自主分析")
            data, plan = self.prepare_scheduled_step(item)
        except ValueError as exc:
            return self.notify(str(exc))
        if config and not self.model_consent(config, conclusion=True):
            return
        revision = self.manual_revision
        dataset = self.dataset_id
        processor = (config.label or config.model) if config else "本机"

        def calculate():
            result, images, model_report = self.calculate_step_preview(item, data, plan, config)
            if dataset:
                try:
                    self.manual_history.save(dataset, 0, processor, plan, result, images, model_report)
                except (ValueError, OSError, DatabaseError) as exc:
                    result.warnings.append(f"本次结果未能保存到生成记录。{exc}")
            return result, images, model_report

        def done(value):
            if revision != self.manual_revision:
                return
            self.clear_manual_result()
            result, images, model_report = value
            self.manual_result_status.setText(f"{result.method} · 纳入 {result.n_used:,} 条 · 排除 {result.n_dropped:,} 条")
            self.manual_result_tabs.show()
            populate_step_tabs(self.manual_result_tabs, plan, result, images, model_report, data=data, brief=True)

        self.execute(calculate, done, "生成计算结果")

    def calculate_step_preview(self, item, data, plan, config):
        images = []
        with ANALYSIS_LOCK:
            result = self.calculate_scheduled_step(item, data, plan)
        model_report = ""
        if config:
            context = conclusion_context(result, plan)
            from .result_figures import available_details
            context["available_figures"] = available_details(plan, result)
            model_name = config.label or config.model
            try:
                review = review_conclusion(config, context)
                plan.detail_figures = review.figures
                model_report = conclusion_review_html(review, context, model_name)
            except Exception as exc:
                model_report = f"<h3>{escape(model_name)} · 解读未完成</h3><p>{escape(str(exc))}</p>"
        with ANALYSIS_LOCK:
            try:
                with TemporaryDirectory(prefix="research-agent-preview-") as temporary:
                    charts = create_charts(data, plan, result, Path(temporary), formats=("png",))
                    images = [path.read_bytes() for path in charts if path.suffix == ".png"]
            except Exception as exc:
                if METHODS[plan.kind].category == "可视化":
                    raise ValueError(f"图表无法生成。{exc}") from exc
                result.warnings.append("预览图表生成失败，可以查看统计结果和明细表。")
        return result, images, model_report

    def show_step_history(self, *, manual=False):
        dataset = self.dataset_id
        if not dataset:
            return
        history = self.manual_history if manual else self.step_history
        title = "生成记录" if manual else "执行记录"
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.resize(720, 430)
        layout = QVBoxLayout(dialog)
        heading = QLabel(f"{self.workspace.source} · {title}")
        heading.setObjectName("sectionHeading")
        heading.setWordWrap(True)
        layout.addWidget(heading)
        empty = QLabel(f"还没有{title}")
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setObjectName("muted")
        records = QListWidget()
        records.setObjectName("analysisQueue")
        layout.addWidget(empty, 1)
        layout.addWidget(records, 1)

        def refresh():
            entries = history.records(dataset)
            records.clear()
            for entry in entries:
                item = QListWidgetItem(record_label(entry))
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                records.addItem(item)
            empty.setVisible(not entries)
            records.setVisible(bool(entries))

        def open_record():
            if item := records.currentItem():
                try:
                    preview = history.open(dataset, item.data(Qt.ItemDataRole.UserRole))
                except (ValueError, OSError, DatabaseError) as exc:
                    return self.notify(str(exc))
                show_step_preview(dialog, *preview)

        def delete_record():
            if not (item := records.currentItem()):
                return
            answer = QMessageBox.question(dialog, f"删除{title}", f"删除选中的{title}？")
            if answer == QMessageBox.StandardButton.Yes:
                try:
                    history.delete(dataset, item.data(Qt.ItemDataRole.UserRole))
                    refresh()
                except (ValueError, OSError, DatabaseError) as exc:
                    self.notify(str(exc))

        row = QHBoxLayout()
        open_button = button("打开", open_record, True)
        delete_button = button("删除", delete_record)
        for action in (open_button, delete_button):
            action.setEnabled(False)
            row.addWidget(action)
            records.currentRowChanged.connect(lambda index, control=action: control.setEnabled(index >= 0))
        records.itemDoubleClicked.connect(open_record)
        row.addStretch()
        row.addWidget(button("关闭", dialog.accept))
        layout.addLayout(row)
        try:
            refresh()
        except (ValueError, OSError, DatabaseError) as exc:
            dialog.deleteLater()
            return self.notify(str(exc))
        dialog.open()

    def compute(self, config=None):
        if self.busy or not self.guard(confirmed=True) or not self.require_sample_type():
            return
        if not self.analysis_confirmed.isChecked():
            return self.notify("请确认执行清单、研究设计及待核实事项。")
        queue = list(self.scheduled_steps)
        if not queue and self.options and self.planning_tabs.currentWidget() is not self.manual_planning:
            return self.notify("请采用方案，或打开「自主分析」配置分析。")
        try:
            if not queue:
                queue = [ScheduledStep(self.make_plan(), "自主分析")]
            if self.design.currentData() == "paired" and any(item.plan.kind in LONG_FORM_PAIRING for item in queue):
                if not self.pairing_field and not self.choose_pairing_field():
                    return
        except Exception as exc:
            return self.notify(str(exc))
        prepared, failed = [], []
        for index, item in enumerate(queue, 1):
            try:
                prepared.append((index, item, *self.prepare_scheduled_step(item)))
            except ValueError as exc:
                failed.append(f"原步骤 {index}「{KIND_LABELS[item.plan.kind]}」：{exc}")
        if config and not self.model_consent(config, conclusion=True):
            return
        workspace = self.workspace
        raw = workspace.raw.copy(deep=True)
        analysis_frame = workspace.data.copy(deep=True)
        codebook, cleaning = dict(self.workspace.codebook), list(self.workspace.log)
        source = self.workspace.source
        options = self.adopted_proposal.model_dump() if self.adopted_proposal else None
        dataset_info = {key: value for key, value in (self.active_dataset_info or {}).items()
                        if key != "model_binding"}
        dataset_id = self.dataset_id
        exploration_review = [
            {"evidence_id": key, "fields": case.fact["fields"], "decision": case.decision,
             "original": case.fact["text"], "method": case.fact["method"],
             "independent_result": case.check.replacement["text"] if case.check else None,
             "independent_method": case.check.method if case.check else None,
             "model_issue": case.issue.model_dump() if case.issue else None,
             "user_revision": case.edited_rationale}
            for key, case in self.explore_cases.items() if case.decision or case.edited_rationale
        ]
        directions, evidence = self.planning_context()
        provenance = {"desktop": True, "dataset_id": dataset_id, "dataset": dataset_info,
                      "adopted_proposal": options, "cleaning_actions": cleaning, "codebook": codebook,
                      "research_directions": directions, "planning_evidence": evidence,
                      "steps": [], "failed_steps": failed,
                      "exploration_review": exploration_review}

        def calculate():
            completed = []
            with ANALYSIS_LOCK:
                for index, item, data, plan in prepared:
                    try:
                        result = self.calculate_scheduled_step(item, data, plan)
                    except ValueError as exc:
                        failed.append(f"原步骤 {index}「{KIND_LABELS[plan.kind]}」：{exc}")
                        continue
                    if len(queue) > 1:
                        result.notes.append("本步骤按各自的有效样本与方法计算。跨步骤联合解释时请核实多重检验。")
                    completed.append((data, plan, result, item.source))
                    provenance["steps"].append({"original_step": index, "source": item.source, "plan": plan.model_dump(),
                                                "proposal_step": item.proposal.model_dump() if item.proposal else None})
            if not completed:
                raise ValueError("当前方案未完成任何可计算步骤。\n" + "\n".join(failed))
            model_review = None
            if config:
                model_review = {"model": config.label or config.model}
                context = study_conclusion_context(completed, provenance)
                from .result_figures import available_details
                choices = {f"S{i}.{key}": f"第 {i} 个已计算步骤 · {label}"
                           for i, (_, step_plan, step_result, _) in enumerate(completed, 1)
                           for key, label in available_details(step_plan, step_result).items()}
                context["available_figures"] = choices
                try:
                    review = review_conclusion(config, context)
                    for i, (_, step_plan, _, _) in enumerate(completed, 1):
                        prefix = f"S{i}."
                        step_plan.detail_figures = [key[len(prefix):] for key in review.figures if key.startswith(prefix)]
                        provenance["steps"][i-1]["plan"] = step_plan.model_dump()
                    model_review.update(context=context, review=review.model_dump())
                except Exception as exc:
                    model_review["error"] = str(exc) or "模型服务返回了空响应。"
                provenance["final_model_review"] = model_review
            with ANALYSIS_LOCK:
                directory = save_study(completed, source, self.home/"outputs", provenance, raw, codebook, cleaning,
                                       analysis_frame=analysis_frame)
            return completed, directory, model_review

        def done(value):
            if workspace is not self.workspace:
                return self.notify("分析已保存到历史，但当前数据已改变，请重新确认方案。")
            self.show_study_results(*value)
            self.set_analysis_stage(3)
            self.host.refresh_dataset_view(self.dataset_id)
            model_review = value[2]
            if model_review and "error" in model_review:
                self.notify(f"本机结果已保存。{model_review['model']} 未完成解读。{model_review['error']}")
            elif failed:
                self.notify(f"已保存可执行的结果。报告列出了 {len(failed)} 项未完成步骤及原因。")
        label = f"{config.label or config.model} · 计算最终结果" if config else "计算最终结果"
        self.execute(calculate, done, label)

    def prepare_scheduled_step(self, item):
        plan = item.plan
        design = self.design.currentData()
        subject = self.study_pairing_field() if plan.kind in LONG_FORM_PAIRING else None
        if item.proposal:
            expected = step_design(item.proposal)
            if expected != "unknown" and design != expected:
                raise ValueError(f"「{KIND_LABELS[plan.kind]}」需要确认研究设计为{DESIGN_LABELS[expected]}。")
            validate_study_step(self.workspace.data, self.workspace.codebook, item.proposal, design, subject)
        plan = plan.model_copy(update={
            "design": design, "subject": subject,
            "question": self.saved_direction_text().strip() or plan.question or f"分析「{plan.outcome or KIND_LABELS[plan.kind]}」",
            "duplicates_acknowledged": True, "scale_confirmed": plan.scale_confirmed or self.scale_confirmed.isChecked(),
            "chart_color": self.host.chart_color, "chart_style": self.host.chart_style,
        })
        codebook = self.workspace.codebook
        data = prepare_variable_data(self.workspace.data, plan, codebook).copy(deep=False)
        labels = [plan.group, plan.batch, *plan.categorical_covariates]
        if plan.kind in {"frequency", "crosstab", "medical_chi", "fisher", "chi_gof", "kappa", "mcnemar", "odds_ratio"}:
            labels.append(plan.outcome)
        if plan.kind == "frequency":
            labels.extend(plan.variables)
        for column in dict.fromkeys(labels):
            if column in data:
                data[column] = labeled_series(data[column], codebook.get(column, {}))
        return data, plan

    def build_results(self):
        w, l = page("分析结果", "仅展示已经确认并完成计算的方案。报告和复现包保存在本机。")
        bar = QHBoxLayout()
        self.export_menu_button = QPushButton("导出报告")
        self.export_menu_button.setObjectName("primary")
        menu = QMenu(self.export_menu_button)
        menu.addAction("完整复现包").triggered.connect(self.export_bundle)
        for label, extension in (("HTML", ".html"), ("PDF", ".pdf"), ("Word", ".docx")):
            menu.addAction(label).triggered.connect(lambda checked=False, suffix=extension: self.export_report(suffix))
        markdown = menu.addAction("Markdown（默认）")
        markdown.triggered.connect(lambda: self.export_report(".md"))
        menu.setDefaultAction(markdown)
        self.export_menu_button.setMenu(menu)
        bar.addWidget(self.export_menu_button)
        bar.addWidget(button("打开结果文件夹", self.open_results))
        self.review_conclusion_button = processing_button(
            "复核结论", self.host.model, lambda: self.result_tabs.setCurrentIndex(0), self.request_conclusion_review)
        self.review_conclusion_button.setEnabled(False)
        bar.addWidget(self.review_conclusion_button)
        bar.addStretch()
        l.addLayout(bar)
        self.result_step_picker = QComboBox()
        self.result_step_picker.setAccessibleName("选择分析结果步骤")
        self.result_step_picker.currentIndexChanged.connect(self.show_result_step)
        self.result_step_picker.hide()
        l.addWidget(self.result_step_picker)
        self.result_text = QTextBrowser()
        self.result_text.setPlainText("确认研究方案后计算结果。")
        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.result_text, "研究概述")
        l.addWidget(self.result_tabs, 1)
        self.stack.addWidget(w)

    def show_results(self, result, directory, plan):
        self.set_result_steps([(result, plan, Path(directory), "自主分析")], directory)

    def show_study_results(self, completed, directory, model_review=None):
        directory = Path(directory)
        if len(completed) == 1:
            _, plan, result, source = completed[0]
            self.set_result_steps([(result, plan, directory, source)], directory, model_review)
            return
        manifest = json.loads((directory/"results.json").read_text(encoding="utf-8"))["steps"]
        steps = [(result, plan, directory / record["path"], source)
                 for (_, plan, result, source), record in zip(completed, manifest)]
        self.set_result_steps(steps, directory, model_review)

    def set_result_steps(self, steps, directory, model_review=None):
        self.run_directory = Path(directory)
        self.result_steps = steps
        self.final_model_review = model_review
        provenance_path = self.run_directory / "provenance.json"
        try:
            self.result_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.result_provenance = {}
        records = self.result_provenance.get("steps") or []
        with QSignalBlocker(self.result_step_picker):
            self.result_step_picker.clear()
            self.result_step_picker.addItems(
                [f"{records[index-1].get('original_step', index) if index <= len(records) else index}. {source} · {result.method}"
                 for index, (result, _, _, source) in enumerate(steps, 1)])
        self.result_step_picker.setVisible(len(steps) > 1)
        self.show_result_step(0)

    def show_result_step(self, index):
        if index < 0:
            return
        result, plan, directory, source = self.result_steps[index]
        records = self.result_provenance.get("steps") or []
        self.result_review_context = study_conclusion_context([(None, plan, result, source)],
                                                              {**self.result_provenance, "steps": records[index:index+1]})
        self.result_review_view = None
        self.review_conclusion_button.setEnabled(True)
        self.clear_result_tabs()
        self.result_text.setHtml(result_overview_html(result, plan))
        add_result_tables(self.result_tabs, result)
        self.result_tabs.addTab(result_charts(QPixmap(str(path)) for path in sorted(directory.glob("charts/*.png"))), "图表")
        if self.final_model_review:
            review = QTextBrowser()
            review.setHtml(render_conclusion_review(self.final_model_review))
            self.result_tabs.addTab(review, "模型解读")

    def clear_result_tabs(self):
        while self.result_tabs.count() > 1:
            view = self.result_tabs.widget(1)
            self.result_tabs.removeTab(1)
            view.deleteLater()
        self.result_tabs.setCurrentWidget(self.result_text)

    def request_conclusion_review(self, config):
        context = self.result_review_context
        if self.busy or context is None:
            return
        if not self.model_consent(config, conclusion=True):
            return

        def done(review):
            if context is not self.result_review_context:
                return
            if self.result_review_view is None:
                self.result_review_view = QTextBrowser()
                self.result_tabs.addTab(self.result_review_view, "模型复核")
            self.result_review_view.setHtml(conclusion_review_html(review, context, config.label or config.model))
            self.result_tabs.setCurrentWidget(self.result_review_view)

        self.execute(lambda: review_conclusion(config, context), done, f"{config.model} · 结论复核")

    def export_bundle(self):
        self.copy_output("analysis_bundle.zip", f"{self.report_filename()}.zip", "ZIP (*.zip)")

    def report_filename(self):
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self.workspace.source).strip(" .")
        return f"{name or '数据集'}_分析报告"

    def export_report(self, extension=None):
        if self.busy:
            return
        if not self.run_directory:
            return self.notify("请先完成一次分析。")
        options = REPORT_FORMATS[extension] if extension else ";;".join(REPORT_FORMATS.values())
        suggestion = self.report_filename() + (extension or "")
        filename, selected = QFileDialog.getSaveFileName(self, "导出分析报告", suggestion, options)
        if not filename:
            return
        source = self.run_directory / "report.html"
        target = report_target(filename, REPORT_FORMATS[extension] if extension else selected)
        if target.exists() and target != Path(filename):
            if QMessageBox.question(self, "覆盖报告", f"覆盖已有文件「{target.name}」？") != QMessageBox.StandardButton.Yes:
                return

        def done(assets):
            if assets:
                self.notify(f"报告已导出到 {target}。\n图表位于同目录的「{assets.name}」文件夹。迁移报告时请一并复制。")
            else:
                self.notify(f"报告已导出到 {target}。")

        self.execute(lambda: export_report(source, target), done, f"导出分析报告（{target.suffix[1:].upper()}）")

    def copy_output(self, source, name, filter):
        if not self.run_directory:
            return self.notify("请先完成一次分析。")
        filename, _ = QFileDialog.getSaveFileName(self, "导出", name, filter)
        if filename:
            try:
                shutil.copy2(self.run_directory/source, filename)
            except Exception as exc:
                self.notify(str(exc))

    def open_results(self):
        if self.run_directory:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_directory)))


class ModelPanel(WorkPanel):
    def __init__(self, host):
        super().__init__(host)
        self.credentials = {}
        self.settings_path = self.home / "model_settings.json"
        self.editing_id = uuid4().hex
        self.settings_error = ""
        try:
            self.profiles = load_model_profiles(self.settings_path)
        except (OSError, ValueError) as exc:
            self.profiles = {}
            self.settings_error = f"无法读取已有模型配置。{exc}"
        self.build_settings()

    def publish_config(self, *_):
        config = self.current_provider()
        label = f"验证 {config.model} 连接" if config.provider in PROVIDERS and config.model else "验证连接"
        self.provider_test_button.setText(self.provider_test_button.fontMetrics().elidedText(label, Qt.TextElideMode.ElideMiddle, 250).replace("&", "&&"))
        ready = bool(config.provider in PROVIDERS and config.base_url and config.model)
        self.provider_test_button.setEnabled(ready)
        self.save_model_button.setEnabled(ready)

    def build_settings(self):
        w, l = page("模型配置")
        management = QHBoxLayout()
        self.profile_choice = QComboBox()
        self.profile_choice.setAccessibleName("已保存的模型")
        self.profile_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.profile_choice.setMinimumContentsLength(12)
        management.addWidget(self.profile_choice, 1)
        management.addWidget(button("新增模型", self.new_profile))
        self.delete_model_button = button("删除模型", self.delete_profile)
        management.addWidget(self.delete_model_button)
        l.addLayout(management)
        form = QFormLayout()
        self.provider_choice = QComboBox()
        self.provider_choice.addItems(["请选择服务", *PROVIDERS])
        self.profile_name = QLineEdit()
        self.profile_name.setPlaceholderText("选填，用于在操作菜单中区分模型")
        self.endpoint, self.model_name, self.api_key = QLineEdit(), QLineEdit(), QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.protocol = QComboBox()
        self.protocol.addItems(["openai", "anthropic", "gemini"])
        self.model_name.setPlaceholderText("填写账户可用的模型名称；豆包可填写接入点 ID")
        for label, widget in [("显示名称", self.profile_name), ("模型服务", self.provider_choice), ("协议", self.protocol), ("API 地址", self.endpoint), ("模型名称", self.model_name), ("API 密钥", self.api_key)]:
            form.addRow(label, widget)
        l.addLayout(form)
        actions = QHBoxLayout()
        self.provider_test_button = button("验证连接", self.test_provider)
        self.save_model_button = button("保存模型", self.save_settings, True)
        actions.addWidget(self.provider_test_button)
        actions.addWidget(self.save_model_button)
        l.addLayout(actions)
        self.profile_status = QLabel(self.settings_error)
        self.profile_status.setTextFormat(Qt.TextFormat.PlainText)
        self.profile_status.setWordWrap(True)
        l.addWidget(self.profile_status)
        note = QLabel("保存后可在各功能的处理菜单中选择该模型。API 密钥保留在当前会话。")
        note.setWordWrap(True)
        l.addWidget(note)
        l.addStretch()
        self.provider_choice.currentTextChanged.connect(self.provider_changed)
        self.provider_choice.currentTextChanged.connect(self.publish_config)
        self.model_name.textChanged.connect(self.publish_config)
        for signal in (self.endpoint.textChanged, self.protocol.currentTextChanged):
            signal.connect(self.display_credential)
            signal.connect(self.publish_config)
        self.api_key.textChanged.connect(self.remember_credential)
        self.profile_choice.currentIndexChanged.connect(self.load_profile)
        self.refresh_profile_picker(next(iter(self.profiles), None))
        self.load_profile()
        self.layout().addWidget(w)

    def available_models(self):
        names = [profile.label or profile.model for profile in self.profiles.values()]
        choices = []
        for index, (name, config) in enumerate(zip(names, self.profiles.values()), 1):
            title = f"{name}（{config.provider} · {index}）" if names.count(name) > 1 else name
            choices.append((title, config))
        return choices

    def saved_provider(self, identifier):
        config = self.profiles.get(identifier)
        if config is not None:
            return replace(config, api_key=self.credentials.get(config.credential_scope(), ""))

    def refresh_profile_picker(self, selected):
        self.profile_choice.blockSignals(True)
        self.profile_choice.clear()
        self.profile_choice.addItem("新模型（未保存）", None)
        for title, config in self.available_models():
            self.profile_choice.addItem(title, config.profile_id)
        self.profile_choice.setCurrentIndex(max(0, self.profile_choice.findData(selected)))
        self.profile_choice.blockSignals(False)
        self.delete_model_button.setEnabled(selected in self.profiles)

    def load_profile(self, *_):
        selected = self.profile_choice.currentData()
        config = self.profiles.get(selected)
        self.editing_id = selected or uuid4().hex
        self.profile_name.setText(config.label if config else "")
        self.provider_choice.blockSignals(True)
        self.provider_choice.setCurrentText(config.provider if config else "请选择服务")
        self.provider_choice.blockSignals(False)
        self.protocol.setCurrentText(config.protocol if config else "openai")
        self.endpoint.setText(config.base_url if config else "")
        self.model_name.setText(config.model if config else "")
        self.delete_model_button.setEnabled(config is not None)
        self.display_credential()
        self.publish_config()

    def new_profile(self):
        self.refresh_profile_picker(None)
        self.load_profile()
        self.profile_status.clear()

    def delete_profile(self):
        identifier = self.profile_choice.currentData()
        if identifier not in self.profiles:
            return
        updated = {key: value for key, value in self.profiles.items() if key != identifier}
        try:
            save_model_profiles(self.settings_path, updated)
        except OSError as exc:
            self.profile_status.setText(f"删除模型失败。{exc}")
            return
        self.profiles = updated
        self.credentials = {scope: key for scope, key in self.credentials.items() if scope[0] != identifier}
        self.refresh_profile_picker(next(iter(updated), None))
        self.load_profile()
        self.profile_status.setText("模型已删除。")

    def model_consent(self,config,*,encoding=False,generation=False,exploration=False,directions=False,conclusion=False,planning=False):
        if config.provider not in PROVIDERS:
            self.notify("请先在“模型配置”选择服务并填写参数。")
            return False
        if not config.model or not config.base_url:
            self.notify("请先在“模型配置”填写服务地址和具体模型名称。")
            return False
        try:
            local = validate_endpoint(config.base_url)
        except ValueError as exc:
            self.notify(str(exc))
            return False
        scope=("本次发送拟编码的字段名称、类型与选项标签。原始答卷行、开放题与补充填写保留在本机。" if encoding else
               "本次发送字段名称、类型、缺失数、唯一值数量、候选名称及字段成对出现的汇总数量。原始数据行保留在本机。")
        if generation:
            scope="本次发送参与处理的变量名、类型、单位、你选定的方法、处理参数及新变量名。原始数据行保留在本机。"
        if exploration:
            scope = "发送需要复核的变量名称、类型、统计口径、汇总和独立复算结果。原始数据行与开放题答案保留在本机。"
        if directions:
            scope = "发送当前认可的统计依据、复核说明和你添加的依据文本，用于提出研究方向。"
        if conclusion:
            scope="本次发送研究方向、设计说明、已计算的统计摘要和诊断提示，用于复核结论。原始数据行和逐条结果保留在本机。"
        if planning:
            scope = "发送研究方向、研究设计、缺失和重复计数等汇总、字段结构和认可依据（含你添加的文本）。原始数据行保留在本机。"
        if QMessageBox.question(self, f"使用 {config.label or config.model}",
                                f"服务：{config.provider}\n具体模型：{config.model}\n地址：{config.base_url}\n\n{scope}\n\n继续使用该模型？") != QMessageBox.StandardButton.Yes:
            return False
        if not config.api_key and not local:
            key, accepted = QInputDialog.getText(self, "API 密钥", f"{config.provider} · {config.model}",
                                                 QLineEdit.EchoMode.Password)
            if not accepted or not key.strip():
                return False
            config.api_key = key.strip()
            self.credentials[config.credential_scope()] = config.api_key
            self.display_credential()
        return True

    def current_provider(self):
        config = ProviderConfig(self.provider_choice.currentText(), self.protocol.currentText(),
                                self.endpoint.text().strip(), self.model_name.text().strip(),
                                profile_id=self.editing_id, label=self.profile_name.text().strip())
        config.api_key = self.credentials.get(config.credential_scope(), "")
        return config

    def remember_credential(self, text):
        scope = self.current_provider().credential_scope()
        if text.strip():
            self.credentials[scope] = text.strip()
        else:
            self.credentials.pop(scope, None)

    def display_credential(self):
        self.api_key.blockSignals(True)
        self.api_key.setText(self.current_provider().api_key)
        self.api_key.blockSignals(False)

    def provider_changed(self, name):
        if name in PROVIDERS:
            protocol, endpoint, model = PROVIDERS[name]
            self.protocol.setCurrentText(protocol)
            self.endpoint.setText(endpoint)
            self.model_name.setText(model)
        self.display_credential()

    def save_settings(self):
        config = self.current_provider()
        if config.provider not in PROVIDERS or not config.model or not config.base_url:
            self.profile_status.setText("请填写模型服务、服务地址和模型名称。")
            return
        updated = {**self.profiles, config.profile_id: replace(config, api_key="")}
        try:
            validate_endpoint(config.base_url)
            save_model_profiles(self.settings_path, updated)
        except (OSError, ValueError) as exc:
            self.profile_status.setText(f"保存模型失败。{exc}")
            return
        self.profiles = updated
        self.refresh_profile_picker(config.profile_id)
        self.profile_status.setText(f"已保存「{config.label or config.model}」。")

    def test_provider(self):
        config = self.current_provider()
        if self.busy or not self.model_consent(config):
            return
        from pydantic import BaseModel
        from .providers import structured_call
        class Ping(BaseModel):
            status: Literal["ok"]
        self.execute(lambda: structured_call(config, "这是连接测试，请返回 status=ok。", {"test": "connection"}, Ping),
                     lambda value: self.notify(f"{config.model} 连接与结构化输出验证成功。"),
                     f"{config.model} · 连接验证")


from .workbench import WorkbenchMixin


class MainWindow(WorkbenchMixin, QMainWindow):
    pass


def configure_app(app):
    from . import APP_NAME
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("app_icon.ico"))))
    # Offscreen Windows Qt does not enumerate system fonts; explicit registration also
    # makes automated previews faithful to the native Chinese UI.
    for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
        font = Path(os.getenv("WINDIR", "C:/Windows"))/"Fonts"/name
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyle("Fusion")
    apply_theme(app, DEFAULT_THEME)


def launch():
    app = QApplication.instance() or QApplication([])
    configure_app(app)
    window = MainWindow()
    window.show()
    return app.exec()
