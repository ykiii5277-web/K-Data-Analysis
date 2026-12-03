"""Dataset workspace, dock lifecycle, and warehouse actions."""
from pathlib import Path
from math import ceil, sqrt
from datetime import datetime
from sqlite3 import Error as DatabaseError
import json
import re
import uuid

import pandas as pd
from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QDialog, QDockWidget, QFileDialog, QGridLayout, QHBoxLayout,
    QHeaderView, QComboBox, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QSizePolicy, QTabWidget, QTextBrowser, QToolButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from .dataset_store import DatasetStore
from .dock_layout import PanelDock, WindowStrip
from .desktop_controls import FilteredTabs, LinkedVariables, VariableFilters, window_icon
from .themes import apply_theme, DEFAULT_FONT_SIZE, DEFAULT_THEME, FONT_SIZES, THEMES
from .export import dump_json, list_runs, spreadsheet_safe
from .chart_settings import ChartSettings, STYLES
from .exploration_views import ExplorationPlot
from .transformations import ACTION_LABELS
from .variable_info import dictionary_frame, variable_type
from .survey import labeled_frame
from .step_history import PREVIEW_HISTORIES, StepHistory, record_label
from .welcome import ENTRIES, HomePage
from .usage_guide import GuidePanel
from .workspace import user_data_dir
from . import APP_NAME, __version__


class DatasetNameLabel(QLabel):
    def minimumSizeHint(self):
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width())
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


class WarehousePanel(QWidget):
    def __init__(self, host):
        super().__init__()
        from .desktop import button, page
        self.host, self.entries = host, []
        self.expanded_key = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        widget, layout = page("数据集仓库")
        layout.setContentsMargins(16, 12, 16, 12)
        outer.addWidget(widget)
        links = QHBoxLayout()
        links.addStretch()
        self.trash_button = button("回收站", host.open_trash)
        self.trash_button.setObjectName("warehouseLink")
        links.addWidget(self.trash_button)
        layout.addLayout(links)
        self.empty = QLabel("仓库为空。点击底部“生成数据集”导入并整理第一份数据。")
        self.empty.setWordWrap(True)
        self.empty.setObjectName("muted")
        layout.addWidget(self.empty, 1, Qt.AlignmentFlag.AlignTop)
        self.table = QTreeWidget()
        self.table.setObjectName("warehouseTree")
        self.table.setHeaderLabels(["数据集名称", "行数", "变量数"])
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.table.header().setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, 64)
        self.table.setAlternatingRowColors(True)
        self.table.setExpandsOnDoubleClick(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setIndentation(16)
        self.table.itemClicked.connect(self.toggle_row)
        self.table.itemExpanded.connect(self.expand_row)
        self.table.itemCollapsed.connect(self.collapse_row)
        self.table.itemActivated.connect(self.open_row)
        layout.addWidget(self.table, 1)
        actions = QHBoxLayout()
        self.generate_button = button("生成数据集", host.new_processing)
        self.analysis_button = button("分析数据集", lambda: host.open_analysis())
        for control in (self.generate_button, self.analysis_button):
            control.setObjectName("warehousePrimary")
            control.setMinimumHeight(44)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            actions.addWidget(control, 1)
        layout.addLayout(actions)

    def selected_key(self):
        item = self.table.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None

    def refresh(self, selection=None):
        opened = self.expanded_key
        selection = selection or self.selected_key()
        self.entries = self.host.store.datasets()
        self.table.blockSignals(True)
        self.table.clear()
        self.expanded_key = None
        chosen = None
        for entry in self.entries:
            key = self.host.store.key(entry)
            item = QTreeWidgetItem(["", f"{entry['rows']:,}", str(entry["columns"])])
            item.setData(0, Qt.ItemDataRole.UserRole, key)
            item.setToolTip(0, entry["name"])
            item.setSizeHint(0, QSize(0, 34))
            child = QTreeWidgetItem(item)
            child.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.addTopLevelItem(item)
            self.table.setItemWidget(item, 0, self.dataset_title(entry, key))
            child.setFirstColumnSpanned(True)
            if key == selection:
                chosen = item
        self.table.blockSignals(False)
        if chosen is not None:
            self.table.setCurrentItem(chosen)
            if chosen.data(0, Qt.ItemDataRole.UserRole) == opened:
                chosen.setExpanded(True)
        self.empty.setVisible(not self.entries)
        self.table.setVisible(bool(self.entries))
        self.analysis_button.setEnabled(bool(self.entries))

    def dataset_title(self, entry, key):
        title = QWidget()
        title.setObjectName("warehouseTitle")
        row = QHBoxLayout(title)
        row.setContentsMargins(0, 0, 4, 0)
        row.setSpacing(5)
        name = DatasetNameLabel(entry["name"])
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(name)
        edit = QToolButton()
        edit.setIcon(window_icon("rename"))
        edit.setToolTip("重命名数据集")
        edit.setAccessibleName(f"重命名 {entry['name']}")
        edit.clicked.connect(lambda: self.host.rename_dataset(key))
        row.addWidget(edit)
        row.addStretch(1)
        return title

    def toggle_row(self, item, _column):
        if item.parent() is None:
            item.setExpanded(not item.isExpanded())

    def open_row(self, item, _column):
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key:
            self.host.open_data(key)

    def collapse_row(self, item):
        if self.expanded_key == item.data(0, Qt.ItemDataRole.UserRole):
            self.expanded_key = None

    def expand_row(self, item):
        from .desktop import button
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key is None:
            return
        self.expanded_key = key
        for index in range(self.table.topLevelItemCount()):
            other = self.table.topLevelItem(index)
            if other is not item:
                other.setExpanded(False)
        child = item.child(0)
        if self.table.itemWidget(child, 0) is None:
            entry = next(value for value in self.entries if self.host.store.key(value)==key)
            controls = QWidget()
            controls.setObjectName("datasetActions")
            box = QVBoxLayout(controls)
            box.setContentsMargins(12, 8, 12, 10)
            description = QLabel(f"来源文件：{entry['source'] or '未记录'}")
            description.setTextFormat(Qt.TextFormat.PlainText)
            description.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            description.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            description.setToolTip(description.text())
            box.addWidget(description)
            grid = QGridLayout()
            for index, (name, command) in enumerate(self.dataset_commands()):
                control = button(name, lambda checked=False, fn=command: fn(key))
                control.setObjectName("deleteDataset" if name=="删除" else "rowAction")
                control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                grid.addWidget(control, index//3, index%3)
                grid.setColumnStretch(index%3, 1)
            box.addLayout(grid)
            self.table.setItemWidget(child, 0, controls)
            child.setSizeHint(0, controls.sizeHint())
        self.table.scrollToItem(child, QAbstractItemView.ScrollHint.EnsureVisible)

    def dataset_commands(self):
        host = self.host
        return (
            ("打开", host.open_data), ("编辑", host.edit_dataset),
            ("分析", host.open_analysis), ("导出", host.export_dataset),
            ("历史记录", lambda key: host.open_data(key, 3)), ("删除", host.delete_dataset),
        )


def dataset_analysis_runs(output_root, dataset_id, revision_ids):
    matched = []
    for run in list_runs(output_root, limit=None):
        try:
            provenance = json.loads((run["path"]/"provenance.json").read_text(encoding="utf-8"))
            if provenance.get("dataset_id")==dataset_id or provenance.get("dataset", {}).get("id") in revision_ids:
                matched.append(run)
        except (OSError, ValueError, AttributeError):
            continue
    return matched


class DataPanel(QWidget):
    TAB_NAMES = ("数据表", "变量表", "原始数据", "历史记录")

    def __init__(self, host, dataset_id):
        super().__init__()
        from .desktop import button, table
        self.host, self.dataset_id = host, dataset_id
        self.entry = None
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.variable_link=LinkedVariables()
        self.variable_filters=VariableFilters()
        self.tabs = FilteredTabs(self.variable_filters)
        layout.addWidget(self.tabs, 1)
        self.data_view, self.variables_view, self.raw_view = [table(pd.DataFrame()) for _ in range(3)]
        data_page = QWidget()
        data_layout = QVBoxLayout(data_page)
        data_layout.setContentsMargins(0, 0, 0, 0)
        self.show_codes = QCheckBox("查看编码")
        self.show_codes.hide()
        self.show_codes.toggled.connect(self.refresh_data_view)
        data_layout.addWidget(self.show_codes, 0, Qt.AlignmentFlag.AlignRight)
        data_layout.addWidget(self.data_view, 1)
        self.tabs.addTab(data_page, self.TAB_NAMES[0])
        self.tabs.addTab(self.variables_view, self.TAB_NAMES[1])
        self.tabs.addTab(self.raw_view, self.TAB_NAMES[2])
        history = QWidget()
        history_layout = QVBoxLayout(history)
        self.history_tabs = QTabWidget()
        history_layout.addWidget(self.history_tabs, 1)
        timeline=QWidget()
        timeline_layout=QVBoxLayout(timeline)
        self.history_filter=QComboBox()
        self.history_filter.addItems(["全部活动","数据处理","分析操作","临时结果","最终报告"])
        timeline_layout.addWidget(self.history_filter)
        self.activity_list=QTreeWidget()
        self.activity_list.setHeaderLabels(["时间","类别","活动"])
        self.activity_list.setRootIsDecorated(False)
        self.activity_detail=QTextBrowser()
        timeline_layout.addWidget(self.activity_list,2)
        timeline_layout.addWidget(self.activity_detail,1)
        self.history_filter.currentIndexChanged.connect(self.display_activity)
        self.activity_list.currentItemChanged.connect(lambda item,_:self.activity_detail.setPlainText(item.data(0,Qt.ItemDataRole.UserRole) if item else ""))
        self.history_tabs.addTab(timeline,"活动时间线")
        processing = QWidget()
        processing_layout = QVBoxLayout(processing)
        self.revision_list = QListWidget()
        self.revision_list.setMaximumHeight(145)
        self.revision_list.currentRowChanged.connect(self.show_revision)
        self.processing_actions = table(pd.DataFrame())
        self.revision_data = table(pd.DataFrame())
        views = QTabWidget()
        actions_page=QWidget()
        actions_layout=QVBoxLayout(actions_page)
        actions_layout.setContentsMargins(0,4,0,0)
        actions_toolbar=QHBoxLayout()
        self.history_python=button("显示 Python 代码",lambda:self.show_history_code("python"))
        self.history_r=button("显示 R 代码",lambda:self.show_history_code("r"))
        actions_toolbar.addStretch()
        actions_toolbar.addWidget(self.history_python)
        actions_toolbar.addWidget(self.history_r)
        actions_layout.addLayout(actions_toolbar)
        actions_layout.addWidget(self.processing_actions,1)
        self.history_operations=[]
        self.update_history_code_buttons()
        views.addTab(actions_page, "处理操作")
        views.addTab(self.revision_data, "此版本的结果数据")
        processing_layout.addWidget(self.revision_list)
        processing_layout.addWidget(views, 1)
        self.history_tabs.addTab(processing, "数据处理")
        analysis = QWidget()
        analysis_layout = QVBoxLayout(analysis)
        self.run_list = QListWidget()
        self.run_list.setMaximumHeight(145)
        self.run_list.currentRowChanged.connect(self.show_run)
        self.run_summary = QTextBrowser()
        analysis_layout.addWidget(self.run_list)
        analysis_layout.addWidget(self.run_summary, 1)
        self.run_button = button("打开报告", self.open_report)
        analysis_layout.addWidget(self.run_button)
        self.history_tabs.addTab(analysis, "数据分析")
        self.preview_histories = {}
        for filename, title, origin in PREVIEW_HISTORIES:
            self.add_preview_history(StepHistory(self.host.home / filename), title, origin)
        self.tabs.addTab(history, "历史记录")
        self.tabs.currentChanged.connect(self.change_tab)
        self.variable_filters.changed.connect(self.filter_variables)
        self.refresh()

    def add_preview_history(self, history, title, origin):
        from .desktop import button

        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel()
        layout.addWidget(heading)
        records = QListWidget()
        layout.addWidget(records, 1)
        open_record = button("打开结果", lambda: self.open_preview_record(title), primary=True)
        open_record.setEnabled(False)
        records.currentItemChanged.connect(lambda item, _: open_record.setEnabled(item is not None))
        records.itemDoubleClicked.connect(lambda _: self.open_preview_record(title))
        layout.addWidget(open_record, alignment=Qt.AlignmentFlag.AlignRight)
        self.preview_histories[title] = (history, origin, heading, records)
        index = self.history_tabs.addTab(page, title)
        self.history_tabs.setTabToolTip(index, f"{origin}保存的临时结果")

    def open_preview_record(self, title):
        from .desktop import show_step_preview

        history, _, _, records = self.preview_histories[title]
        item = records.currentItem()
        if item is None:
            return
        try:
            preview = history.open(self.dataset_id, item.data(Qt.ItemDataRole.UserRole))
            show_step_preview(self, *preview)
        except (ValueError, OSError, DatabaseError, KeyError, TypeError):
            self.host.notify("无法打开该临时结果，记录可能已删除或损坏。")

    def load_preview_histories(self):
        for title, (history, origin, heading, records) in self.preview_histories.items():
            current = records.currentItem()
            selected_id = current.data(Qt.ItemDataRole.UserRole) if current else None
            records.clear()
            try:
                entries = history.records(self.dataset_id)
            except (OSError, DatabaseError):
                heading.setText(f"{origin}的{title}暂时无法读取。")
                continue
            heading.setText(f"{origin} · {len(entries)} 条记录" if entries else f"还没有{origin}的{title}")
            for entry in entries:
                item = QListWidgetItem(record_label(entry))
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                records.addItem(item)
                if entry["id"] == selected_id:
                    records.setCurrentItem(item)
                step = f"第 {entry['step']} 步 · " if entry["step"] else ""
                self.activity.append((entry["created"], "临时结果", f"{title} · {step}{entry['method']}",
                                      f'{origin} · {entry["processor"]}\n在「{title}」中可直接打开本次结果。'))

    def refresh(self):
        from .desktop import fill_table
        store = self.host.store
        entry = store.current(self.dataset_id)
        previous = self.entry
        if previous is None or previous["id"] != entry["id"]:
            workspace, _ = store.load(entry["id"])
            self.data_workspace = workspace
            self.show_codes.setVisible(any(info.get("survey_encoding") for info in workspace.codebook.values()))
            fill_table(self.variables_view, dictionary_frame(workspace.data, workspace.codebook))
            self.variable_link.bind(self.variables_view,workspace.data.columns)
            self.refresh_data_view()
            fill_table(self.raw_view, workspace.raw)
        self.entry = entry
        self.summary.setText(f"{entry['rows']:,} 行 · {entry['columns']} 个变量 · 来源：{entry['source']}")
        self.revisions = list(reversed(store.revisions(self.dataset_id)))
        selected_revision = self.revision_list.currentItem()
        selected_revision = selected_revision.data(Qt.ItemDataRole.UserRole) if selected_revision else None
        self.revision_list.blockSignals(True)
        self.revision_list.clear()
        for index, revision in enumerate(self.revisions, 1):
            source = revision.get("provenance", {}).get("plan_label", "导入数据" if revision["kind"]=="original" else "数据处理")
            item = QListWidgetItem(f"版本 {index} · {source} · {revision['rows']:,} 行 / {revision['columns']} 列")
            item.setData(Qt.ItemDataRole.UserRole,revision["id"])
            item.setToolTip(revision["created_utc"])
            self.revision_list.addItem(item)
        row = next((i for i,item in enumerate(self.revisions) if item["id"]==selected_revision), len(self.revisions)-1)
        self.revision_list.setCurrentRow(row)
        self.revision_list.blockSignals(False)
        self.show_revision(row)
        self.runs = dataset_analysis_runs(self.host.home/"outputs", self.dataset_id, {r["id"] for r in self.revisions})
        self.run_list.blockSignals(True)
        self.run_list.clear()
        self.run_list.addItems([f"{run['created_utc'][:19].replace('T',' ')} UTC · {run['run_id'][-8:]}" for run in self.runs])
        self.run_list.setCurrentRow(0 if self.runs else -1)
        self.run_list.blockSignals(False)
        self.show_run(self.run_list.currentRow())
        self.load_activity()

    def load_activity(self):
        self.activity=[]
        revisions=list(self.revisions)
        source_id=self.entry["source_id"]
        if source_id not in {r["id"] for r in revisions}:
            try:
                revisions.append(self.host.store.get(source_id))
            except ValueError:
                self.activity.append((self.entry["created_utc"], "数据处理", "原始记录无法读取",
                                      "原始记录缺失或校验失败。此处仍可查看已经保存的处理版本。"))
        for revision in revisions:
            number=revision.get("revision_number",1)
            title="导入原始文件" if revision["kind"]=="original" else f"保存版本 {number}"
            design={"independent":"独立样本","paired":"配对/重复测量"}.get(revision.get("sample_type"),"尚未确认")
            self.activity.append((revision["created_utc"],"数据处理",title,
                f"{revision['name']} · {revision['rows']} 行 × {revision['columns']} 列\n来源文件：{revision['source']}\n样本类型：{design}\n处理方案：{revision.get('provenance',{}).get('plan_label','原始导入')}"))
            if revision["kind"]=="derived":
                stamp,kind,action,detail=self.activity[-1]
                meta=revision.get("provenance",{})
                extra=[f"{key}：{meta[key]}" for key in ("保存方式","回收站变量","永久移除变量","变量顺序") if key in meta]
                old={"paired":"配对/重复测量","independent":"独立样本","unknown":"尚未确认"}.get(meta.get("修改前样本类型"))
                if old and old!=design:
                    extra.insert(0,f"样本类型变更：{old} → {design}")
                self.activity[-1]=(stamp,kind,action,"\n".join([detail,*extra]))
            self.activity.extend(self.host.store.activities(revision["id"]))
        self.load_preview_histories()
        for run in self.runs:
            self.activity.append((run["created_utc"],"最终报告","完成分析报告",str(run["path"])))
        self.display_activity()

    def display_activity(self,*_):
        self.activity_list.clear()
        for created,kind,action,detail in sorted(getattr(self,"activity",()), key=lambda row:row[0], reverse=True):
            if self.history_filter.currentIndex() and kind!=self.history_filter.currentText():
                continue
            stamp=datetime.fromisoformat(created).astimezone().strftime("%Y-%m-%d %H:%M:%S")
            row=QTreeWidgetItem(self.activity_list,[stamp,kind,action])
            row.setData(0,Qt.ItemDataRole.UserRole,detail if isinstance(detail,str) else json.dumps(detail,ensure_ascii=False,indent=2))
        for i in (0,1):
            self.activity_list.resizeColumnToContents(i)
        self.activity_list.setCurrentItem(self.activity_list.topLevelItem(0))

    def refresh_data_view(self):
        from .desktop import fill_table
        workspace = self.data_workspace
        frame = workspace.data if self.show_codes.isChecked() else labeled_frame(workspace.data, workspace.codebook)
        fill_table(self.data_view, frame)
        self.variable_link.bind(self.data_view,frame.columns,columns=True)
        self.filter_variables()

    def change_tab(self,index):
        if index==3 and self.entry:
            self.refresh()
        self.host.rename_data_panel(self)
        self.variable_filters.setVisible(index<2)
        self.restore_variable_selection()

    def restore_variable_selection(self):
        index=self.tabs.currentIndex()
        if index in (0,1):
            self.variable_link.restore((self.data_view,self.variables_view)[index])

    def filter_variables(self):
        workspace=self.data_workspace
        matches=[]
        for column in workspace.data:
            info=workspace.codebook.get(column,{})
            matches.append(self.variable_filters.matches(column,info.get("original",column),variable_type(info)))
        for view in (self.data_view,self.variables_view):
            self.variable_link.filter(view,matches)
        self.restore_variable_selection()

    def show_revision(self, row):
        if row < 0:
            return
        from .desktop import fill_table
        try:
            revision = self.revisions[row]
            workspace, _ = self.host.store.load(revision["id"])
            log = workspace.log
            parent = revision.get("parent_id")
            if parent and any(item["id"]==parent for item in self.revisions):
                previous, _ = self.host.store.load(parent)
                if log[:len(previous.log)] == previous.log:
                    log = log[len(previous.log):]
            self.history_operations=log
            actions = pd.DataFrame([{"操作": ACTION_LABELS.get(a["action"], a["action"]),
                                     "变量": "、".join(a.get("trace",{}).get("outputs",())) or a["column"],
                                     "参数": a["value"], "依据": a["reason"]} for a in log],
                                   columns=["操作", "变量", "参数", "依据"])
            fill_table(self.processing_actions, actions)
            self.processing_actions.selectionModel().currentChanged.connect(lambda *_:self.update_history_code_buttons())
            self.update_history_code_buttons()
            fill_table(self.revision_data, workspace.data)
        except (OSError, ValueError, KeyError) as exc:
            self.host.notify(str(exc))

    def history_step(self):
        row=self.processing_actions.currentIndex().row()
        return self.history_operations[row].get("trace",{}) if 0<=row<len(self.history_operations) else {}

    def update_history_code_buttons(self):
        record=self.history_step()
        for button,language in ((self.history_python,"python"),(self.history_r,"r")):
            button.setEnabled(bool(record.get("code",{}).get(language)))

    def show_history_code(self,language):
        from .desktop import show_processing_code
        show_processing_code(self,self.history_step(),language)

    def show_run(self, row):
        self.run_button.setEnabled(row>=0)
        if row<0:
            self.run_summary.setPlainText("此数据集尚无已完成的分析。");return
        try:
            path = self.runs[row]["path"]
            plan = json.loads((path/"plan.json").read_text(encoding="utf-8"))
            result = json.loads((path/"results.json").read_text(encoding="utf-8"))
            summary = [f"方法：{result['method']}", f"研究方向：{plan.get('question') or '未填写'}"]
            if "steps" in result:
                summary.extend(f"{i}. {step['source']} · {step['method']} · {step['n_used']} 条有效记录"
                               for i, step in enumerate(result["steps"], 1))
            else:
                summary.append(f"使用样本：{result['n_used']} / {result['n_input']}")
            summary.extend(f"{key}：{value}" for key, value in result.get("metrics", {}).items())
            provenance=json.loads((path/"provenance.json").read_text(encoding="utf8"))
            for i,step in enumerate(provenance.get("steps",[]),1):
                config=step.get("plan",{})
                summary.extend([f"第 {i} 步 · {config.get('kind','')} · {step.get('source','')}",
                                json.dumps(config,ensure_ascii=False,indent=2)])
            if provenance.get("failed_steps"):
                summary.extend(["未完成步骤",*provenance["failed_steps"]])
            self.run_summary.setPlainText("\n".join(summary))
        except (OSError, ValueError, KeyError):
            self.run_summary.setPlainText("此分析的结果摘要无法读取，可尝试打开保存的报告。")

    def open_report(self):
        row = self.run_list.currentRow()
        if row>=0:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.runs[row]["path"]/"report.html")))


def write_dataset_export(path, workspace):
    """Export the current revision, with its variable table in workbook format."""
    extension = path.suffix.lower()
    if extension==".xlsx":
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            spreadsheet_safe(labeled_frame(workspace.data, workspace.codebook)).to_excel(writer, sheet_name="数据表", index=False)
            spreadsheet_safe(dictionary_frame(workspace.data, workspace.codebook)).to_excel(writer, sheet_name="变量表", index=False)
            if any(info.get("survey_encoding") for info in workspace.codebook.values()):
                spreadsheet_safe(workspace.data).to_excel(writer, sheet_name="编码数据", index=False)
    elif extension in {".csv", ".tsv"}:
        spreadsheet_safe(workspace.data).to_csv(path, sep="\t" if extension==".tsv" else ",", index=False, encoding="utf-8-sig")
    elif extension==".json":
        dump_json(path, workspace.data.to_dict(orient="records"))
    else:
        raise ValueError("请选择 Excel、CSV、TSV 或 JSON 格式。")


class WorkbenchMixin:
    def __init__(self, home=None, restore=True):
        super().__init__()
        from .desktop import ModelPanel
        self.home = Path(home) if home else user_data_dir()
        self.home.mkdir(parents=True, exist_ok=True)
        self.startup_marker = self.home/".workbench-started" if restore else None
        warehouse_path = self.home/"数据集仓库"
        start_on_home = restore and any(path.exists() for path in (
            self.startup_marker, warehouse_path, self.home/"appearance.json", self.home/"model_settings.json",
            self.home/"session"/"document.json",
        ))
        self.store = DatasetStore(warehouse_path)
        if restore:
            try:
                self.store.migrate_legacy(self.home/"session")
            except (OSError, ValueError, KeyError):
                self.statusBar().showMessage("旧项目未能自动存入仓库，原文件已保留。")
        self.panels = {}
        self.appearance_path = self.home/"appearance.json"
        self.theme_name, self.font_size, self.chart_color, self.chart_style = self.load_appearance()
        app = QApplication.instance()
        apply_theme(app, self.theme_name, self.font_size)
        self.apply_chart_appearance()
        self.fullscreen_dock = None
        self.fullscreen_return = None
        self._balance_on_show = not start_on_home
        self.setWindowTitle(f"{APP_NAME} · 数据分析工作台 {__version__}")
        self.setWindowIcon(app.windowIcon())
        self.resize(1440, 900)
        self.setMinimumSize(960, 640)
        self.setDockOptions(QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AnimatedDocks)
        self.home_page = HomePage(self)
        self.setCentralWidget(self.home_page)
        self.home_page.setVisible(start_on_home)
        self.build_window_manager()
        self.model = ModelPanel(self)
        self.warehouse = WarehousePanel(self)
        self.method_lessons = None
        permanent = {"model": self.model, "warehouse": self.warehouse, "method-lessons": QWidget(), "guide": GuidePanel()}
        for key, title, _, _ in ENTRIES:
            self.add_panel(key, title, permanent[key], base=True,
                           initially_visible=not start_on_home and key in {"model", "warehouse"})
        self.splitDockWidget(self.panels["model"], self.panels["warehouse"], Qt.Orientation.Horizontal)
        self.warehouse.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if self.startup_marker is not None:
            try:
                self.startup_marker.touch(exist_ok=True)
            except OSError:
                self.statusBar().showMessage("启动状态未能保存。", 5000)
            self.startup_marker = None
        if self._balance_on_show:
            self._balance_on_show = False
            QTimer.singleShot(10, self.balance_base_docks)

    def balance_base_docks(self):
        if {key for key, panel in self.panels.items() if panel.presentation == "visible"} != {"model", "warehouse"}:
            return
        self.layout().activate()
        size = self.width()//2
        self.resizeDocks([self.panels["model"], self.panels["warehouse"]], [size, size], Qt.Orientation.Horizontal)

    def build_window_manager(self):
        self.window_manager = WindowStrip(self)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.window_manager)
        self.window_manager.refresh_theme()

    def load_appearance(self):
        try:
            preferences = json.loads(self.appearance_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            preferences = {}
        if not isinstance(preferences, dict):
            preferences = {}
        theme = preferences.get("theme")
        size = preferences.get("font_size")
        color = preferences.get("chart_color")
        style = preferences.get("chart_style")
        return (theme if isinstance(theme, str) and theme in THEMES else DEFAULT_THEME,
                int(size) if size in FONT_SIZES else DEFAULT_FONT_SIZE,
                color if isinstance(color, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", color) else None,
                style if isinstance(style, str) and style in STYLES else "classic")

    def set_theme(self, name):
        if name not in THEMES or name==self.theme_name:
            return
        self.set_appearance(name, self.font_size)

    def set_font_size(self, size):
        if size in FONT_SIZES and size != self.font_size:
            self.set_appearance(self.theme_name, size)

    def set_appearance(self, name, size):
        if not self.save_appearance(name, size, self.chart_color, self.chart_style):
            self.window_manager.refresh_theme()
            return
        self.theme_name = name
        self.font_size = size
        apply_theme(QApplication.instance(), name, size)
        self.home_page.refresh_theme()
        self.window_manager.refresh_theme()

    def save_appearance(self, name, size, color, style):
        try:
            temporary = self.appearance_path.with_suffix(".tmp")
            dump_json(temporary, {"theme": name, "font_size": size, "chart_color": color, "chart_style": style})
            temporary.replace(self.appearance_path)
        except OSError as exc:
            self.notify(f"外观设置未能保存。{exc}")
            return False
        return True

    def choose_chart_appearance(self):
        dialog = ChartSettings(self, self.chart_color, self.chart_style, THEMES[self.theme_name].accent)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            color, style = dialog.color, dialog.style_picker.currentData()
            if self.save_appearance(self.theme_name, self.font_size, color, style):
                self.chart_color, self.chart_style = color, style
                self.apply_chart_appearance()

    def apply_chart_appearance(self):
        app = QApplication.instance()
        app.setProperty("research_agent_chart_color", self.chart_color)
        app.setProperty("research_agent_chart_style", self.chart_style)
        for plot in self.findChildren(ExplorationPlot):
            plot.update()

    def createPopupMenu(self):
        # Use the same menu actions as the window manager.
        return None

    def notify(self, message):
        QMessageBox.information(self, APP_NAME, message)

    def add_panel(self, key, title, panel, base=False, *, initially_visible=True):
        self.exit_fullscreen()
        dock = PanelDock(self, key, title, panel, base)
        visible = [p for p in self.panels.values() if p.presentation=="visible" and not p.isFloating()]
        self.panels[key] = dock
        area = Qt.DockWidgetArea.LeftDockWidgetArea
        anchor = max(visible, key=lambda p:p.width()*p.height(), default=None)
        model, warehouse = self.panels.get("model"), self.panels.get("warehouse")
        default_layout = (not base and len(visible)==2 and model in visible and warehouse in visible
                          and model.y()==warehouse.y() and abs(model.width()-warehouse.width())<30)
        if not base and anchor:
            area = self.dockWidgetArea(anchor)
        self.addDockWidget(area, dock)
        if not initially_visible:
            dock.presentation = "hidden"
            dock.hide()
            self.refresh_window_manager()
            return dock
        if default_layout:
            left = min(475, self.width()//3)
            self.place_beside_base_panels(dock, left)
        elif not base and anchor:
            orientation = Qt.Orientation.Horizontal if anchor.width() >= 1230 else Qt.Orientation.Vertical
            self.splitDockWidget(anchor, dock, orientation)
        dock.show()
        self.focus_panel(dock)
        return dock

    def refresh_window_manager(self):
        self.window_manager.refresh()

    def show_home(self):
        self.exit_fullscreen()
        for dock in self.panels.values():
            if dock.presentation == "visible":
                dock.presentation = "background"
                dock.hide()
        self.home_page.show()
        self.refresh_window_manager()

    def show_home_if_empty(self):
        if any(dock.presentation == "visible" for dock in self.panels.values()):
            self.refresh_window_manager()
        else:
            self.show_home()

    def place_beside_base_panels(self, dock, left_width):
        model, warehouse = self.panels["model"], self.panels["warehouse"]
        self.splitDockWidget(model, dock, Qt.Orientation.Horizontal)
        self.splitDockWidget(model, warehouse, Qt.Orientation.Vertical)
        self.resizeDocks([model, dock], [left_width, self.width() - left_width], Qt.Orientation.Horizontal)

    def focus_panel(self, dock):
        if self.fullscreen_dock is not dock:
            self.exit_fullscreen()
        if dock.key == "method-lessons" and self.method_lessons is None:
            from .lesson_panel import MethodLessonPanel
            self.method_lessons = MethodLessonPanel(self)
            dock.widget().setWidget(self.method_lessons)
            dock.panel = self.method_lessons
        first_lesson_layout = (
            dock.key == "method-lessons" and dock.presentation == "hidden"
            and {key for key, panel in self.panels.items() if panel.presentation == "visible"} == {"model", "warehouse"}
            and self.panels["model"].y() == self.panels["warehouse"].y()
            and not any(self.panels[key].isFloating() for key in ("model", "warehouse"))
        )
        self.home_page.hide()
        dock.presentation = "visible"
        dock.show()
        if first_lesson_layout:
            self.place_beside_base_panels(dock, min(375, max(235, self.width() // 4)))
        dock.raise_()
        if dock.isFloating():dock.activateWindow()
        self.refresh_window_manager()

    def minimize_panel(self, dock):
        if dock.base:
            return
        self.exit_fullscreen()
        dock.presentation = "minimized"
        dock.hide()
        self.show_home_if_empty()

    def toggle_fullscreen(self, dock):
        if self.fullscreen_dock is dock:
            self.exit_fullscreen()
            return
        self.focus_panel(dock)
        self.fullscreen_return = (self.saveState(), self.geometry(), self.windowState(), dock.features())
        self.fullscreen_dock = dock
        for other in self.panels.values():
            if other is not dock:
                other.hide()
        if dock.isFloating():
            dock.setFloating(False)
        dock.setFeatures(dock.features() & ~(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable))
        dock.show()
        self.showFullScreen()
        self.refresh_window_manager()

    def exit_fullscreen(self):
        if self.fullscreen_dock is None:
            return
        dock = self.fullscreen_dock
        state, geometry, window_state, features = self.fullscreen_return
        self.fullscreen_dock = None
        self.fullscreen_return = None
        dock.setFeatures(features)
        self.setWindowState(window_state)
        if not window_state & (Qt.WindowState.WindowMaximized | Qt.WindowState.WindowMinimized):
            self.setGeometry(geometry)
        self.restoreState(state)
        for dock in self.panels.values():
            dock.setVisible(dock.presentation=="visible")
        self.refresh_window_manager()

    def auto_arrange(self):
        self.exit_fullscreen()
        visible = [dock for dock in self.panels.values() if dock.presentation=="visible"]
        if not visible:
            self.statusBar().showMessage("先显示一个窗口，再自动排版。", 3500)
            return
        area = Qt.DockWidgetArea.LeftDockWidgetArea
        width = self.width()
        height = max(1, self.height()-self.window_manager.height())
        count = len(visible)
        preferred = min(max(1, width//420), max(1, round(sqrt(count*width/height))))
        required = ceil(count/max(1, height//210))
        columns = min(count, max(1, width//280), max(preferred, required))
        row_count = ceil(len(visible)/columns)
        base_size, extra = divmod(len(visible), row_count)
        rows, offset = [], 0
        for i in range(row_count):
            length = base_size + (1 if i<extra else 0)
            rows.append(visible[offset:offset+length])
            offset += length
        for dock in visible:
            if dock.isFloating():dock.setFloating(False)
            self.removeDockWidget(dock)
        for row in rows:
            self.addDockWidget(area, row[0], Qt.Orientation.Vertical)
        for row in rows:
            for left, right in zip(row, row[1:]):
                self.addDockWidget(area, right)
                self.splitDockWidget(left, right, Qt.Orientation.Horizontal)
        for dock in visible:
            dock.show()
        self.layout().activate()
        for row in rows:
            self.resizeDocks(row, [width//len(row)]*len(row), Qt.Orientation.Horizontal)
        self.resizeDocks([row[0] for row in rows], [height//row_count]*row_count, Qt.Orientation.Vertical)
        self.refresh_window_manager()

    def can_close_panel(self, dock):
        if not dock.base and getattr(dock.panel, "busy", False):
            self.notify("当前窗口的任务还在运行，完成后可以关闭。")
            return False
        return True

    def confirm_close(self, message):
        return QMessageBox.question(self, "关闭窗口", message,
                                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes

    def panel_closed(self, dock):
        if dock.base:
            dock.presentation = "hidden"
        else:
            self.panels.pop(dock.key, None)
        self.show_home_if_empty()

    def dock_for(self, panel):
        return next(dock for dock in self.panels.values() if dock.panel is panel)

    def closeEvent(self, event):
        if any(getattr(dock.panel, "busy", False) for dock in self.panels.values()):
            self.notify("还有任务正在运行，完成后可以退出。")
            event.ignore()
        elif any(not dock.base for dock in self.panels.values()) and not self.confirm_close(f"退出{APP_NAME}并关闭所有数据集窗口？未保存的编辑会丢失。"):
            event.ignore()
        else:
            self.exit_fullscreen()
            super().closeEvent(event)

    def workflow_for(self, kind, key):
        return next((dock for dock in self.panels.values()
                     if dock.key.startswith(kind+"-") and dock.panel.dataset_id==key), None)

    def conflict(self, kind, key):
        existing = self.workflow_for(kind, key)
        if existing is None:return False
        self.focus_panel(existing)
        self.notify(f"该数据集已打开“{existing.windowTitle()}”。请关闭该窗口后再切换流程。")
        return True

    def new_processing(self):
        from .desktop import ProcessingPanel
        names = {dock.panel.suggested_name for dock in self.panels.values()
                 if dock.key.startswith("process-") and dock.panel.dataset_id is None}
        name = "未命名数据集"
        number = 2
        while name in names:
            name = f"未命名数据集 {number}"
            number += 1
        panel = ProcessingPanel(self, name)
        self.add_panel("process-"+uuid.uuid4().hex, f"数据处理：{name}", panel)
        return panel

    def edit_dataset(self, key):
        from .desktop import ProcessingPanel
        if self.conflict("analysis", key):return None
        existing = self.workflow_for("process", key)
        try:
            if existing:
                if existing.panel.saved_preview_id:
                    existing.panel.begin_existing(self.store.current(key))
                else:
                    existing.panel.return_to_editor()
                self.focus_panel(existing)
                return existing.panel
            entry = self.store.current(key)
            panel = ProcessingPanel(self, entry["name"])
            panel.begin_existing(entry)
            self.add_panel("process-"+uuid.uuid4().hex, f"数据处理：{entry['name']}", panel)
            return panel
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
            return None

    def open_analysis(self, key=None):
        from .desktop import AnalysisPanel
        if not self.store.datasets():return None
        if key and self.conflict("process", key):return None
        existing = self.workflow_for("analysis", key)
        if existing:
            if key:
                existing.panel.hide_dataset_selection()
            self.focus_panel(existing)
            return existing.panel
        panel = AnalysisPanel(self, show_selection=key is None)
        title = "数据分析：选择数据"
        if key:
            try:
                entry = self.store.current(key)
                panel.activate_dataset(entry)
                title = f"数据分析：{entry['name']}"
            except (OSError, ValueError, KeyError) as exc:
                panel.deleteLater()
                self.notify(str(exc))
                return None
        self.add_panel("analysis-"+uuid.uuid4().hex, title, panel)
        return panel

    def bind_analysis(self, panel, key):
        if panel.busy or self.conflict("process", key):return
        if panel.dataset_id == key:
            panel.set_analysis_stage(1)
            return
        existing = self.workflow_for("analysis", key)
        if existing:
            self.focus_panel(existing)
            return
        try:
            entry = self.store.current(key)
            panel.activate_dataset(entry)
            self.dock_for(panel).setWindowTitle(f"数据分析：{entry['name']}")
            self.refresh_window_manager()
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))

    def rename_processing_panel(self, panel, name):
        self.dock_for(panel).setWindowTitle(f"数据处理：{name}")
        self.refresh_window_manager()

    def dataset_saved(self, panel, entry):
        key = self.store.key(entry)
        self.rename_processing_panel(panel, entry["name"])
        self.warehouse.refresh(key)
        self.refresh_choosers()
        self.refresh_dataset_view(key)

    def finish_processing(self, panel, *, analyze=True):
        key = panel.dataset_id
        if self.dock_for(panel).close():
            if analyze:
                self.open_analysis(key)
            else:
                self.warehouse.refresh(key)
                self.focus_panel(self.panels["warehouse"])

    def return_analysis_to_editor(self, panel):
        if panel.dataset_id and not panel.busy:
            key = panel.dataset_id
            if self.dock_for(panel).close():
                return self.edit_dataset(key)

    def open_data(self, key, tab=0):
        existing = self.panels.get("data-"+key)
        if existing:
            existing.panel.refresh()
            existing.panel.tabs.setCurrentIndex(tab)
            self.focus_panel(existing)
            return existing.panel
        try:
            panel = DataPanel(self, key)
            panel.tabs.setCurrentIndex(tab)
            self.add_panel("data-"+key, f"{panel.TAB_NAMES[tab]}：{panel.entry['name']}", panel)
            return panel
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
            return None

    def rename_data_panel(self, panel):
        dock = self.panels.get("data-"+panel.dataset_id)
        if dock and panel.entry:
            dock.setWindowTitle(f"{panel.TAB_NAMES[panel.tabs.currentIndex()]}：{panel.entry['name']}")
            self.refresh_window_manager()

    def refresh_dataset_view(self, key):
        dock = self.panels.get("data-"+key)
        if dock:
            try:
                dock.panel.refresh()
                self.rename_data_panel(dock.panel)
            except (OSError, ValueError, KeyError) as exc:
                self.notify(str(exc))

    def refresh_choosers(self):
        for dock in self.panels.values():
            if dock.key.startswith("analysis-") and dock.panel.dataset_id is None:
                dock.panel.refresh_selection()

    def rename_dataset(self, key, name=None):
        try:
            current = self.store.current(key)
            if name is None:
                name, agreed = QInputDialog.getText(self, "重命名数据集", "新名称", text=current["name"])
                if not agreed:return None
            entry = self.store.rename(current["id"], name)
            self.warehouse.refresh(key)
            self.refresh_choosers()
            self.refresh_dataset_view(key)
            process = self.workflow_for("process", key)
            if process:
                process.panel.suggested_name = entry["name"]
                process.panel.dataset_name.blockSignals(True)
                process.panel.dataset_name.setText(entry["name"])
                process.panel.dataset_name.blockSignals(False)
                self.rename_processing_panel(process.panel, entry["name"])
            analysis = self.workflow_for("analysis", key)
            if analysis:
                analysis.panel.workspace.source = entry["name"]
                analysis.panel.active_dataset_info = entry
                analysis.setWindowTitle(f"数据分析：{entry['name']}")
            self.refresh_window_manager()
            return entry
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
            return None

    def delete_dataset(self, key):
        try:
            entry = self.store.current(key)
            linked = [dock for dock in self.panels.values() if getattr(dock.panel, "dataset_id", None)==key]
            if any(getattr(dock.panel, "busy", False) for dock in linked):
                self.notify("该数据集还有任务正在运行，完成后可以删除。")
                return False
            if not self.confirm_dataset_deletion(entry["name"]):
                return False
            self.store.trash(key)
            for dock in linked:
                dock.close()
            self.warehouse.refresh()
            self.refresh_choosers()
            self.statusBar().showMessage(f"已将“{entry['name']}”移至回收站。", 5000)
            return True
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
            return False

    def confirm_dataset_deletion(self, name):
        message = f"将“{name}”移至回收站？\n关联窗口会关闭，未保存的编辑会丢失。可从回收站恢复已保存版本和分析记录。"
        return QMessageBox.question(self, "删除数据集", message,
                                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes

    def open_trash(self):
        from .desktop import button
        dialog = QDialog(self)
        dialog.setWindowTitle("数据集回收站")
        dialog.resize(460, 310)
        layout = QVBoxLayout(dialog)
        status = QLabel()
        listing = QListWidget()
        layout.addWidget(status)
        layout.addWidget(listing, 1)

        def reload():
            listing.clear()
            for entry in self.store.trashed():
                item = QListWidgetItem(entry["name"])
                item.setData(Qt.ItemDataRole.UserRole, entry["id"])
                listing.addItem(item)
            status.setText("选择一个数据集" if listing.count() else "回收站为空")
            update_actions()

        def apply(permanent=False):
            item = listing.currentItem()
            if item is None:
                return
            key = item.data(Qt.ItemDataRole.UserRole)
            if permanent:
                if not self.confirm_close(f"永久删除“{item.text()}”及其仓库版本？共享来源会保留供其他数据集使用。"):
                    return
                try:
                    self.store.purge_trashed(key)
                except (OSError, ValueError) as exc:
                    self.notify(str(exc))
                self.warehouse.refresh()
            else:
                self.restore_dataset(key)
            reload()

        def update_actions():
            selected = listing.currentItem() is not None
            remove.setEnabled(selected)
            restore.setEnabled(selected)

        actions = QHBoxLayout()
        actions.addStretch()
        remove = button("删除", lambda: apply(permanent=True))
        remove.setObjectName("deleteDataset")
        restore = button("恢复", lambda: apply(), True)
        actions.addWidget(remove)
        actions.addWidget(restore)
        actions.addWidget(button("取消", dialog.reject))
        layout.addLayout(actions)
        listing.currentItemChanged.connect(update_actions)
        reload()
        dialog.exec()

    def restore_dataset(self, key):
        try:
            self.store.restore_trashed(key)
            self.warehouse.refresh(key)
            self.refresh_choosers()
            self.statusBar().showMessage("数据集已恢复。", 5000)
            return True
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
            return False

    def export_dataset(self, key):
        formats = {"Excel 工作簿 (*.xlsx)":".xlsx", "CSV (*.csv)":".csv", "TSV (*.tsv)":".tsv", "JSON (*.json)":".json"}
        try:
            entry = self.store.current(key)
            default = re.sub(r'[<>:"/\\|?*]', "_", entry["name"]) + ".xlsx"
            filename, selected = QFileDialog.getSaveFileName(self, "导出数据集", default, ";;".join(formats))
            if not filename:return
            path = Path(filename)
            extension = formats[selected]
            if path.suffix.lower()!=extension:path = path.with_suffix(extension)
            if path != Path(filename) and path.exists() and not self.confirm_close(f"覆盖已有导出文件“{path.name}”？"):
                return
            workspace, _ = self.store.load(entry["id"])
            write_dataset_export(path, workspace)
            self.statusBar().showMessage(f"已导出 {path.name}", 5000)
        except (OSError, ValueError, KeyError) as exc:
            self.notify(str(exc))
