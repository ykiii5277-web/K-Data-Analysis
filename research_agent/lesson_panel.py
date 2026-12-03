"""Case-based practice using the same form and computation as manual analysis."""
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QTabWidget,
                               QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

from .analysis import run_analysis
from .analysis_types import needs_outcome, prepare_variable_data
from .charts import create_charts
from .desktop import (ANALYSIS_LOCK, ManualAnalysisMixin, QComboBox, WorkPanel, add_result_tables,
                      button, result_charts, table)
from .lesson_code import export_lesson_bundle, lesson_scripts, lesson_source_location
from .lesson_guidance import output_guide, parameter_sections, parameter_table
from .lesson_results import result_html, result_sections
from .manual_parameters import FIELD_ROLES, SUMMARY_METHODS, parameter_captions, variable_label
from .method_lessons import REGRESSION_CASES, make_lesson
from .variable_info import dictionary_frame
from .workspace import Workspace


class MethodLessonPanel(ManualAnalysisMixin, WorkPanel):
    def __init__(self, host):
        super().__init__(host)
        self.workspace = Workspace()
        self.lesson = None
        self._changing_lesson = False
        self._has_findings = False
        self.design = QComboBox()
        self.design.addItem("独立样本", "independent")
        self.design.addItem("配对 / 重复测量", "paired")
        self.build_manual_planning(practice=True)
        self.layout().addWidget(self.manual_planning, 1)
        self.manual_splitter.setSizes([190, 295, 575])
        self.example_status = QLabel()
        self.example_status.setTextFormat(Qt.TextFormat.PlainText)
        self.example_status.setWordWrap(True)
        self.example_status.setObjectName("muted")
        result_layout = self.manual_splitter.widget(2).layout()
        result_layout.insertWidget(0, self.example_status)
        self.lesson_tabs = QTabWidget()
        result_layout.removeWidget(self.manual_result_tabs)
        result_layout.addWidget(self.lesson_tabs, 1)
        self.guide = QTextBrowser()
        self.lesson_tabs.addTab(self.guide, "案例引导")
        self.result_tab = QWidget()
        QVBoxLayout(self.result_tab).addWidget(self.manual_result_tabs)
        self.task_type.currentIndexChanged.connect(self.change_lesson_task)
        self.method_browser.select("frequency")

    def saved_direction_text(self):
        return self.lesson.scenario

    def study_pairing_field(self):
        return self.lesson.plan.subject

    def select_manual_method(self, kind):
        if kind != self.manual_method:
            self.load_lesson(kind)

    def change_lesson_task(self, *_):
        if self._changing_lesson or self.manual_method not in REGRESSION_CASES:
            return
        task = self.task_type.currentData()
        if task != self.lesson.plan.task:
            self.load_lesson(self.manual_method, task)

    def load_lesson(self, kind, task="classification"):
        self._changing_lesson = True
        try:
            self.lesson = lesson = make_lesson(kind, task)
            self.workspace.data, self.workspace.codebook = lesson.frame, lesson.book
            self.design.setCurrentIndex(self.design.findData(lesson.plan.design))
            super().select_manual_method(kind)
            self.reset_example()
        finally:
            self._changing_lesson = False
        while self.lesson_tabs.count() > 1:
            widget = self.lesson_tabs.widget(1)
            self.lesson_tabs.removeTab(1)
            if widget is not self.result_tab:
                widget.deleteLater()
        self.lesson_tabs.addTab(table(lesson.frame), "数据表")
        self.lesson_tabs.addTab(table(dictionary_frame(lesson.frame, lesson.book)), "变量表")
        self.lesson_tabs.addTab(self.result_tab, "运行结果")
        self.lesson_tabs.setTabEnabled(self.lesson_tabs.indexOf(self.result_tab), False)
        self.lesson_tabs.setCurrentWidget(self.guide)
        self.example_status.setText(f"{lesson.title} · 模拟数据 · {len(lesson.frame):,} 条记录")

    def reset_example(self):
        plan = self.lesson.plan.model_copy(update={"chart_color": self.host.chart_color, "chart_style": self.host.chart_style})
        self.load_manual_form(plan)
        self.loaded_manual_plan = None
        self.render_guide()

    def clear_manual_result(self):
        super().clear_manual_result()
        if hasattr(self, "result_tab"):
            index = self.lesson_tabs.indexOf(self.result_tab)
            if index >= 0:
                if self.lesson_tabs.currentIndex() == index:
                    self.lesson_tabs.setCurrentWidget(self.guide)
                self.lesson_tabs.setTabEnabled(index, False)
            if self.lesson and self._has_findings and not self._changing_lesson:
                self.render_guide()
        self._has_findings = False

    @staticmethod
    def field_captions(plan):
        titles = []
        for role in FIELD_ROLES:
            if role == "outcome" and (plan.kind in SUMMARY_METHODS or not needs_outcome(plan.kind, plan.variables)):
                continue
            value = getattr(plan, role)
            if value:
                label = variable_label(plan.kind, "costs" if role == "cost_variables" else role)
                titles.append(f"{label}为{'、'.join(value) if isinstance(value, list) else value}")
        if plan.subject:
            titles.append(f"按{plan.subject}配对")
        titles.append(f"样本类型为{'配对 / 重复测量' if plan.design == 'paired' else '独立样本'}")
        return titles

    def render_guide(self, findings=None):
        lesson = self.lesson
        sections = [
            f"<h2>{escape(lesson.title)}</h2><p>{escape(lesson.scenario)}</p>",
            f"<h3>查看案例</h3><p>{escape(lesson.observation)} 可在变量表核对字段类型、单位与编码。</p>",
            "<h3>设置参数并运行</h3><p>表单已填入本案例的推荐配置。先运行一次，再根据下表理解每项参数会改变什么。</p>",
        ]
        for name, rows in parameter_sections(lesson.plan):
            if rows:
                sections.append(f"<h4>{escape(name)}</h4>" + parameter_table(rows))
        sections.append("<h3>解读输出</h3>" + "".join(f"<p>{escape(item)}</p>" for item in output_guide(lesson)))
        if findings:
            name, lines = findings[0]
            sections.append(f"<h4>本次运行 · {escape(name)}</h4><p>{escape(lines[0])}</p>"
                            "<p>逐表解读见「运行结果 → 结果解读」。</p>")
        self.guide.setHtml("".join(sections))

    def run_manual_result(self):
        if self.busy:
            return
        lesson = self.lesson
        try:
            plan = self.make_plan()
            plan = plan.model_copy(update={"chart_color": self.host.chart_color, "chart_style": self.host.chart_style})
            data = prepare_variable_data(lesson.frame, plan, lesson.book)
        except ValueError as exc:
            return self.notify(str(exc))
        revision = self.manual_revision

        def calculate():
            with ANALYSIS_LOCK, TemporaryDirectory(prefix="method-lesson-") as temporary:
                result = run_analysis(data, plan)
                charts = create_charts(data, plan, result, Path(temporary), formats=("png",))
                return result, [path.read_bytes() for path in charts]

        def done(value):
            if revision != self.manual_revision:
                return
            self.clear_manual_result()
            result, images = value
            findings = result_sections(lesson, plan, result)
            self.render_guide(findings)
            self._has_findings = True
            self.manual_result_status.setText(f"本次纳入 {result.n_used:,} 条 · 排除 {result.n_dropped:,} 条")
            overview = QTextBrowser()
            overview.setHtml(f"<h2>{escape(lesson.title)}</h2>"
                             f"<p>{escape(lesson.scenario)}</p>" + result_html(findings))
            self.manual_result_tabs.addTab(overview, "结果解读")
            add_result_tables(self.manual_result_tabs, result, compact=True)
            if images:
                pixmaps = []
                for image in images:
                    pixmap = QPixmap()
                    pixmap.loadFromData(image)
                    pixmaps.append(pixmap)
                self.manual_result_tabs.addTab(result_charts(pixmaps, max(320, self.guide.width() - 25)), "图表")
            self.add_code_tab(lesson, plan, data)
            self.manual_result_tabs.show()
            index = self.lesson_tabs.indexOf(self.result_tab)
            self.lesson_tabs.setTabEnabled(index, True)
            self.lesson_tabs.setCurrentIndex(index)

        self.execute(calculate, done, "运行示例")

    def add_code_tab(self, lesson, plan, data):
        sources = lesson_scripts(lesson, plan, self.field_captions(plan), parameter_captions(plan))
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel("复制所选语言的完整脚本，按开头的清单准备环境并修改输入路径。导出练习包可取得本例的输入数据。")
        note.setWordWrap(True)
        layout.addWidget(note)
        languages = QTabWidget()
        for name, source in zip(("Python", "R"), sources):
            editor = QTextEdit()
            editor.setReadOnly(True)
            editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            editor.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
            editor.setPlainText(source)
            languages.addTab(editor, name)
        layout.addWidget(languages, 1)
        file, function = lesson_source_location(plan.kind)
        location = QLabel(f"练习包也附有可阅读的源码：method_core/{file}，入口为 {function}。")
        location.setWordWrap(True)
        layout.addWidget(location)
        actions = QHBoxLayout()
        actions.addWidget(button("复制当前代码", lambda: QApplication.clipboard().setText(languages.currentWidget().toPlainText())))
        actions.addWidget(button("导出练习包", lambda: self.export_example(lesson, plan, data, sources), primary=True))
        actions.addStretch()
        layout.addLayout(actions)
        self.manual_result_tabs.addTab(page, "Python / R")

    def export_example(self, lesson, plan, data, sources):
        filename, _ = QFileDialog.getSaveFileName(self, "导出方法练习包", f"{lesson.title}_练习.zip", "ZIP (*.zip)")
        if filename:
            try:
                export_lesson_bundle(Path(filename).with_suffix(".zip"), lesson, plan, data, sources)
            except (OSError, ValueError) as exc:
                self.notify(f"练习包未能导出。{exc}")
            else:
                self.host.statusBar().showMessage("练习包已导出。", 4000)
