"""Regenerate help screenshots in an isolated profile, without network access."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pandas as pd
from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox, QPushButton

from research_agent.data import read_dataset
from research_agent.desktop import MainWindow, configure_app
from research_agent.exploration import ExplorationIssue, ExplorationReview
from research_agent.usage_guide import ASSETS, DEMO_FILE


def mark(root, target):
    widget, rect = target if isinstance(target, tuple) else (target, target.rect())
    return QRect(widget.mapTo(root, rect.topLeft()), rect.size())


def capture(name, root, *targets, height=None):
    QTest.qWait(70)
    shot = root.grab()
    with QPainter(shot) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        accent = QColor("#bb472c")
        for i, target in enumerate(targets, 1):
            rect = mark(root, target).intersected(root.rect()).adjusted(2, 2, -2, -2)
            if rect.isEmpty():
                raise RuntimeError(f"{name} 的第 {i} 个标注区域未显示")
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(accent, 3))
            painter.drawRoundedRect(rect, 5, 5)
            badge = QRect(min(rect.right() - 19, shot.width() - 22), max(rect.top() - 9, 2), 21, 21)
            painter.setBrush(accent)
            painter.drawEllipse(badge)
            painter.setPen(QColor("white"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(i))
    if height is not None:
        shot = shot.copy(0, 0, shot.width(), height)
    assert shot.save(str(ASSETS / f"{name}.png"))


def wait_for(panel):
    stop = monotonic() + 90
    while panel.busy and monotonic() < stop:
        QApplication.processEvents()
        sleep(.02)
    assert not panel.busy, "示范计算超时"


def button_named(widget, caption):
    return next(button for button in widget.findChildren(QPushButton) if button.text() == caption)


def demo():
    rng = np.random.default_rng(36)
    groups = np.array(["步行", "公交", "骑行"])
    mode = rng.permutation(np.tile(np.arange(3), 24))
    books = rng.poisson(np.take([3.1, 4.2, 2.7], mode))
    minutes = np.rint(24 + 4 * books + rng.normal(0, 8, len(mode))).clip(8).astype(int)
    frame = pd.DataFrame({
        "记录编号": [f"L{i:03}" for i in range(1, len(mode) + 1)],
        "到馆方式": groups[mode],
        "借阅册数": books,
        "停留分钟": minutes,
        "到馆时段": rng.choice(["上午", "下午", "晚间"], len(mode)),
        "满意度": rng.choice(["一般", "满意", "很满意"], len(mode), p=[.16, .53, .31]),
    })
    frame.loc[8, "满意度"] = None
    return frame


def screenshots(home):
    app = QApplication([])
    configure_app(app)
    host = MainWindow(home=home, restore=False)
    messages = []
    host.notify = messages.append
    host.confirm_close = lambda _: True
    host.resize(1440, 860)
    host.show()
    host.show_home()
    bar = host.window_manager
    capture("home", host, bar.home_button, host.home_page.cards["warehouse"], host.home_page.cards["guide"])

    host.home_page.cards["model"].click()
    model = host.model
    model.provider_choice.setCurrentText("自定义兼容服务 / 本地模型")
    model.endpoint.setText("https://api.example.invalid/v1")
    model.model_name.setText("demo-model")
    model.profile_name.setText("示范模型")
    capture("model", model, model.provider_choice, model.model_name, model.provider_test_button, height=405)
    model.save_model_button.click()
    config = model.saved_provider(model.profile_choice.currentData())
    assert config and not config.api_key

    def capture_consent():
        dialog = QApplication.activeModalWidget()
        try:
            capture("consent", dialog, dialog.button(QMessageBox.StandardButton.No))
        finally:
            dialog.done(QMessageBox.StandardButton.No)

    QTimer.singleShot(100, capture_consent)
    assert not model.model_consent(config, planning=True)
    host.focus_panel(host.panels["warehouse"])
    dock = host.panels["warehouse"]
    capture("windows", host, bar.home_button, bar.buttons["model"], dock.close_button, height=125)

    host.show_home()
    editor = host.new_processing()
    raw = (ASSETS / DEMO_FILE).read_bytes()
    frame, book = read_dataset(raw, DEMO_FILE)
    editor.accept_data(frame, DEMO_FILE, raw, codebook=book)
    capture("prepare", editor, editor.import_title, editor.generate_button, height=300)
    editor.generate_proposal()
    capture("variables", editor, editor.proposal_table.horizontalHeader(), editor.custom_toggle)
    editor.editor_tabs.setCurrentIndex(1)
    index = editor.editor_data.model().index(0, editor._editor_frame.columns.get_loc("停留分钟"))

    original_input = QInputDialog.getMultiLineText

    def edit(parent, title, caption, initial):
        def accept():
            dialog = QApplication.activeModalWidget()
            capture("cell", dialog)
            dialog.accept()
        QTimer.singleShot(100, accept)
        return original_input(parent, title, caption, "45")

    with patch.object(QInputDialog, "getMultiLineText", edit):
        editor.editor_data.doubleClicked.emit(index)
    assert editor._editor_frame["停留分钟"].iloc[0] == 45, messages
    editor.preview_dataset()
    editor.set_dataset_sample("independent")
    capture("save", editor, editor.preview_tabs.tabBar(), editor.sample_type_button, editor.save_dataset_button)
    editor.save_dataset()
    key = editor.dataset_id
    assert key, messages
    host.dock_for(editor).close()

    warehouse = host.warehouse
    host.focus_panel(host.panels["warehouse"])
    entry = warehouse.table.topLevelItem(0)
    warehouse.toggle_row(entry, 0)
    controls = warehouse.table.itemWidget(entry.child(0), 0)
    capture("warehouse", warehouse, warehouse.generate_button, controls)

    host.show_home()
    analysis = host.open_analysis(key)
    analysis.explore_tabs.setCurrentIndex(1)
    capture("explore", analysis, analysis.explore_tabs.tabBar(), analysis.explore_button)
    fact = next(item for item in analysis.exploration["evidence"] if item["kind"] == "quality")
    review = ExplorationReview(findings=[], issues=[ExplorationIssue(
        evidence_id=fact["id"], kind="method", concern="满意度字段有一处空白。",
        rationale="比较满意度前，应确认空白代表跳题还是未填写。",
        check="对照该行的原始记录，并用有效记录作为满意度比例的分母。",
    )])
    with patch.object(analysis, "model_consent", return_value=True), \
         patch("research_agent.desktop.model_exploration", return_value=review):
        analysis.generate_exploration(config)
        wait_for(analysis)
    audit = analysis.explore_audit_view
    assert analysis.explore_tabs.currentIndex() == analysis.corrections_tab
    capture("review", analysis, audit.case_table, audit.choices["保留本机结果"])
    audit.choices["保留本机结果"].click()
    analysis.show_local_exploration()
    analysis.set_analysis_stage(2)
    analysis.generate_local_directions()
    analysis.add_saved_direction("比较不同到馆方式的借阅册数差异")
    capture("direction", analysis, analysis.conclusion_tabs.tabBar(), analysis.generate_direction_button, analysis.compare_plan_button)
    analysis.generate_local_options()
    assert analysis.options and analysis.options.steps, messages
    capture("plan", analysis, analysis.proposal_tabs.tabBar(), analysis.adopt_plan_button)
    analysis.adopt_option()
    analysis.planning_tabs.setCurrentWidget(analysis.manual_planning)
    analysis.method_browser.select("descriptive")
    analysis.variables.set_selected(["借阅册数", "停留分钟"])
    analysis.run_manual_result()
    wait_for(analysis)
    assert analysis.manual_result_tabs.count(), messages
    capture("manual", analysis, button_named(analysis, "生成记录"), analysis.variables, analysis.manual_result_tabs.tabBar())
    analysis.add_manual_step()
    analysis.plan_queue.setCurrentRow(0)
    analysis.preview_scheduled_step()
    wait_for(analysis)
    dialog = QApplication.activeWindow()
    if dialog is not host and dialog is not None:
        dialog.close()
    analysis.analysis_confirmed.setChecked(True)
    capture("queue", analysis, button_named(analysis, "执行记录"), analysis.selection_actions, analysis.run_button)
    analysis.compute()
    wait_for(analysis)
    assert analysis.run_directory, messages
    capture("report", analysis, analysis.export_menu_button, analysis.result_tabs.tabBar())
    host.show_home()
    data = host.open_data(key, 3)
    history_page = list(data.preview_histories).index("生成记录")
    data.history_tabs.setCurrentIndex(history_page + 3)
    assert all(records.count() for _, _, _, records in data.preview_histories.values())
    capture("history", data, data.history_tabs.tabBar())

    host.show_home()
    host.home_page.cards["method-lessons"].click()
    practice = host.method_lessons
    practice.method_browser.select("viz_hist")
    capture("lesson", practice, practice.method_browser, practice.lesson_tabs.tabBar())
    practice.advanced_parameters.set_values({"bins": 8})
    practice.manual_run_button.click()
    wait_for(practice)
    capture("lesson-run", practice, practice.manual_result_tabs.tabBar())
    host.show_home()
    settings = bar.theme_button
    menu = settings.menu()
    menu.popup(settings.mapToGlobal(QPoint(0, settings.height())))
    capture("settings", menu, (menu, menu.actionGeometry(menu.actions()[2])))
    menu.close()
    host.close()
    app.processEvents()


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    demo().to_csv(ASSETS / DEMO_FILE, index=False, encoding="utf-8-sig")
    with TemporaryDirectory(prefix="k-guide-") as directory:
        screenshots(Path(directory))
