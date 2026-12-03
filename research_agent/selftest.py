"""Acceptance checks also executed from the actual portable EXE."""
import json
import os
from pathlib import Path
from time import sleep


def run_selftest(output):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtTest import QTest
    from .desktop import MainWindow, configure_app
    from .analysis import run_analysis
    from .models import AnalysisPlan
    import numpy as np
    import pandas as pd

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    configure_app(app)
    assert app.applicationDisplayName() == "K来数分" and not app.windowIcon().isNull()
    bench = MainWindow(home=output/"home", restore=False)
    messages = []
    bench.notify = messages.append
    bench.confirm_close = lambda _: True
    bench.show();QTest.qWait(80)
    assert list(bench.panels)==["model","warehouse","method-lessons","guide"] and not bench.warehouse.analysis_button.isEnabled()
    assert bench.font_size == 15 and bench.window_manager.font_actions[15].isChecked()
    assert abs(bench.panels["model"].width()-bench.panels["warehouse"].width())<24
    theme_menu=bench.window_manager.theme_actions
    assert list(theme_menu)==["燕麦","黑白","蓝白","青绿","夏橘","科技蓝","护眼"]
    theme_menu["科技蓝"].trigger();assert bench.theme_name=="科技蓝" and theme_menu["科技蓝"].isChecked()
    app.processEvents();bench.grab().save(str(output/"00_dark_theme.png"))
    theme_menu["燕麦"].trigger();assert bench.theme_name=="燕麦"
    bench.grab().save(str(output/"00_workbench.png"))
    def menu_action(key, name):
        bench.window_manager.prepare_menu(key)
        menu=bench.window_manager.buttons[key].menu()
        next(action for action in menu.actions() if action.text()==name).trigger()
    menu_action("model","关闭");assert bench.panels["model"].isHidden() and len(bench.window_manager.buttons)==4
    menu_action("model","显示");assert not bench.panels["model"].isHidden()
    window = bench.new_processing()
    from PySide6.QtCore import Qt
    from .data import demo_data,read_table
    from . import discovery
    from .discovery import CleaningSuggestion,CleaningSuggestions,plan_field_catalog
    from .catalog import CATEGORIES,METHODS
    from .preprocessing import CleaningAction
    import io
    checks=[]
    assert window.flow.currentIndex()==0 and window.draft.data.empty
    window.grab().save(str(output/"01_empty_import.png"))
    checks += ["empty_warehouse_with_base_docks","base_docks_split_equally","restore_hidden_base_panel","start_generation_from_warehouse","seven_themes_in_toolbar","theme_switch_updates_app"]
    from .data import read_dataset
    import pyreadstat
    import xlrd
    stat_path = output / "sample.sav"
    pyreadstat.write_sav(pd.DataFrame({"group": [1., 2.]}), stat_path,
                         variable_value_labels={"group": {1: "对照", 2: "处理"}})
    frame, codebook = read_dataset(stat_path.read_bytes(), stat_path.name)
    assert frame["group"].tolist() == [1., 2.] and list(codebook["group"]["value_labels"].values()) == ["对照", "处理"]
    text = "分组\t值\n甲\t2\n乙\t4\n".encode("utf-16")
    assert read_dataset(text, "测试.txt")[0]["值"].tolist() == [2, 4]
    assert xlrd.open_workbook
    checks += ["spss_reader_and_encoding_labels", "utf16_txt_reader", "legacy_excel_reader_available"]
    data=demo_data()
    data["所用时间"]=[f"{80+i*7}秒" for i in range(len(data))]
    data["1、您的性别是？"]=["男","女"]*(len(data)//2)
    data["信息渠道（多选）"]=["朋友;短视频","朋友"]*(len(data)//2)
    buffer=io.BytesIO();data.to_excel(buffer,index=False,engine="openpyxl")
    imported=read_table(buffer.getvalue(),"survey.xlsx");window.accept_data(imported,"survey.xlsx",buffer.getvalue())
    assert window.flow.currentIndex()==0 and not window.preparation_options.isHidden() and not window.plans and len(window.store.list())==1
    window.grab().save(str(output/"02_choose_generator.png"))
    window.generate_proposal();local=window.current_plan();original=window.draft.data.copy(deep=True)
    assert not local.checked and not local.recycled
    assert all(not a.selected for a in local.optional if a.action in {"multiselect","deduplicate"})
    column="1、您的性别是？";row=list(local.rows).index(column)
    window.proposal_table.item(row,2).setText("性别_人工编辑")
    window.show_judgment(column);app.processEvents();window.grab().save(str(output/"03_inline_edit_and_judgment.png"))
    def save_profile(provider, name):
        bench.model.new_profile()
        bench.model.provider_choice.setCurrentText(provider)
        bench.model.model_name.setText(name)
        bench.model.save_model_button.click()
    def processing_action(menu, name):
        menu.refresh_choices()
        return next(action for action in menu.actions() if action.text()==name)
    save_profile("DeepSeek","configured-deepseek-test")
    save_profile("通义千问 Qwen","alternate-qwen-test")
    assert processing_action(window.generate_button.menu(),"本机处理").isEnabled()
    assert processing_action(window.generate_button.menu(),"alternate-qwen-test处理").isEnabled()
    identifier=next(f["id"] for f in plan_field_catalog(original)["fields"] if f["name"]==column)
    calls=[]
    def fake_call(config,system,payload,schema):
        calls.append(payload)
        return CleaningSuggestions(actions=[CleaningSuggestion(action="rename",column="虚构字段" if len(calls)==1 else identifier,value="模型性别",reason="审核后采用")])
    saved_call,saved_execute,saved_consent=discovery.structured_call,window.execute,window.model_consent
    try:
        discovery.structured_call=fake_call
        window.execute=lambda function,done,task_label="任务":done(function())
        window.model_consent=lambda config:True
        processing_action(window.generate_button.menu(),"configured-deepseek-test处理").trigger()
    finally:
        discovery.structured_call,window.execute,window.model_consent=saved_call,saved_execute,saved_consent
    assert len(calls)==2 and window.current_plan().rows[column]["name"]=="模型性别"
    assert window.plans["local"].rows[column]["name"]=="性别_人工编辑"
    pd.testing.assert_frame_equal(window.draft.data,original)
    assert not window.store.datasets() and len(window.store.list())==1
    checks += ["xlsx_import_original_auto_saved","generation_does_not_change_data","no_automatic_column_addition_or_removal","inline_edit_and_details","multiple_model_choices","model_field_binding_and_retry","separate_local_model_drafts"]
    window.select_plan("local");window.preview_dataset()
    assert window._preview["full"].shape==original.shape
    assert window._preview["full"]["所用时间"].iloc[0]==80
    app.processEvents();window.grab().save(str(output/"04_preview_save.png"))
    window.dataset_name.setText("调查整理");window.set_dataset_sample("independent");window.save_dataset();first=window.saved_preview_id;key=window.dataset_id
    assert first and len(bench.store.datasets())==1
    assert bench.open_analysis(key) is None and "请关闭" in messages.pop()
    row=bench.warehouse.table.currentItem()
    bench.warehouse.toggle_row(row,0);assert row.isExpanded() and row.child(0).isFirstColumnSpanned()
    from PySide6.QtWidgets import QPushButton
    controls=bench.warehouse.table.itemWidget(row.child(0),0).findChildren(QPushButton)
    assert len(controls)==6 and controls[-1].text()=="删除"
    view=bench.open_data(key);assert view.tabs.currentIndex()==0
    view_dock=bench.dock_for(view)
    menu_action(view_dock.key,"最小化");assert view_dock.isHidden() and view_dock.key in bench.window_manager.buttons
    menu_action(view_dock.key,"显示");assert not view_dock.isHidden()
    geometry=bench.geometry()
    view_dock.fullscreen_button.click();QTest.qWait(60);assert bench.isFullScreen() and bench.fullscreen_dock is view_dock
    view_dock.fullscreen_button.click();QTest.qWait(60);assert not bench.isFullScreen() and bench.geometry()==geometry
    bench.auto_arrange();QTest.qWait(60)
    checks += ["inline_dataset_actions","window_menu_minimizes_and_restores","fullscreen_returns_to_previous_geometry","auto_arrange_visible_docks"]
    view.tabs.setCurrentIndex(1);assert bench.dock_for(view).windowTitle()=="变量表：调查整理"
    assert bench.open_data(key,2) is view
    pd.testing.assert_frame_equal(view.raw_view.model().frame,original)
    window.return_to_editor();window.preview_dataset();window.set_dataset_sample("independent");window.save_dataset();second=window.saved_preview_id
    assert first!=second and len(bench.store.datasets())==1 and view.revision_list.count()==2
    editor_key=bench.dock_for(window).key
    bench.dock_for(window).close();assert editor_key not in bench.panels
    analysis=bench.open_analysis()
    assert analysis.stack.currentIndex()==0
    analysis.analysis_dataset.setCurrentIndex(analysis.analysis_dataset.findData(key));analysis.selection_button.click()
    assert analysis.stack.currentIndex()==1 and analysis.active_dataset_info["id"]==second
    assert analysis.workspace.codebook["性别_人工编辑"]["original"]==column
    assert processing_action(analysis.compare_plan_menu,"configured-deepseek-test处理").isEnabled()
    assert analysis.explore_sections["distribution"].plot.chart.kind in {"bar","histogram"}
    analysis.analysis_steps[2].click()
    assert messages.pop().startswith("可选：在初步探索")
    assert analysis.stack.currentIndex()==2
    analysis.analysis_steps[1].click()
    assert analysis.stack.currentIndex()==1
    assert bench.edit_dataset(key) is None and "请关闭" in messages.pop()
    checks += ["preview_leaves_source_intact","save_revision_in_same_dataset","select_latest_dataset_before_analysis",
               "data_and_variable_view_titles","raw_snapshot_view","dataset_history_versions","same_dataset_edit_analysis_exclusion","close_derived_dock_removes_tab"]
    analysis.set_analysis_stage(2)
    analysis.add_saved_direction("比较实验组的指标差异，考虑批次")
    analysis.design.setCurrentIndex(analysis.design.findData("independent"))
    analysis.generate_local_options()
    assert [step.kind for step in analysis.options.steps] == ["descriptive", "anova"]
    analysis.adopt_option()
    analysis.analysis_confirmed.setChecked(True);analysis.compute()
    from PySide6.QtCore import QElapsedTimer
    timer=QElapsedTimer();timer.start()
    while analysis.busy and timer.elapsed()<30000:
        app.processEvents()
        sleep(.02)
    assert analysis.stack.currentIndex()==3 and not messages, messages
    directory=analysis.run_directory
    steps = json.loads((directory/"results.json").read_text(encoding="utf-8"))["steps"]
    assert [step["n_used"] for step in steps] == [87, 87]
    from .report_export import export_report
    report_dir = output / "exported_reports"
    report_dir.mkdir(exist_ok=True)
    for extension in ("txt", "md", "pdf", "docx"):
        target = report_dir / f"analysis.{extension}"
        assets = export_report(directory / "report.html", target)
        assert target.is_file() and target.stat().st_size
        if extension == "md":
            assert assets.is_dir() and list(assets.glob("*.png"))
        if extension == "pdf":
            assert target.read_bytes().startswith(b"%PDF-")
        if extension == "docx":
            from docx import Document
            assert len(Document(target).inline_shapes) >= 1
        checks.append(f"portable_report_{extension}")
    from PySide6.QtWidgets import QFileDialog
    save_dialog, execute_export = QFileDialog.getSaveFileName, analysis.execute
    try:
        analysis.execute = lambda function, done, label: done(function())
        for extension, action, marker in zip(("html", "pdf", "docx"),
                analysis.export_menu_button.menu().actions()[1:], (b"<!doctype html>", b"%PDF-", b"PK")):
            target = report_dir / f"{analysis.workspace.source}_分析报告.{extension}"
            QFileDialog.getSaveFileName = staticmethod(lambda _parent, _title, proposed, _filters:
                                                       (str(report_dir / proposed), ""))
            action.trigger()
            assert target.read_bytes().startswith(marker)
            assert str(target) in messages.pop()
            checks.append(f"portable_report_menu_{extension}")
    finally:
        QFileDialog.getSaveFileName, analysis.execute = save_dialog, execute_export
    assert analysis.result_tabs.tabText(0) == "研究概述"
    assert analysis.result_tabs.currentWidget() is analysis.result_text
    assert analysis.result_text.document().find("处理与诊断").charFormat().fontWeight() >= 700
    checks += ["result_overview_is_first", "result_overview_formatting", "export_uses_dataset_name", "default_font_15px"]
    analysis.result_step_picker.setCurrentIndex(1)
    from . import result_review
    def fake_review(config,system,payload,schema):
        assert config.model=="alternate-qwen-test"
        assert set(payload).isdisjoint({"raw", "data", "tables"})
        return schema.model_validate({"conclusions":{"summary":"按已完成方法报告样本的结果",
            "limitation":"推断范围取决于样本和设计","evidence":"ｒ００１"},"follow_up":"核实样本来源"})
    saved_review,saved_execute,saved_consent=result_review.structured_call,analysis.execute,analysis.model_consent
    try:
        result_review.structured_call=fake_review
        analysis.execute=lambda function,done,task_label:done(function())
        analysis.model_consent=lambda config,**scope:scope.get("conclusion")
        assert analysis.review_conclusion_button.isEnabled() and analysis.result_review_view is None
        processing_action(analysis.review_conclusion_button.menu(),"alternate-qwen-test处理").trigger()
        assert "纳入 87 行" in analysis.result_review_view.toPlainText()
    finally:
        result_review.structured_call,analysis.execute,analysis.model_consent=saved_review,saved_execute,saved_consent
    checks += ["conclusion_review_on_request", "conclusion_review_uses_local_statistics", "conclusion_review_normalizes_provider_reply"]
    assert view.run_list.count()==1
    bench.rename_dataset(key,"调查整理新版")
    assert bench.dock_for(analysis).windowTitle()=="数据分析：调查整理新版"
    assert view.run_list.count()==1
    checks += ["three_compared_options","batch_adjusted_analysis","full_export_with_dataset_provenance","analysis_history_link_survives_rename"]
    for category in CATEGORIES:
        assert analysis.method_browser.categories[category].childCount() == sum(m.category == category for m in METHODS.values())
    for page,name in [(1,"exploration"),(2,"plans"),(3,"results")]:
        analysis.set_analysis_stage(page);app.processEvents()
        assert len(analysis.workspace.data)==90
        bench.grab().save(str(output/f"{name}.png"))
    restarted=MainWindow(home=output/"home");restarted.confirm_close=lambda _:True
    assert list(restarted.panels)==["model","warehouse","method-lessons","guide"]
    assert not restarted.home_page.isHidden()
    assert [name for name,_ in restarted.model.available_models()]==["configured-deepseek-test","alternate-qwen-test"]
    reopened=restarted.open_analysis(key);pd.testing.assert_frame_equal(reopened.workspace.data,analysis.workspace.data);restarted.close()
    assert reopened.analysis_steps[0].isHidden()
    checks += ["preparation_groups_import_and_planning","exploration_charts_and_step_navigation","direct_analysis_hides_dataset_selection"]
    checks += ["eight_categories","navigation_preserves_selected_dataset","restart_keeps_warehouse_and_base_docks","restart_keeps_all_model_profiles"]
    review_bench=MainWindow(home=output/"review",restore=False);review_bench.confirm_close=lambda _:True
    review_bench.notify=messages.append
    review=review_bench.new_processing()
    survey=pd.DataFrame({"渠道（多选）":["A;B","A","B"],"值":[1.,2.,3.]})
    review.accept_data(survey,"multi.csv");review.generate_proposal()
    review.custom_operation.setCurrentIndex(review.custom_operation.findText("自然对数"))
    assert [review.custom_fields.item(row,1).text() for row in range(review.custom_fields.rowCount())]==["值"]
    checks.append("variable_picker_filters_by_operation")
    i=next(i for i,a in enumerate(review.current_plan().optional) if a.action=="multiselect")
    review.toggle_optional(i,True)
    review.custom_toggle.setChecked(True)
    def add_custom(category,operation,names,value="",output_name=""):
        review.custom_category.setCurrentText(category);review.custom_operation.setCurrentIndex(review.custom_operation.findText(operation))
        review.remove_custom_fields(list(range(review.chosen_fields.rowCount())))
        for name in names:
            index=next(row for row in range(review.custom_fields.rowCount()) if review.custom_fields.item(row,1).text()==name)
            review.add_custom_fields([index])
        assert [review.chosen_fields.item(row,1).text() for row in range(review.chosen_fields.rowCount())]==names
        review.custom_value.setText(value);review.custom_output.setText(output_name);review.queue_custom()
    add_custom("生成变量","多列求和",["渠道__A","渠道__B"],output_name="渠道数量")
    add_custom("生成变量","复制为新变量",["渠道数量"],output_name="渠道数量副本")
    add_custom("数据编码","按对照表重编码",["渠道数量副本"],'{"2":5,"1":4}',"渠道重编码")
    frame,_,_=review.current_plan().preview(review.draft)
    assert frame["渠道数量"].tolist()==frame["渠道数量副本"].tolist()==[2,1,1] and frame["渠道重编码"].tolist()==[5,4,4]
    from PySide6.QtWidgets import QScrollArea
    review_bench.show();app.processEvents()
    scroll=review.flow.currentWidget().findChild(QScrollArea);scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    app.processEvents();review_bench.grab().save(str(output/"05_chained_variable_creation.png"))
    review.current_plan().checked.add("渠道（多选）");review.recycle_selected_variables()
    review.preview_dataset();assert review.preview_tabs.count()==3;review.set_dataset_sample("independent");review.save_dataset()
    key=review.dataset_id;review.use_saved_dataset()
    result_workspace=review_bench.workflow_for("analysis",key).panel.workspace
    assert "渠道" not in result_workspace.data and "渠道__A" in result_workspace.data
    assert result_workspace.codebook["渠道__A"]["answer_kind"]=="单选"
    assert result_workspace.data["渠道重编码"].tolist()==[5,4,4] and result_workspace.data["渠道数量副本"].tolist()==[2,1,1]
    pd.testing.assert_frame_equal(result_workspace.raw,survey);review_bench.close()
    checks += ["explicit_structural_operation","variable_recycle_excludes_saved_columns","multiselect_binary_metadata"]
    checks += ["create_from_projected_split_fields","chain_new_variables_and_copy","recode_new_variable_in_order","save_chained_variables_without_changing_raw"]
    # Verify each added numerical analysis imports and computes in the frozen runtime.
    rng = np.random.default_rng(11)
    n = 100
    latent = rng.normal(size=n)
    d = pd.DataFrame({"a": latent+rng.normal(0,.4,n), "b": latent+rng.normal(0,.4,n), "c": latent+rng.normal(0,.4,n),
                      "g": ["A", "B"]*50, "y": rng.binomial(1,.5,n)})
    for kind, kwargs in [("frequency", {"outcome": "g"}), ("crosstab", {"outcome": "y", "group": "g"}),
        ("nonparametric", {"outcome": "a", "group": "g"}), ("normality", {"outcome": "a"}),
        ("one_sample", {"outcome": "a"}), ("reliability", {"outcome": "a", "variables": ["a", "b", "c"], "scale_confirmed": True}),
        ("pca", {"outcome": "a", "variables": ["a", "b", "c"], "n_components": 1}),
        ("factor_analysis", {"outcome": "a", "variables": ["a", "b", "c"], "n_components": 1}),
        ("logistic", {"outcome": "y", "predictors": ["a"], "positive_class": "1"})]:
        r = run_analysis(d, AnalysisPlan(kind=kind, design="independent", **kwargs))
        assert r.method and r.n_used
        checks.append(kind)
    from .smoke_data import method_fixture
    from .charts import create_charts
    for key in METHODS:
        data, candidate=method_fixture(key)
        value=run_analysis(data,candidate)
        assert value.method and (value.tables or value.metrics)
        if key.startswith("viz_"):
            files=create_charts(data,candidate,value,output/"catalog_charts"/key)
            assert {f.suffix for f in files}=={".png",".svg",".pdf"}
        checks.append("catalog_"+key)
    key=analysis.dataset_id
    bench.confirm_dataset_deletion=lambda _:True
    assert bench.delete_dataset(key) and not bench.store.datasets()
    assert not bench.warehouse.analysis_button.isEnabled() and len(bench.store.trashed())==1
    assert bench.restore_dataset(key) and bench.warehouse.analysis_button.isEnabled()
    assert bench.open_data(key,3).run_list.count()==1
    checks += ["delete_hides_dataset_and_closes_windows","restore_preserves_saved_history"]
    from zipfile import ZipFile
    from .analysis_types import prepare_variable_data
    from .lesson_code import export_lesson_bundle, lesson_scripts
    from .manual_parameters import parameter_captions

    lesson_dock = bench.panels["method-lessons"]
    assert lesson_dock.isHidden()
    menu_action("method-lessons", "显示")
    lesson_dock.fullscreen_button.click()
    practice = bench.method_lessons
    assert set(practice.method_browser.methods) == set(METHODS)
    practice.method_browser.select("viz_hist")
    assert [practice.lesson_tabs.tabText(i) for i in (1, 2)] == ["数据表", "变量表"]
    assert "单程耗时（分钟）" in practice.lesson.frame
    practice.advanced_parameters.set_values({"bins": 8})
    plan = practice.make_plan()
    assert plan.options["bins"] == 8
    practice.manual_run_button.click()
    for _ in range(1500):
        if not practice.busy:
            break
        app.processEvents()
        sleep(.02)
    assert not practice.busy and practice.lesson_tabs.currentWidget() is practice.result_tab, (
        practice.busy, practice.manual_revision, practice.lesson_tabs.currentIndex(), messages)
    assert any(practice.manual_result_tabs.tabText(i) == "Python / R" for i in range(practice.manual_result_tabs.count()))
    lesson_file = output / "通勤时长_练习.zip"
    prepared = prepare_variable_data(practice.lesson.frame, plan, practice.lesson.book)
    sources = lesson_scripts(practice.lesson, plan, practice.field_captions(plan), parameter_captions(plan))
    export_lesson_bundle(lesson_file, practice.lesson, plan, prepared, sources)
    with ZipFile(lesson_file) as archive:
        assert {"run_example.py", "run_example.R", "case_data.csv", "variable_dictionary.csv",
                "method_core/visuals.py"} <= set(archive.namelist())
        assert json.loads(archive.read("plan.json"))["options"]["bins"] == 8
    bench.grab().save(str(output/"method_lesson.png"))
    practice.method_browser.select("ml_forest")
    classification = practice.make_plan()
    assert classification.task == "classification" and "基尼不纯度" in practice.guide.toPlainText()
    practice.task_type.setCurrentIndex(practice.task_type.findData("regression"))
    regression = practice.make_plan()
    assert regression.task == "regression" and regression.outcome != classification.outcome
    assert "平方误差" in practice.guide.toPlainText() and "动手试一试" not in practice.guide.toPlainText()
    practice.manual_run_button.click()
    timer.restart()
    while practice.busy and timer.elapsed()<30000:
        app.processEvents()
        sleep(.02)
    assert not practice.busy and practice.manual_result_tabs.tabText(0) == "结果解读", messages
    reading = practice.manual_result_tabs.widget(0).toPlainText()
    assert "训练集均值" in reading and "最大的一条" in reading and "mm/s" in reading
    bench.grab().save(str(output/"method_regression.png"))
    practice.task_type.setCurrentIndex(practice.task_type.findData("classification"))
    assert practice.make_plan().outcome == classification.outcome
    menu_action("method-lessons", "关闭")
    assert lesson_dock.isHidden() and "method-lessons" in bench.window_manager.buttons
    checks += ["method_lessons_permanent_window", "method_lessons_parameter_execution", "method_lessons_portable_export"]
    checks += ["application_name_and_icon", "method_lessons_classification_regression_cases", "method_lessons_actual_result_reading"]
    bench.close()

    launch_home = output / "startup-demo"
    first = MainWindow(home=launch_home)
    first.show();QTest.qWait(50)
    assert first.home_page.isHidden() and [dock.key for dock in first.panels.values() if dock.isVisible()] == ["model", "warehouse"]
    first.close()
    landing = MainWindow(home=launch_home)
    landing.show();QTest.qWait(60)
    assert landing.home_page.isVisible() and all(dock.isHidden() for dock in landing.panels.values())
    assert list(landing.home_page.cards) == ["model", "warehouse", "method-lessons", "guide"]
    assert landing.grab().save(str(output / "workbench_home.png"))
    landing.set_theme("科技蓝");QTest.qWait(60)
    assert landing.grab().save(str(output / "workbench_home_dark.png"))
    landing.home_page.cards["guide"].click();QTest.qWait(60)
    assert landing.panels["guide"].isVisible() and landing.home_page.isHidden()
    from PySide6.QtWidgets import QTabWidget
    from .usage_guide import ASSETS, DEMO_FILE, CHAPTERS, GuideFigure
    help_tabs = landing.panels["guide"].panel.findChild(QTabWidget)
    assert [help_tabs.tabText(i) for i in range(help_tabs.count())] == [title for title, _ in CHAPTERS]
    assert all(not fig.original.isNull() for fig in help_tabs.findChildren(GuideFigure))
    assert len(pd.read_csv(ASSETS / DEMO_FILE)) == 72
    checks.append("packaged_guide_and_demo_dataset")
    assert landing.grab().save(str(output / "workbench_usage_guide.png"))
    landing.window_manager.home_button.click()
    assert landing.home_page.isVisible() and landing.panels["guide"].presentation == "background"
    landing.home_page.cards["guide"].click()
    landing.panels["guide"].close_button.click()
    assert landing.home_page.isVisible() and "guide" in landing.window_manager.buttons
    landing.close()
    checks += ["first_start_dual_docks", "restart_opens_home", "themed_home_and_permanent_guide", "home_button_and_last_close"]
    (output/"selftest.json").write_text(json.dumps({"status": "passed", "checks": checks, "run_directory": str(directory)}, ensure_ascii=False, indent=2), encoding="utf-8")
