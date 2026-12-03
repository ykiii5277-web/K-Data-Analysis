import copy
import hashlib
import json
from unittest.mock import patch
import pandas as pd
import pytest
from research_agent.dataset_store import DatasetStore
from research_agent.workspace import Workspace
from research_agent.plan_draft import PlanDraft,STRUCTURAL_ACTIONS
from research_agent.preprocessing import CleaningAction,suggest_cleaning


@pytest.fixture
def data():
    return pd.DataFrame({"所用时间":["2秒","3秒","3秒"],"1、您的性别是？":["男","女","女"],"信息渠道（多选）":["A;B","A","A"]})


@pytest.fixture
def bench(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QCoreApplication,QEvent
    from research_agent.desktop import MainWindow,configure_app
    app=QApplication.instance() or QApplication([])
    if not app.property("agent_test_style_ready"):
        configure_app(app);app.setProperty("agent_test_style_ready",True)
    w=MainWindow(home=tmp_path,restore=False);messages=[];w.notify=messages.append;w.messages=messages
    w.confirm_close=lambda _:True
    yield w
    w.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)


@pytest.fixture
def window(bench):
    panel=bench.new_processing();panel.messages=bench.messages
    return panel


def save_model(bench, name, *, provider="DeepSeek", key="", label=""):
    panel=bench.model
    panel.new_profile()
    panel.provider_choice.setCurrentText(provider)
    panel.model_name.setText(name)
    panel.profile_name.setText(label)
    panel.api_key.setText(key)
    panel.save_model_button.click()
    return panel.current_provider()


def processing_choice(menu, name):
    menu.refresh_choices()
    return next(action for action in menu.actions() if action.text()==name)


@pytest.mark.parametrize("suffix,compress", [(".sav", False), (".zsav", True)])
def test_import_spss_saves_codes_labels_and_original_file(window, bench, tmp_path, suffix, compress):
    import pyreadstat
    from PySide6.QtWidgets import QFileDialog

    path = tmp_path / f"问卷{suffix}"
    pyreadstat.write_sav(
        pd.DataFrame({"group": [1., 2., 99.], "score": [15., 18., 20.]}),
        path, compress=compress, column_labels={"group": "组别"},
        variable_value_labels={"group": {1: "对照", 2: "处理"}},
        variable_measure={"group": "nominal", "score": "scale"}, missing_ranges={"group": [99.]},
    )
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")) as dialog:
        window.import_data()
    assert f"*{suffix}" in dialog.call_args.args[3]
    assert window.flow.currentIndex() == 0 and not window.preparation_options.isHidden()
    info = window.draft_info
    assert (bench.store.path(info["id"]) / ("uploaded" + suffix)).read_bytes() == path.read_bytes()
    window.generate_proposal()
    window.preview_dataset()
    assert window.preview_data.model().frame["group"].iloc[:2].tolist() == ["对照", "处理"]
    window.set_dataset_sample("independent");window.save_dataset()
    saved, _ = bench.store.load(window.saved_preview_id)
    assert saved.codebook["group"]["label"] == "组别"
    assert saved.codebook["group"]["variable_type"] == "nominal"
    assert saved.codebook["score"]["variable_type"] == "numeric"
    assert saved.data["group"].iloc[:2].tolist() == [1., 2.]
    assert pd.isna(saved.data["group"].iloc[-1])


def test_batch_encodes_one_text_export_and_preserves_labels(window, bench, tmp_path):
    from research_agent.workbench import write_dataset_export

    raw=pd.DataFrame({
        "年龄段":["31-35岁","14-18岁","25-30岁","19-24岁"],
        "看法":["比较同意","非常不同意","不太同意","非常同意"],
        "设备":["电脑┋手机","其他〖带┋分隔符的补充〗","（跳过）","无"],
        "是否期待":["有〖游戏 A〗","无","有〖游戏 B〗","无"],
        "简要说明":["自由填写","另一条",None,"无"],
    })
    window.accept_data(raw,"survey.xlsx")
    window.generate_proposal()
    window.toggle_batch_selection()
    window.queue_survey_batch()
    actions=window.current_plan().actions()
    window.queue_survey_batch()
    assert window.current_plan().actions()==actions
    pd.testing.assert_frame_equal(window.draft.raw,raw)
    window.preview_dataset()
    preview=window.preview_data.model().frame
    assert preview["年龄段"].tolist()==raw["年龄段"].tolist()
    assert preview["是否期待__补充说明"].dropna().tolist()==["游戏 A","游戏 B"]
    assert preview["简要说明"].tolist()==raw["简要说明"].tolist()
    assert set(preview.filter(regex=r"^设备__").columns)=={"设备__电脑","设备__手机","设备__其他","设备__无"}
    assert preview["设备__电脑"].iloc[:2].tolist()==[1,0]
    assert pd.isna(preview["设备__电脑"].iloc[2])
    window.preview_codes.setChecked(True)
    assert window.preview_data.model().frame["年龄段"].tolist()==[4,1,3,2]
    assert window.preview_data.model().frame["看法"].tolist()==[4,1,2,5]
    window.set_dataset_sample("independent");window.save_dataset()
    saved,info=bench.store.load(window.saved_preview_id)
    viewer=bench.open_data(bench.store.key(info))
    assert viewer.data_view.model().frame["是否期待"].tolist()==["有","无","有","无"]
    viewer.show_codes.setChecked(True)
    assert set(viewer.data_view.model().frame["是否期待"])=={1,2}
    output=tmp_path/"survey_export.xlsx"
    write_dataset_export(output,saved)
    assert pd.read_excel(output,sheet_name="数据表")["年龄段"].tolist()==raw["年龄段"].tolist()
    assert pd.read_excel(output,sheet_name="编码数据")["看法"].tolist()==[4,1,2,5]


def test_editor_links_rows_to_columns_and_keeps_encoded_options_next_to_question(window):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableView

    frame=pd.DataFrame({"意见":[f"文本 {i}" for i in range(12)],
                        "设备（多选）":["A┋B","A","（跳过）"]*4,
                        "得分":list(range(12))})
    window.accept_data(frame,"survey.csv")
    window.generate_proposal()
    table=window.proposal_table
    window.editor_variable_clicked(window.variable_row("意见"),1)
    opened=table.cellWidget(window._expanded_row,0).findChild(QTableView)
    assert opened.model().frame["取值"].tolist()==frame["意见"].iloc[:10].tolist()
    window.editor_variable_clicked(window.variable_row("设备（多选）"),1)
    opened=table.cellWidget(window._expanded_row,0).findChild(QTableView)
    assert opened.model().frame.set_index("选项")["记录数"].to_dict()=={"A":8,"B":4}
    window.editor_tabs.setCurrentIndex(1)
    assert window.editor_data.currentIndex().column()==1
    window.editor_data.horizontalHeader().sectionClicked.emit(2)
    window.editor_tabs.setCurrentIndex(0)
    assert window.variable_ref(table.currentRow())=="得分"

    table.item(window.variable_row("设备（多选）"),0).setCheckState(Qt.CheckState.Checked)
    processing_choice(window.batch_encoding_menu,"本机处理").trigger()
    assert list(window._editor_frame)==["意见","设备","设备__A","设备__B","得分"]
    ref="设备（多选）__B"
    row=window.variable_row(ref)
    assert table.item(row,3).text()=="二分类"
    table.cellWidget(row,4).click()
    assert "1=选中" in window.detail_text.toPlainText()
    assert "来源变量：设备" in window.detail_text.toPlainText()
    table.item(window.variable_row("设备（多选）"),2).setText("设备来源")
    assert table.item(window.variable_row(ref),2).text()=="设备来源__B"
    window.editor_variable_clicked(window.variable_row(ref),1)
    window.editor_tabs.setCurrentIndex(1)
    assert window.editor_data.currentIndex().column()==3
    window.editor_tabs.setCurrentIndex(0)
    window.current_plan().checked={ref}
    window.recycle_selected_variables()
    window.preview_dataset()
    assert "设备来源__B" not in window._preview["columns"]


def test_batch_menu_uses_the_model_chosen_for_this_operation(window):
    from research_agent.batch_encoding import EncodingAdvice,EncodingDecision

    frame=pd.DataFrame({"组别":["A","B","A"],"设备（多选）":["手机┋电脑","手机","电脑"],
                        "开放题":["保密原文","另一条","补充"]})
    window.accept_data(frame,"survey.csv")
    chosen=save_model(window.host,"chosen-model",key="chosen-token")
    save_model(window.host,"other-model",key="other-token")
    window.install_proposal("model","DeepSeek · previous-model",[])
    window.toggle_batch_selection()
    window.execute=lambda run,done,task_label:done(run())
    with patch.object(window,"model_consent",return_value=True) as consent, \
         patch("research_agent.batch_encoding.structured_call") as call:
        call.return_value=EncodingAdvice(items=[
            EncodingDecision(field="F001",order=[2,1],reason="按本题类别展示"),
            EncodingDecision(field="F002",order=[],reason="各设备分别记录"),
        ])
        processing_choice(window.batch_encoding_menu,"本机处理").trigger()
        consent.assert_not_called()
        call.assert_not_called()
        window.install_proposal("local","本机规则",[])
        window.toggle_batch_selection()
        processing_choice(window.batch_encoding_menu,"chosen-model处理").trigger()
    consent.assert_called_once_with(chosen,encoding=True)
    assert call.call_args.args[0]==chosen
    assert "保密原文" not in str(call.call_args.args[2])
    assert window._editor_frame["组别"].tolist()==[2,1,2]
    window.show_judgment("设备（多选）__手机")
    assert "chosen-model" in window.detail_text.toPlainText()
    assert "各设备分别记录" in window.detail_text.toPlainText()
    assert not window.messages


def test_preparation_steps_and_direct_edit_with_save_as_branches(bench,window,data):
    assert window.preparation_options.isHidden()
    assert not window.step_buttons[1].isEnabled()
    window.accept_data(data,"sample.csv")
    assert window.flow.currentIndex()==0 and not window.preparation_options.isHidden()
    assert not window.resume_plan_button.isEnabled() and not window.step_buttons[2].isEnabled()
    window.generate_proposal()
    assert window.flow.currentIndex()==1 and window.step_buttons[2].isEnabled()
    window.step_buttons[2].click()
    assert window.flow.currentIndex()==2
    assert window.step_buttons[1].isEnabled() and not window.step_buttons[0].isEnabled()
    window.step_buttons[1].click()
    assert window.flow.currentIndex()==1
    window.step_buttons[2].click()
    assert window.save_dataset_button.text()=="保存到数据集仓库" and window.save_as_button.isHidden()
    window.dataset_name.setText("原始版本");window.set_dataset_sample("independent");window.save_dataset()
    key=window.dataset_id
    original=window.saved_preview_id
    bench.model.provider_choice.setCurrentText("DeepSeek")
    bench.model.model_name.setText("configured-model")
    editor=bench.edit_dataset(key)
    assert editor is window and editor.flow.currentIndex()==1 and editor.plan_choice.currentText()=="已保存数据"
    assert editor.generate_button.text()=="生成方案"
    editor.custom_toggle.click()
    assert editor.custom_toggle.isChecked() and not editor.custom_panel.isHidden()
    editor.collapse_custom_button.click()
    assert not editor.custom_toggle.isChecked() and editor.custom_panel.isHidden()
    editor.step_buttons[0].click()
    assert editor.flow.currentIndex()==0
    assert editor.resume_plan_button.isEnabled()
    editor.resume_plan_button.click()
    assert editor.flow.currentIndex()==1
    editor.step_buttons[0].click()
    processing_choice(editor.generate_button.menu(),"本机处理").trigger();editor.preview_dataset()
    assert editor.save_dataset_button.text()=="修改到原数据集" and not editor.save_as_button.isHidden()
    from PySide6.QtWidgets import QInputDialog
    with patch.object(QInputDialog,"getText",return_value=("原始版本",True)):
        editor.save_dataset_as()
    assert "同名" in bench.messages.pop() and bench.store.current(key)["id"]==original
    with patch.object(QInputDialog,"getText",return_value=("独立副本",True)):
        editor.save_dataset_as()
    branch=bench.store.current(editor.dataset_id)
    assert branch["name"]=="独立副本" and branch["parent_id"]==original and branch["dataset_id"]!=key
    assert bench.store.current(key)["id"]==original


def test_centered_batch_checkbox_and_recycle_numeric_preview(window,bench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication,QTableView

    window.accept_data(pd.DataFrame({"分数":range(20),"分类":["甲","乙"]*10}),"scores.csv")
    window.generate_proposal()
    bench.show()
    QApplication.processEvents()
    grid=window.proposal_table
    row=window.variable_row("分数")
    center=grid.visualItemRect(grid.item(row,0)).center()
    QTest.mouseClick(grid.viewport(),Qt.MouseButton.LeftButton,pos=center)
    assert window.current_plan().checked=={"分数"}
    window.recycle_selected_variables()
    window.editor_tabs.setCurrentIndex(3)
    item=window.recycle_tree.topLevelItem(0)
    assert item.text(1)=="数值"
    item.setExpanded(True)
    preview=window.recycle_tree.itemWidget(item.child(0),0).findChild(QTableView)
    assert preview.model().frame["取值"].tolist()==[str(i) for i in range(10)]
    window.editor_filters.search.setText("分类")
    assert item.isHidden()


def test_custom_model_review_and_three_editor_tabs_share_selection(window):
    from research_agent.discovery import VariableCreationAdvice

    raw=pd.DataFrame({"分数":[5,8,11],"类别":["甲","乙","甲"]})
    window.accept_data(raw,"data.csv")
    config=save_model(window.host,"selected-model",key="test")
    window.generate_proposal()
    window.execute=lambda run,done,task_label:done(run())
    with patch.object(window,"model_consent",return_value=True) as consent, \
         patch("research_agent.preprocessing_flow.review_variable_creation",
               return_value=VariableCreationAdvice(approved=True,name="分数标准分",reason="同一数值指标使用样本标准差")) as model:
        queue_operation(window,"生成变量","Z 标准化",["分数"],model="selected-model")
    consent.assert_called_once_with(config,generation=True)
    assert model.call_args.args[0]==config
    assert window._editor_frame["分数标准分"].tolist()==[-1.,0.,1.]
    assert "selected-model" in window._editor_book["分数标准分"]["processing_code"]["reason"]
    window.proposal_table.setCurrentCell(window.variable_row("分数标准分"),1)
    window.editor_tabs.setCurrentIndex(2)
    assert window.custom_queue.currentRow()==0
    window.editor_tabs.setCurrentIndex(1)
    assert window.editor_data.currentIndex().column()==window._editor_frame.columns.get_loc("分数标准分")
    window.editor_data.horizontalHeader().sectionClicked.emit(1)
    window.editor_tabs.setCurrentIndex(2)
    assert window.custom_queue.currentRow()==-1
    window.custom_queue.setCurrentRow(0)
    window.editor_tabs.setCurrentIndex(0)
    assert window.variable_ref(window.proposal_table.currentRow())=="分数标准分"
    assert not window.current_plan().checked
    window.toggle_batch_selection()
    assert window.batch_select.text()=="全不选"
    window.toggle_batch_selection()
    assert not window.current_plan().checked


def test_editor_filter_preview_links_and_codes_survive_in_history(window, bench):
    raw=pd.DataFrame({"所用时间":["2秒","4秒","6秒"],"类别":["A","B","A"],
                      **{f"数值字段{i}":[1,3,4] for i in range(30)}})
    window.accept_data(raw,"survey.csv")
    window.generate_proposal()
    table=window.proposal_table
    table.item(window.variable_row("所用时间"),2).setText("答题耗时")
    for query in ("所用时间","答题耗时"):
        window.editor_filters.search.setText(query)
        assert not table.isRowHidden(window.variable_row("所用时间"))
        assert table.isRowHidden(window.variable_row("类别"))
    window.editor_filters.search.clear()
    types=window.editor_filters.types
    types.setCurrentIndex(types.findData("binary"))
    assert table.isRowHidden(window.variable_row("所用时间"))
    assert not table.isRowHidden(window.variable_row("类别"))
    types.setCurrentIndex(0)
    queue_operation(window,"生成变量","Z 标准化",["答题耗时"],output="耗时标准分")
    window.show_judgment("耗时标准分")
    assert "Z 标准化" in window.detail_text.toPlainText()
    record=window._editor_book["耗时标准分"]["processing_code"]
    context={"df":pd.DataFrame({"答题耗时":[2.,4.,6.]})}
    exec(record["code"]["python"],context)
    assert context["df"]["耗时标准分"].tolist()==[-1.,0.,1.]
    assert "sd(x" in record["code"]["r"]
    for language in ("python","r"):
        assert all(comment in record["code"][language] for comment in ("读取的变量","样本标准差","保留来源变量"))
    from research_agent.processing_code import LEGACY_HEADER,LEGACY_R_SETUP,displayed_code
    legacy={**record,"code":{"r":LEGACY_HEADER+LEGACY_R_SETUP+"library(reticulate)"}}
    shown=displayed_code(legacy,"r")
    assert "样本标准差" in shown and "已安装K来数分项目及依赖" in shown
    assert LEGACY_HEADER not in shown and shown.endswith("library(reticulate)")

    window.preview_dataset()
    assert window.use_saved_button.objectName()=="primary"
    assert window.return_warehouse_button.isHidden() and window.use_saved_button.isHidden()
    assert not window.return_warehouse_button.isEnabled() and not window.use_saved_button.isEnabled()
    index=window.preview_data.model().index(0,0)
    window.preview_data.setCurrentIndex(index)
    window.preview_tabs.setCurrentIndex(1)
    assert window.preview_before.currentIndex().column()==0
    window.preview_before.horizontalHeader().sectionClicked.emit(1)
    window.preview_tabs.setCurrentIndex(2)
    assert window.preview_book.model().frame.iloc[window.preview_book.currentIndex().row()]["变量"]=="类别"
    window.preview_tabs.setCurrentIndex(0)
    derived_index=window.preview_data.model().frame.columns.get_loc("耗时标准分")
    window.preview_data.setCurrentIndex(window.preview_data.model().index(0,derived_index))
    window.preview_tabs.setCurrentIndex(1)
    assert not window.preview_before.currentIndex().isValid()
    window.preview_tabs.setCurrentIndex(0)
    assert window.preview_data.currentIndex().column()==derived_index

    window.set_dataset_sample("independent");window.save_dataset()
    assert window.return_warehouse_button.isEnabled() and window.use_saved_button.isEnabled()
    assert window.preview_tabs.count()==3
    _,saved=bench.store.load(window.saved_preview_id)
    key=bench.store.key(saved)
    viewer=bench.open_data(key,3)
    row=next(i for i,item in enumerate(viewer.history_operations) if item.get("trace",{}).get("code"))
    viewer.processing_actions.setCurrentIndex(viewer.processing_actions.model().index(row,0))
    assert viewer.history_python.isEnabled() and viewer.history_r.isEnabled()
    assert viewer.history_step()["code"]==record["code"]
    viewer.tabs.setCurrentIndex(0)
    viewer.data_view.horizontalHeader().sectionClicked.emit(0)
    viewer.tabs.setCurrentIndex(1)
    assert viewer.variables_view.currentIndex().row()==0
    viewer.variable_filters.search.setText("所用时间")
    assert viewer.data_view.isColumnHidden(1) and viewer.variables_view.isRowHidden(1)
    assert not viewer.data_view.isColumnHidden(0)
    viewer.variable_filters.search.clear()
    viewer.variables_view.setCurrentIndex(viewer.variables_view.model().index(1,0))
    viewer.tabs.setCurrentIndex(0)
    assert viewer.data_view.currentIndex().column()==1
    window.return_to_warehouse()
    assert all(dock.panel is not window for dock in bench.panels.values())
    assert bench.warehouse.selected_key()==key
    assert not window.messages


def test_analysis_uses_one_type_for_roles_and_blocks_mismatches(bench):
    from research_agent.analysis import run_analysis
    from research_agent.models import AnalysisPlan

    frame=pd.DataFrame({
        "答卷序号":[101,102,103,104,105,106],
        "性别":[8,9,8,9,8,9],
        "年龄段":["14-18岁","19-24岁","14-18岁","25-35岁","19-24岁","25-35岁"],
        "用时":[10,13,17,19,25,37],
        "设备（多选）":["手机┋电脑","手机","电脑","手机","手机┋电脑","电脑"],
        "意见":["建议开通","需要说明","暂无","无","说明","建议优化"],
    })
    entry=bench.store.save_original(frame,"survey.xlsx",sample_type="independent")
    window=bench.open_analysis(entry["id"])
    window.method_browser.select("regression")
    book=window.workspace.codebook

    def available(box):
        return {box.itemData(i) for i in range(box.count())}

    assert book["性别"]["variable_type"]=="binary"
    assert book["年龄段"]["variable_type"]=="ordinal"
    assert available(window.outcome)=={None,"用时"}
    assert "性别" not in {name for name, _, _ in window.predictors.options}
    from PySide6.QtWidgets import QInputDialog
    with patch.object(QInputDialog, "getItem", return_value=("", False)) as identifiers:
        window.choose_pairing_field()
    assert identifiers.call_args.args[3] == ["答卷序号"]
    with pytest.raises(ValueError,match="性别.*二分类"):
        run_analysis(frame,AnalysisPlan(kind="regression",outcome="用时",predictors=["性别"],design="independent"),codebook=book)
    with pytest.raises(ValueError,match="设备.*多选"):
        run_analysis(frame,AnalysisPlan(kind="crosstab",outcome="性别",group="设备（多选）",design="independent"),codebook=book)

    window.method_browser.select("correlation")
    window.corr.setCurrentText("spearman")
    assert available(window.outcome)=={None,"用时","年龄段"}
    rank=run_analysis(frame,AnalysisPlan(kind="correlation",outcome="用时",predictors=["年龄段"],
                     correlation_method="spearman",design="independent"),codebook=book)
    assert rank.n_used==6
    result=run_analysis(frame,AnalysisPlan(kind="crosstab",outcome="性别",group="年龄段",design="independent"),codebook=book)
    assert result.n_used==6


def test_warehouse_original_and_multiple_immutable_versions(tmp_path,data):
    store=DatasetStore(tmp_path);raw=store.save_original(data,"survey.xlsx",b"original upload")
    w,_=store.load(raw["id"]);w.apply(suggest_cleaning(w.data));w.confirmed=True
    first=store.save(w,"版本一","derived",raw["id"],raw["id"])
    w.data.iloc[0,0]=888
    second=store.save(w,"版本二","derived",raw["id"],first["id"])
    assert len(store.list())==3 and first["id"]!=second["id"]
    assert store.load(first["id"])[0].data.iloc[0,0]==2
    pd.testing.assert_frame_equal(store.load(raw["id"])[0].data,data)
    assert (store.path(raw["id"])/raw["uploaded_file"]).read_bytes()==b"original upload"
    assert store.load(second["id"])[0].codebook["性别"]["original"]==data.columns[1]


@pytest.mark.parametrize("identifier",["../outside","a"*31,"A"*32,"C:/Windows","a/"*16])
def test_warehouse_paths_cannot_escape(tmp_path,identifier):
    with pytest.raises(ValueError):DatasetStore(tmp_path).path(identifier)


def test_duplicate_names_no_overwrite_and_tamper_detected(tmp_path,data):
    store=DatasetStore(tmp_path);raw=store.save_original(data,"x.csv")
    with pytest.raises(ValueError,match="同名"):store.save(store.load(raw["id"])[0],raw["name"],"original")
    document=store.path(raw["id"])/"document.json";document.write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError,match="校验"):store.load(raw["id"])


def test_parent_and_raw_must_match_original(tmp_path,data):
    store=DatasetStore(tmp_path);a=store.save_original(data,"a.csv");b=store.save_original(data,"b.csv");w,_=store.load(a["id"])
    with pytest.raises(ValueError,match="父数据集"):store.save(w,"bad parent","derived",a["id"],b["id"])
    w.raw.iloc[0,0]="changed"
    with pytest.raises(ValueError,match="原始数据"):store.save(w,"bad raw","derived",a["id"],a["id"])


def test_warehouse_rename_changes_only_metadata(tmp_path,data):
    store=DatasetStore(tmp_path);raw=store.save_original(data,"x.csv");path=store.path(raw["id"])/"document.json";before=path.read_bytes()
    store.rename(raw["id"],"我的原始调查");assert path.read_bytes()==before
    assert store.get(raw["id"])["name"]=="我的原始调查"


def test_legacy_migration_once_without_overwriting_session(tmp_path,data):
    w=Workspace();w.load(data,"old.xlsx");w.apply(suggest_cleaning(data));w.save(tmp_path/"session")
    old=(tmp_path/"session/document.json").read_bytes();store=DatasetStore(tmp_path/"datasets")
    store.migrate_legacy(tmp_path/"session");store.migrate_legacy(tmp_path/"session")
    assert len(store.list())==2 and (tmp_path/"session/document.json").read_bytes()==old


def test_proposals_never_change_shape_without_user_structural_selection(data):
    w=Workspace();w.load(data,"test.csv")
    actions=suggest_cleaning(data)+[CleaningAction("flag_missing",data.columns[0],selected=True),CleaningAction("deduplicate",selected=True),CleaningAction("copy",data.columns[0],"复制列",selected=True)]
    for source in ("local","model"):
        plan=PlanDraft.from_suggestions(data,w.codebook,actions,source,source)
        frame,_,_=plan.preview(w)
        assert frame.shape==data.shape and not plan.recycled and not plan.checked
        assert all(not a.selected for a in plan.optional if a.action in STRUCTURAL_ACTIONS)
        pd.testing.assert_frame_equal(w.data,data)


def test_existing_workspace_starts_on_home_and_migrates_legacy_data(tmp_path,data,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication
    from research_agent.desktop import MainWindow
    app=QApplication.instance() or QApplication([]);w=Workspace();w.load(data,"old.csv");w.save(tmp_path/"session")
    ui=MainWindow(home=tmp_path)
    assert list(ui.panels)==["model","warehouse","method-lessons","guide"]
    assert not ui.home_page.isHidden() and all(dock.presentation=="hidden" for dock in ui.panels.values())
    assert len(ui.store.datasets())==1 and ui.warehouse.analysis_button.isEnabled()
    ui.close()


def test_import_only_saves_original_and_waits_for_generation(window,data):
    window.accept_data(data,"survey.csv")
    assert window.flow.currentIndex()==0 and not window.plans and not window.host.workflow_for("analysis",None)
    assert len(window.store.list())==1
    window.generate_proposal();assert window.flow.currentIndex()==1
    pd.testing.assert_frame_equal(window.draft.data,data)
    assert len(window.store.list())==1 and not window.host.workflow_for("analysis",None)
    assert window.store.datasets()==[] and not window.host.warehouse.analysis_button.isEnabled()


def window_menu(bench, key):
    manager=bench.window_manager
    manager.prepare_menu(key)
    return {action.text():action for action in manager.buttons[key].menu().actions()}


def test_first_start_uses_two_docks_then_restart_uses_home(bench, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel
    from research_agent.desktop import MainWindow

    home = tmp_path / "fresh"
    first = MainWindow(home=home)
    first.show()
    QApplication.processEvents()
    assert first.home_page.isHidden()
    assert [dock.key for dock in first.panels.values() if dock.isVisible()] == ["model", "warehouse"]
    assert (home / ".workbench-started").is_file()
    first.close()

    reopened = MainWindow(home=home)
    reopened.show()
    QApplication.processEvents()
    assert reopened.home_page.isVisible() and all(dock.isHidden() for dock in reopened.panels.values())
    for key, card in reopened.home_page.cards.items():
        description = card.findChild(QLabel, "homeDescription")
        assert card.rect().contains(description.geometry())
        QTest.mouseClick(card, Qt.MouseButton.LeftButton)
        assert reopened.home_page.isHidden() and reopened.panels[key].isVisible()
        reopened.panels[key].close_button.click()
        assert reopened.home_page.isVisible()
    reopened.close()


def test_home_preserves_pending_work_and_restores_window_from_menu(bench):
    from PySide6.QtTest import QTest

    bench.show()
    editor = bench.new_processing()
    dock = bench.dock_for(editor)
    editor.dataset_name.setText("继续整理的工作")
    dock.fullscreen_button.click()
    QTest.qWait(50)
    assert bench.isFullScreen()

    bench.window_manager.home_button.click()
    QTest.qWait(50)
    assert not bench.isFullScreen() and bench.home_page.isVisible()
    assert dock.presentation == "background" and dock.isHidden()
    assert all(panel.isHidden() for panel in bench.panels.values())
    window_menu(bench, dock.key)["显示"].trigger()
    assert dock.isVisible() and bench.home_page.isHidden()
    assert editor.dataset_name.text() == "继续整理的工作"
    dock.close_button.click()
    assert bench.home_page.isVisible()
    assert "guide" in bench.window_manager.buttons


def test_window_management_base_reopens_and_derived_minimizes_then_closes(bench):
    from PySide6.QtTest import QTest
    bench.show();QTest.qWait(80)
    assert abs(bench.panels["model"].width()-bench.panels["warehouse"].width())<24
    assert len(bench.window_manager.buttons)==4 and not bench.warehouse.analysis_button.isEnabled()
    confirmations=[]
    bench.confirm_close=lambda text:confirmations.append(text) or False
    assert list(window_menu(bench,"model"))==["显示","关闭"]
    window_menu(bench,"model")["关闭"].trigger()
    assert not confirmations and bench.panels["model"].isHidden() and len(bench.window_manager.buttons)==4
    window_menu(bench,"model")["显示"].trigger();assert not bench.panels["model"].isHidden()
    editor=bench.new_processing();dock=bench.dock_for(editor);key=dock.key
    shown_icon=bench.window_manager.buttons[key].icon().cacheKey()
    assert list(window_menu(bench,key))==["最小化","关闭"]
    window_menu(bench,key)["最小化"].trigger()
    assert dock.isHidden() and key in bench.window_manager.buttons
    assert bench.window_manager.buttons[key].icon().cacheKey()!=shown_icon
    assert list(window_menu(bench,key))==["显示","关闭"]
    window_menu(bench,key)["显示"].trigger();assert not dock.isHidden()
    window_menu(bench,key)["关闭"].trigger()
    assert key not in bench.panels and key not in bench.window_manager.buttons and not confirmations


def test_fullscreen_restores_layout_and_auto_arrangement_uses_visible_windows(bench,data):
    from PySide6.QtTest import QTest
    bench.show();QTest.qWait(80)
    entry=bench.store.save_original(data,"a.csv");bench.warehouse.refresh()
    viewer=bench.dock_for(bench.open_data(entry["id"]))
    pending=bench.dock_for(bench.open_analysis())
    hidden=bench.dock_for(bench.new_processing());bench.minimize_panel(hidden)
    pending.setFloating(True);QTest.qWait(60)
    positions={key:dock.geometry() for key,dock in bench.panels.items() if not dock.isHidden() and not dock.isFloating()}
    geometry=bench.geometry()
    viewer.fullscreen_button.click();QTest.qWait(60)
    assert bench.isFullScreen() and bench.fullscreen_dock is viewer
    assert all(dock.isHidden() for dock in bench.panels.values() if dock is not viewer)
    assert viewer.fullscreen_button.accessibleName()=="退出全屏"
    viewer.fullscreen_button.click();QTest.qWait(60)
    assert not bench.isFullScreen() and bench.geometry()==geometry
    assert {key:bench.panels[key].geometry() for key in positions}==positions
    assert pending.isFloating() and not pending.isHidden() and hidden.isHidden()
    bench.auto_arrange();QTest.qWait(60)
    assert hidden.isHidden() and not pending.isFloating() and not pending.isHidden()
    rects=[dock.geometry() for dock in bench.panels.values() if not dock.isHidden()]
    assert len(rects)==4 and len({(rect.x(),rect.y()) for rect in rects})==4
    assert not any(a.intersects(b) for index,a in enumerate(rects) for b in rects[index+1:])


def test_warehouse_expands_inline_actions_and_deletion_is_recoverable(bench,data):
    from PySide6.QtWidgets import QPushButton
    from PySide6.QtTest import QTest
    first=bench.store.save_original(data,"a.csv")
    workspace,_=bench.store.load(first["id"])
    second=bench.store.save(workspace,"共享同一原始文件","derived",first["id"],first["id"])
    bench.warehouse.refresh();bench.show();QTest.qWait(80)
    warehouse=bench.warehouse;tree=warehouse.table
    assert abs(warehouse.generate_button.width()-warehouse.analysis_button.width())<2
    assert warehouse.generate_button.y()==warehouse.analysis_button.y() and warehouse.generate_button.y()>tree.y()
    one,two=tree.topLevelItem(0),tree.topLevelItem(1)
    warehouse.toggle_row(one,0);assert one.isExpanded() and not two.isExpanded()
    warehouse.toggle_row(two,0);assert two.isExpanded() and not one.isExpanded()
    assert two.child(0).isFirstColumnSpanned()
    actions=tree.itemWidget(two.child(0),0).findChildren(QPushButton)
    assert [button.text() for button in actions]==["打开","编辑","分析","导出","历史记录","删除"]
    view=bench.open_data(first["id"])
    bench.confirm_dataset_deletion=lambda _:False
    actions[-1].click();assert tree.topLevelItemCount()==2 and not bench.store.trashed()
    bench.confirm_dataset_deletion=lambda _:True
    actions[-1].click();assert tree.topLevelItemCount()==1 and "data-"+first["id"] not in bench.panels
    assert bench.store.trashed()[0]["id"]==first["id"] and not warehouse.trash_button.isHidden()
    assert bench.store.current(second["id"])["source_id"]==first["id"]
    pd.testing.assert_frame_equal(bench.store.load(first["id"])[0].data,data)
    assert bench.restore_dataset(first["id"]) and tree.topLevelItemCount()==2


def test_purging_warehouse_trash_keeps_shared_sources_until_last_dataset(bench, data):
    original=bench.store.save_original(data,"shared.csv",input_only=True)
    workspace,_=bench.store.load(original["id"])
    parent=bench.store.save(workspace,"父数据集","derived",original["id"],original["id"])
    child=bench.store.save(workspace,"子数据集","derived",original["id"],parent["id"])
    bench.store.trash(parent["id"])
    bench.store.purge_trashed(parent["id"])
    assert not bench.store.trashed()
    with pytest.raises(ValueError,match="可恢复"):
        bench.store.restore_trashed(parent["id"])
    pd.testing.assert_frame_equal(bench.store.load(child["id"])[0].raw,data)
    assert bench.store.path(original["id"]).exists()
    bench.store.trash(child["id"])
    bench.store.purge_trashed(child["id"])
    assert not any(bench.store.path(item["id"]).exists() for item in (child,parent,original))


def test_legacy_binding_is_ignored_and_exploration_is_on_demand(bench):
    from research_agent.exploration import ExplorationDirection, ResearchDirections
    from research_agent.providers import ProviderConfig

    frame=pd.DataFrame({"火灾发生月份编码":[1,2,3]*10,"火灾发生星期编码":[2,3]*15,
                        "过火面积":[0.]*14+list(range(16)), "当日气温":list(range(20,50))})
    entry=bench.store.save_original(frame,"森林.csv")
    key=entry["id"]
    entry["model_binding"]=ProviderConfig(model="旧绑定").connection()
    bench.store.update_entry(entry)
    save_model(bench,"qwen-plus",provider="通义千问 Qwen")
    with patch.object(bench.model,"model_consent") as model:
        editor=bench.edit_dataset(key)
        assert processing_choice(editor.generate_button.menu(),"qwen-plus处理").isEnabled()
        editor.resume_plan_button.click()
        assert editor.plan_choice.currentText()=="已保存数据"
        editor.preview_dataset()
        editor.set_dataset_sample("independent");editor.save_dataset()
        assert "model_binding" not in bench.store.current(key)
        assert bench.dock_for(editor).close()
        panel=bench.open_analysis(key)
        model.assert_not_called()
    assert processing_choice(panel.compare_plan_menu,"qwen-plus处理").isEnabled()
    assert panel.analysis_steps[0].isHidden() and panel.analysis_steps[2].isEnabled()
    assert not panel.analysis_steps[3].isEnabled()
    assert "数值分布" in panel.explore_sections["distribution"].report.toPlainText()
    assert panel.explore_sections["distribution"].plot.chart.kind=="histogram"
    assert set(panel.exploration["numeric"]["变量"])=={"过火面积","当日气温"}
    assert set(panel.exploration["categorical"]["变量"])=={"火灾发生月份编码","火灾发生星期编码"}
    assert panel.workspace.codebook["火灾发生月份编码"]["variable_type"]=="nominal"
    month=next(fact for fact in panel.exploration["evidence"] if fact["fields"]==["火灾发生月份编码"])
    assert "10 条（33.3%）" in month["text"] and "观测或暴露量" in month["text"]
    area=next(fact for fact in panel.exploration["evidence"] if fact["fields"]==["过火面积"] and fact["kind"]=="numeric")
    assert "零值 15 条" in area["text"]
    response=ResearchDirections(directions=[
        ExplorationDirection(question="不同月份的过火面积如何分布？",evidence_ids=[month["id"],area["id"]],
                             rationale="零值和正面积对应不同的描述性问题。",
                             next_step="分月报告零值占比和正面积的中位数",check="核对月份观测覆盖和零值含义"),
        ExplorationDirection(question="月份的观测记录如何分布？",evidence_ids=[month["id"]],
                             next_step="按月份核对观测次数",check="核对各月记录口径")])
    with patch.object(panel,"model_consent",return_value=True) as consent, \
         patch.object(panel,"execute",side_effect=lambda run,done,label:done(run())), \
         patch("research_agent.exploration.structured_call",return_value=response) as call:
        assert not panel.explore_tabs.isTabVisible(panel.corrections_tab)
        assert not panel.explore_directions
        processing_choice(panel.generate_direction_button.menu(),"qwen-plus生成").trigger()
    assert consent.call_args.kwargs["directions"]
    config,_,payload,_=call.call_args.args
    assert config.model=="qwen-plus" and set(payload)=={"evidence"}
    assert panel.stack.currentIndex() == 2
    assert panel.proposal_tabs.currentIndex() == 0
    assert "研究方向" not in [panel.explore_tabs.tabText(i) for i in range(panel.explore_tabs.count())]
    assert "零值 15 条" in panel.explore_evidence_report.toPlainText()
    assert "零值和正面积对应不同的描述性问题" in panel.explore_direction_report.toPlainText()
    panel.explore_direction.setCurrentIndex(1)
    assert "零值 15 条" in panel.explore_evidence_report.toPlainText()
    assert response.directions[1].next_step in panel.explore_direction_report.toPlainText()
    assert panel.saved_direction_text()==""
    panel.explore_direction.setCurrentIndex(0)
    panel.use_explore_direction_button.click()
    assert panel.stack.currentIndex()==2 and panel.saved_direction_text()==response.directions[0].question
    panel.explore_direction.setCurrentIndex(1)
    panel.use_explore_direction_button.click()
    assert panel.saved_direction_text() == "\n\n".join(item.question for item in response.directions)
    from PySide6.QtWidgets import QInputDialog
    with patch.object(QInputDialog, "getMultiLineText", return_value=("自定义研究问题", True)):
        panel.edit_saved_direction(add=True)
    with patch.object(QInputDialog, "getMultiLineText", return_value=("编辑后的研究问题", True)):
        panel.edit_saved_direction_button.click()
    assert panel.saved_explore_directions.count() == 3
    assert panel.saved_direction_text().endswith("编辑后的研究问题")


def test_exploration_tables_switch_in_place_and_follow_the_current_dataset(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    frame = pd.DataFrame({"月份": [1, 2, 3], "测验分数": [80, 91, 83]})
    first = bench.store.save_original(frame, "调查一.csv")
    second = bench.store.save_original(pd.DataFrame({"温度": [14.5, 16.3]}), "调查二.csv")
    bench.resize(1280, 820)
    bench.show()
    panel = bench.open_analysis()
    bench.bind_analysis(panel, first["id"])
    QApplication.processEvents()

    tabs = panel.explore_tabs
    right = panel.explore_table_tabs
    data_tab, variables_tab = (next(i for i in range(right.count()) if right.tabText(i) == name)
                               for name in ("数据表", "变量表"))
    assert right.mapToGlobal(right.rect().center()).x() > tabs.tabBar().mapToGlobal(tabs.tabBar().rect().center()).x()
    QTest.mouseClick(right, Qt.MouseButton.LeftButton, pos=right.tabRect(data_tab).center())
    assert tabs.currentWidget() is panel.explore_data_view and right.currentIndex() == data_tab
    pd.testing.assert_frame_equal(panel.explore_data_view.model().frame, frame)
    panel.explore_data_view.setCurrentIndex(panel.explore_data_view.model().index(0, 1))

    QTest.mouseClick(right, Qt.MouseButton.LeftButton, pos=right.tabRect(variables_tab).center())
    assert tabs.currentWidget() is panel.explore_variables_view
    assert panel.explore_variables_view.currentIndex().row() == 1
    book = panel.explore_variables_view.model().frame.set_index("变量")
    assert book.loc["月份", "变量类型"] == "定类"
    panel.explore_variables_view.setCurrentIndex(panel.explore_variables_view.model().index(0, 0))
    QTest.mouseClick(right, Qt.MouseButton.LeftButton, pos=right.tabRect(data_tab).center())
    assert panel.explore_data_view.currentIndex().column() == 0

    QTest.mouseClick(tabs.tabBar(), Qt.MouseButton.LeftButton, pos=tabs.tabBar().tabRect(0).center())
    assert tabs.currentWidget() is panel.explore_sections["quality"]
    assert not right.isTabVisible(right.currentIndex())

    bench.bind_analysis(panel, second["id"])
    assert panel.explore_variables.key is None
    assert list(panel.explore_data_view.model().frame) == ["温度"]
    assert panel.explore_variables_view.model().frame["变量"].tolist() == ["温度"]


def test_exploration_audit_corrects_evidence_without_automatic_directions(bench):
    from PySide6.QtWidgets import QInputDialog
    from research_agent.exploration import ExplorationDirection, ExplorationIssue, ExplorationReview, ResearchDirections
    from research_agent.providers import ProviderConfig

    frame = pd.DataFrame({"分数": [float(i) for i in range(30)],
                          "组别": ["甲", "乙"] * 15})
    entry = bench.store.save_original(frame, "复核.csv")
    panel = bench.open_analysis(entry["id"])
    fact = next(item for item in panel.exploration["evidence"] if item["kind"] == "numeric")
    identifier = fact["id"]
    fact["metrics"]["中位数"] = 999
    fact["text"] = "分数中位数为 999。"
    issue = ExplorationIssue(evidence_id=identifier, kind="calculation", concern="中位数与复算不同。",
                             rationale="应核对选入计算的记录和分位数公式。",
                             check="对有效观测排序后计算中位数。")
    proposed = ExplorationDirection(question="分数的分布情况如何？", evidence_ids=[identifier],
                                    next_step="查看分数直方图和分位数。", check="核对有效记录。")
    def respond(config, prompt, payload, schema):
        evidence = next(item for item in payload["evidence"] if item["id"] == identifier)
        if schema is ExplorationReview:
            assert "999" in evidence["independent_check"]["differences"][0]
            return ExplorationReview(findings=[identifier], issues=[issue])
        assert "中位数 14.5" in evidence["text"]
        assert evidence["review_status"] == "采用复算结果"
        return ResearchDirections(directions=[proposed])

    with patch.object(panel, "model_consent", return_value=True), \
         patch.object(panel, "execute", side_effect=lambda run, done, label: done(run())), \
         patch("research_agent.exploration.structured_call", side_effect=respond) as model:
        panel.generate_exploration(ProviderConfig())
        assert panel.explore_tabs.currentIndex() == panel.corrections_tab
        assert not panel.use_explore_direction_button.isEnabled()
        audit = panel.explore_audit_view
        assert "999" in audit.local_report.toPlainText()
        assert issue.rationale in audit.model_report.toPlainText()
        assert "14.5" in audit.model_report.toPlainText()
        with patch.object(QInputDialog, "getMultiLineText", return_value=("复核时还应核对是否重复导入。", True)):
            audit.edit.click()
        assert "用户修订的判断依据" in audit.model_report.toPlainText()
        audit.choices["采用复算结果"].click()
        assert model.call_count == 1
        assert not panel.explore_directions
        panel.generate_model_directions(ProviderConfig())
        assert model.call_count == 2
        sent = next(item for item in model.call_args.args[2]["evidence"] if item["id"] == identifier)
        assert sent["review_note"] == "复核时还应核对是否重复导入。"
        assert "14.5" in panel.explore_sections["distribution"].report.toPlainText()
        assert "999" not in panel.explore_sections["distribution"].report.toPlainText()
        assert panel.use_explore_direction_button.isEnabled()
        panel.use_explore_direction_button.click()
        assert panel.saved_direction_text() == proposed.question
    pd.testing.assert_frame_equal(bench.store.load(entry["id"])[0].data, frame)


def test_accepted_evidence_selection_locates_statistics_and_switches_charts(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    frame = pd.DataFrame({"选项": ["道具┋皮肤", "皮肤", "道具"] * 10, "分数": list(range(30)),
                          "身高": list(range(170, 200)), "组别": ["甲", "乙"] * 15})
    entry = bench.store.save_original(frame, "复核选项.csv")
    bench.resize(1400, 900)
    bench.show()
    panel = bench.open_analysis(entry["id"])
    facts = panel.exploration["evidence"]
    multi = next(fact for fact in facts if fact["kind"] == "multiple")
    relation = next(fact for fact in facts if fact["kind"] == "association")
    numeric = next(fact for fact in facts if fact["kind"] == "numeric")
    multi_id, relation_id, numeric_id = (fact["id"] for fact in (multi, relation, numeric))
    distribution = panel.explore_sections["distribution"]
    panel.locate_exploration_evidence(multi_id)
    assert panel.explore_tabs.currentWidget() is distribution
    assert distribution.report.selected_evidence == multi_id
    assert multi_id[1:] in distribution.report.toPlainText()

    def position(report, identifier):
        cursor = report.textCursor()
        cursor.setPosition(report.evidence_blocks[identifier] + 1)
        return report.cursorRect(cursor).center()

    QApplication.processEvents()
    QTest.mouseClick(distribution.report.viewport(), Qt.MouseButton.LeftButton,
                     pos=position(distribution.report, numeric_id))
    assert distribution.plot.chart is numeric["chart"]
    assert distribution.report.selected_evidence == numeric_id

    panel.show_study_design()
    QApplication.processEvents()
    cited = panel.explore_evidence_report
    QTest.mouseClick(cited.viewport(), Qt.MouseButton.LeftButton, pos=position(cited, relation_id))
    relationships = panel.explore_sections["relationships"]
    assert cited.selected_evidence == relationships.report.selected_evidence == relation_id
    assert panel.stack.currentIndex() == 2 and panel.proposal_tabs.currentIndex() == 0
    QTest.mouseDClick(cited.viewport(), Qt.MouseButton.LeftButton, pos=position(cited, relation_id))
    assert panel.stack.currentIndex() == 1
    assert panel.explore_tabs.currentWidget() is relationships
    assert relationships.plot.chart is relation["chart"]



def test_exploration_review_sheet_filters_and_batches_visible_checks_once(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from research_agent.exploration import ExplorationIssue, ExplorationReview
    from research_agent.providers import ProviderConfig

    frame = pd.DataFrame({"分数": range(30), "组别": ["甲", "乙"] * 15,
                          "选项": ["甲┋乙", "乙", None] * 10})
    entry = bench.store.save_original(frame, "批量复核.csv")
    bench.resize(1500, 900)
    bench.show()
    panel = bench.open_analysis(entry["id"])
    facts = {item["kind"]: item for item in panel.exploration["evidence"]}
    numeric, category, multiple, quality = [facts[kind] for kind in ("numeric", "category", "multiple", "quality")]
    numeric["metrics"]["中位数"] = 999
    numeric["text"] = "复核原分数中位数 999。"
    same = {category["id"], multiple["id"]}
    unknown = quality["id"]
    different = numeric["id"]
    issues = [ExplorationIssue(evidence_id=identifier, kind="method", concern="需要复核这一条统计。",
                               rationale="核对取值与统计分母。", check="重新统计可用数据。")
              for identifier in same | {unknown, different}]

    def reply(_config, _prompt, payload, _schema):
        present = {item["id"] for item in payload["evidence"]}
        return ExplorationReview(findings=[],
                                 issues=[issue for issue in issues if issue.evidence_id in present])

    with patch.object(panel, "model_consent", return_value=True), \
         patch.object(panel, "execute", side_effect=lambda run, done, label: done(run())), \
         patch("research_agent.exploration.structured_call", side_effect=reply) as model:
        panel.generate_exploration(ProviderConfig())
        sheet = panel.explore_audit_view
        table = sheet.case_table
        QApplication.processEvents()
        assert table.rowCount() == 2
        assert same <= {item["id"] for item in panel.accepted_evidence()}
        assert sheet.summary_plot.chart.x == ("结果相异", "未核算")
        assert sheet.summary_plot.chart.y == (1, 1)
        assert sheet.summary_plot.minimumHeight() == sheet.summary_plot.maximumHeight() == 98
        assert panel.explore_direction_report.toPlainText() == ""

        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                         pos=table.visualItemRect(table.item(0, 0)).center())
        assert sheet.checked_identifiers() == [sheet.identifier_at(0)]
        sheet.toggle_checks.trigger()
        assert len(sheet.checked_identifiers()) == 2
        assert sheet.toggle_checks.text() == "全不选"
        sheet.toggle_checks.trigger()
        assert sheet.checked_identifiers() == []
        sheet.toggle_checks.trigger()

        different_filter, uncalculated_filter = sheet.result_filters.actions()
        different_filter.trigger()
        assert sheet.checked_identifiers() == [different]
        different_filter.trigger()
        assert set(sheet.checked_identifiers()) == {different, unknown}
        sheet.batch_actions["采用复算结果"].trigger()
        assert model.call_count == 1
        assert panel.explore_cases[different].decision == "采用复算结果"
        assert sheet.checked_identifiers() == [unknown]
        uncalculated_filter.trigger()
        assert [sheet.identifier_at(row) for row in sheet.visible_rows()] == [unknown]
        assert not sheet.batch_actions["采用复算结果"].isEnabled()
        sheet.batch_actions["保留本机结果"].trigger()
        assert model.call_count == 1
        assert panel.explore_cases[unknown].decision == "保留本机结果"

        sheet.toggle_checks.trigger()
        sheet.batch_actions["撤下此依据"].trigger()
        assert model.call_count == 1
        assert panel.explore_cases[unknown].decision == "撤下此依据"
        assert unknown in panel.withdrawn_evidence
        sent = {item["id"] for item in model.call_args.args[2]["evidence"]}
        assert not sent.intersection(same) and {unknown, different} <= sent
        assert sheet.summary_plot.chart.y == (1, 1)
        assert not panel.explore_directions


def test_conclusions_feed_only_explicit_generation_and_restore_custom_evidence(bench, data):
    from PySide6.QtWidgets import QInputDialog
    from research_agent.providers import ProviderConfig

    panel = bench.open_analysis(bench.store.save_original(data, "结论.csv")["id"])
    tabs = panel.explore_tabs
    current_names = lambda: [tabs.tabText(i) for i in range(panel.corrections_tab + 1) if tabs.isTabVisible(i)]
    assert current_names() == ["数据质量", "变量分布", "变量关系"]
    assert not panel.explore_directions
    fact = panel.accepted_evidence()[0]
    panel.select_exploration_evidence(fact["id"])
    panel.withdraw_conclusion_evidence()
    assert fact["id"] in panel.temporary_evidence_report.evidence_blocks
    assert fact["id"] not in {item["id"] for item in panel.accepted_evidence()}
    panel.restore_conclusion_evidence()
    assert fact["id"] in panel.explore_evidence_report.evidence_blocks
    with patch.object(QInputDialog,"getMultiLineText",return_value=("需核对渠道构成。",True)):
        panel.add_custom_evidence()
    assert "U001" in panel.explore_evidence_report.toPlainText()
    assert not panel.explore_directions
    panel.generate_local_directions()
    assert panel.explore_directions[0].evidence_ids == ["U001"]
    assert "渠道构成" in panel.explore_directions[0].question
    panel.withdraw_conclusion_evidence()
    assert not panel.explore_directions
    assert "U001" in panel.temporary_evidence_report.evidence_blocks
    with patch.object(panel,"model_consent",return_value=True), \
         patch.object(panel,"execute",side_effect=lambda run,done,label:done(run())), \
         patch("research_agent.desktop.model_research_directions",return_value=[]) as gen:
        panel.generate_model_directions(ProviderConfig())
    assert "U001" not in {item["id"] for item in gen.call_args.args[0]}


def test_variable_drag_reorders_filtered_rows_previews_and_saved_data(window, data):
    window.accept_data(data,"列顺序.csv")
    window.generate_proposal()
    source, hidden, target = data.columns
    window.editor_filters.search.setText("所用时间")
    assert window.proposal_table.isRowHidden(window.variable_row(hidden))
    window.editor_filters.search.clear()
    grid = window.proposal_table
    target_y = grid.rowViewportPosition(window.variable_row(target)) + grid.rowHeight(window.variable_row(target)) - 2
    selected, after, _ = grid.drop_target(target_y)
    assert selected == target and after
    grid.move_variable.emit(source, selected, after)
    assert window._visible_refs == (hidden, target, source)
    assert grid.verticalHeaderItem(window.variable_row(source)).text() == "3"
    assert window.variable_ref(grid.currentRow()) == source
    assert list(window.editor_data.model().frame) == ["性别", "信息渠道", "所用时间"]
    window.preview_dataset()
    assert list(window._preview["full"]) == ["性别", "信息渠道", "所用时间"]
    window.set_dataset_sample("independent");window.save_dataset()
    saved = window.store.load(window.saved_preview_id)[0]
    assert list(saved.data) == ["性别", "信息渠道", "所用时间"]
    assert list(saved.raw) == list(data)
    assert any(step["action"] == "order_columns" for step in saved.log)


def test_duplicate_review_locates_records_and_returns_to_the_same_dataset(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    frame = pd.DataFrame({"组别": ["甲", "乙", "甲", "丙", "乙"], "成绩": [4., 7., 4., 9., 7.]})
    entry = bench.store.save_original(frame, "重复行.csv")
    key = entry["id"]
    panel = bench.open_analysis(key)
    assert panel.exploration["duplicate_groups"] == [(1, 3), (2, 5)]
    assert panel.duplicate_table.model().frame.values.tolist() == [[1, 1, 3], [2, 2, 5]]
    assert panel.explore_tabs.tabText(panel.corrections_tab) == "待复核单"
    assert panel.temporary_evidence_page.currentWidget() is panel.temporary_evidence_empty
    assert not hasattr(panel, "duplicate_ack") and not hasattr(panel, "research_notes") and not hasattr(panel, "subject")
    panel.duplicate_table.doubleClicked.emit(panel.duplicate_table.model().index(1, 2))
    assert panel.explore_tabs.currentWidget() is panel.explore_data_view
    assert panel.explore_data_view.currentIndex().row() == 4
    assert {index.row() for index in panel.explore_data_view.selectedIndexes()} == {4}
    panel.set_analysis_stage(2)
    panel.method_browser.select("frequency")
    panel.variables.set_selected(["组别"])
    panel.add_manual_step()
    panel.design.setCurrentIndex(panel.design.findData("independent"))
    panel.analysis_confirmed.setChecked(True)
    with patch.object(panel, "execute", side_effect=lambda work, done, label="任务": done(work())):
        panel.compute()
    assert panel.stack.currentIndex() == 3
    assert panel.result_steps[0][0].n_used == 5
    assert len(panel.workspace.data) == 5
    [edit] = panel.quality_issues.findChildren(QPushButton)
    assert edit.text() == "返回编辑数据集"
    panel.set_analysis_stage(1)
    panel.explore_tabs.setCurrentWidget(panel.explore_sections["quality"])
    edit.click()
    assert bench.workflow_for("analysis", key) is None
    editor = bench.workflow_for("process", key).panel
    assert editor.flow.currentIndex() == 1
    pd.testing.assert_frame_equal(editor.draft.data, frame)


@pytest.mark.parametrize("has_duplicates", [False, True])
def test_quality_shows_missing_summary_and_editor_in_chart_footer(bench, has_duplicates):
    frame = pd.DataFrame({"序号": [1, 2, 3], "成绩": [10., None, 30.]})
    if has_duplicates:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    key = bench.store.save_original(frame, "缺失.csv")["id"]
    panel = bench.open_analysis(key)
    section = panel.explore_sections["quality"]
    panel.explore_tabs.setCurrentWidget(section)
    assert panel.quality_issues.isHidden() == (not has_duplicates)
    assert section.chart_footer.itemAt(1).widget() is panel.quality_edit_button
    assert not panel.quality_edit_button.isHidden()
    assert "合并展示。此次检查到 1 个缺失单元格，确认无误后可继续分析" in section.note.text()
    assert "右下角「返回编辑数据集」" in section.note.text()
    panel.quality_edit_button.click()
    assert bench.workflow_for("process", key) is not None


def test_execute_selected_step_previews_local_results_and_optional_model_review(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QListWidget, QMessageBox, QPushButton, QTabWidget, QTextBrowser
    from research_agent.result_review import ConclusionReview

    save_model(bench, "preview-model")
    frame = pd.DataFrame({"组别": ["甲", "乙", "乙"], "得分": [11., 23., 37.]})
    panel = bench.open_analysis(bench.store.save_original(frame, "预览.csv")["id"])
    panel.set_analysis_stage(2)
    assert [panel.planning_tabs.tabText(i) for i in range(panel.planning_tabs.count())
            if panel.planning_tabs.isTabVisible(i)] == [
        "生成方案", "自主分析", "执行清单"]
    assert [panel.proposal_tabs.tabText(i) for i in range(panel.proposal_tabs.count())] == ["研究设计", "方案详情"]
    design = panel.proposal_tabs.widget(0)
    for subject in (panel.saved_explore_directions, panel.design, panel.explore_evidence_report, panel.compare_plan_button):
        assert design.isAncestorOf(subject)
    assert panel.proposal_details.isAncestorOf(panel.adopt_plan_button)
    assert panel.queue_planning.isAncestorOf(panel.run_button)
    assert not panel.execute_step_button.isEnabled()
    for method, column in (("descriptive", "得分"), ("frequency", "组别")):
        panel.method_browser.select(method)
        panel.variables.set_selected([column])
        panel.add_manual_step()
    assert panel.planning_tabs.currentWidget() is panel.queue_planning
    assert panel.plan_queue.currentRow() == -1 and panel.selection_actions.isHidden()
    panel.plan_queue.setCurrentRow(1)
    assert panel.execute_step_button.isEnabled()
    response = ConclusionReview(checks=[{"conclusion": "可以比较组别频数", "limitation": "仅描述样本",
                                           "evidence_ids": ["R001"]}], follow_up=["核对样本来源"])

    def preview_tabs():
        [dialog] = [widget for widget in panel.findChildren(QDialog)
                    if widget.isVisible() and widget.windowTitle().startswith("临时结果")]
        assert "第 2 步" in dialog.windowTitle()
        tabs = dialog.findChild(QTabWidget)
        return dialog, tabs

    menu = panel.execute_step_button.menu()
    with patch.object(panel, "execute", side_effect=lambda work, done, label="任务": done(work())), \
         patch.object(panel, "model_consent", return_value=True) as consent, \
         patch("research_agent.result_review.structured_call", return_value=response) as review:
        processing_choice(menu, "本机处理").trigger()
        dialog, tabs = preview_tabs()
        assert tabs.tabText(0) == "结果摘要"
        assert "图表" in [tabs.tabText(i) for i in range(tabs.count())]
        assert not review.called and not consent.called
        dialog.accept()

        processing_choice(menu, "preview-model处理").trigger()
        dialog, tabs = preview_tabs()
        assert tabs.tabText(tabs.count() - 2) == "模型解读"
        assert tabs.tabText(tabs.count() - 1) == "执行代码"
        summary = tabs.widget(tabs.count() - 2).toPlainText()
        assert "可以比较组别频数" in summary and "纳入 3 行" in summary
        context = review.call_args.args[2]
        assert context["outcome"] == "组别" and "得分" not in str(context)
        dialog.accept()

        review.side_effect = ValueError("模型连接失败")
        processing_choice(menu, "preview-model处理").trigger()
        dialog, tabs = preview_tabs()
        assert "模型连接失败" in tabs.widget(tabs.count() - 2).toPlainText()
        assert isinstance(tabs.widget(0), QTextBrowser)
        dialog.accept()

    assert not panel.analysis_confirmed.isChecked()
    assert panel.run_directory is None and panel.stack.currentIndex() == 2
    assert [step.plan.kind for step in panel.scheduled_steps] == ["descriptive", "frequency"]
    assert not list((bench.home / "outputs").glob("*/results.json"))
    dataset = panel.dataset_id
    assert len(panel.step_history.records(dataset)) == 3
    assert not panel.step_history.records("other-dataset")
    bench.dock_for(panel).close()
    panel = bench.open_analysis(dataset)
    panel.show_step_history()
    history = next(widget for widget in panel.findChildren(QDialog) if widget.windowTitle() == "执行记录")
    listing = history.findChild(QListWidget)
    assert listing.count() == 3
    listing.setCurrentRow(1)
    controls = {control.text(): control for control in history.findChildren(QPushButton)}
    controls["打开"].click()
    dialog, tabs = preview_tabs()
    assert "可以比较组别频数" in tabs.widget(tabs.count() - 2).toPlainText()
    dialog.accept()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        controls["删除"].click()
    assert listing.count() == len(panel.step_history.records(dataset)) == 2
    history.accept()
    viewer = bench.open_data(dataset, 3)
    _, _, _, records = viewer.preview_histories["执行记录"]
    assert records.count() == 2 and "第 2 步" in records.item(0).text()
    records.setCurrentRow(0)
    viewer.open_preview_record("执行记录")
    preview = next(widget for widget in viewer.findChildren(QDialog) if widget.windowTitle().startswith("临时结果"))
    assert preview.findChild(QTabWidget).tabText(0) == "结果摘要"
    preview.close()


def test_manual_result_uses_parameters_and_displays_reproducible_code(bench, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog, QPushButton, QTabWidget

    frame = pd.DataFrame({"组别": ["甲", "乙", "乙"], "得分": [11., 23., 37.]})
    panel = bench.open_analysis(bench.store.save_original(frame, "自选计算.csv")["id"])
    panel.set_analysis_stage(2)
    panel.planning_tabs.setCurrentWidget(panel.manual_planning)
    assert panel.manual_form.isHidden() and not panel.manual_run_button.isEnabled()
    assert panel.manual_splitter.count() == 3
    panel.method_toggle.click()
    assert panel.method_browser.isHidden()
    panel.method_toggle.click()
    assert not panel.method_browser.isHidden()
    panel.method_browser.select("frequency")
    panel.variables.set_selected(["组别"])
    with patch.object(panel, "execute", side_effect=lambda work, done, label="任务": done(work())):
        processing_choice(panel.manual_run_button.menu(), "本机处理").trigger()
    tabs = panel.manual_result_tabs
    assert tabs.tabText(0) == "频数_组别"
    assert "结果摘要" not in [tabs.tabText(i) for i in range(tabs.count())]
    code_tab = tabs.widget(tabs.count() - 1)
    languages = code_tab.findChild(QTabWidget)
    assert [languages.tabText(i) for i in range(languages.count())] == ["Python", "R"]
    assert "tabulate(" in languages.widget(1).toPlainText()
    target = tmp_path / "input_snapshot.json"
    export_input = next(widget for widget in code_tab.findChildren(QPushButton) if widget.text() == "导出复现输入")
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "JSON")):
        export_input.click()
    python = languages.widget(0).toPlainText().replace('"input_snapshot.json"', repr(str(target)))
    scope = {}
    exec(python, scope)
    assert scope["result"].n_used == 3
    assert not panel.scheduled_steps and panel.step_history.records(panel.dataset_id) == []
    history = panel.manual_history.records(panel.dataset_id)
    assert len(history) == 1
    record = panel.manual_history.open(panel.dataset_id, history[0]["id"])
    assert record[1].kind == "frequency" and record[2].n_used == 3
    viewer = bench.open_data(panel.dataset_id, 3)
    _, _, _, records = viewer.preview_histories["生成记录"]
    assert records.count() == 1 and "本机" in records.item(0).text()
    panel.manual_history.delete(panel.dataset_id, history[0]["id"])
    assert not panel.manual_history.records(panel.dataset_id)
    viewer.refresh()
    assert records.count() == 0
    panel.variables.set_selected([])
    assert tabs.count() == 0


def test_variable_dropdown_keeps_multiple_choices_open_and_closes_single_choice(bench):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    frame = pd.DataFrame({"成绩": [12., 20., 13., 34.], "练习": [5., 2., 7., 3.], "时数": [1., 3., 2., 7.]})
    bench.show()
    panel = bench.open_analysis(bench.store.save_original(frame, "变量选择.csv",sample_type="independent")["id"])
    panel.set_analysis_stage(2)
    panel.planning_tabs.setCurrentWidget(panel.manual_planning)
    panel.method_browser.select("regression")
    picker = panel.predictors
    QApplication.processEvents()
    assert picker.width() >= 120

    def open_picker():
        picker.popup.popup(picker.mapToGlobal(picker.rect().bottomLeft()))
        QApplication.processEvents()

    def choose(name):
        item = picker.list.findItems(name, Qt.MatchFlag.MatchExactly)[0]
        point = picker.list.visualItemRect(item).center()
        QTest.mouseClick(picker.list.viewport(), Qt.MouseButton.LeftButton, pos=point)
        return item

    open_picker()
    assert choose("练习").checkState() == Qt.CheckState.Checked
    assert choose("时数").checkState() == Qt.CheckState.Checked
    assert picker.popup.isVisible()
    assert picker.selected() == ["练习", "时数"] and picker.toolTip() == "练习、时数"
    assert [(icon.isNull(), label) for row in picker.caption_lines for icon, label in row] == [
        (False, "练习"), (False, "时数")]
    assert choose("练习").checkState() == Qt.CheckState.Unchecked
    QTest.keyClick(picker.popup, Qt.Key.Key_Escape)
    assert not picker.popup.isVisible()
    panel.method_browser.select("correlation")
    open_picker()
    choose("成绩")
    assert picker.selected() == ["成绩"] and not picker.popup.isVisible()


def test_planner_tables_advanced_controls_and_export_menu(bench):
    from PySide6.QtWidgets import QApplication

    entry = bench.store.save_original(pd.DataFrame({"A": [1., 3., 4.], "B": ["甲", "乙", "甲"]}), "对照.csv",sample_type="independent")
    bench.show()
    panel = bench.open_analysis(entry["id"])
    panel.set_analysis_stage(2)
    panel.planning_tabs.setCurrentWidget(panel.manual_planning)
    panel.method_browser.select("ml_forest")
    controls = panel.advanced_parameters
    controls.toggle.click()
    assert not controls.content.isHidden()
    assert controls.controls["criterion"][1].currentData() == "gini"
    cap = controls.controls["feature_rule"][1]
    cap.setCurrentIndex(cap.findData("count"))
    assert controls.form.isRowVisible(controls.controls["max_features"][1])
    panel.planning_tables.setCurrentIndex(1)
    assert panel.planning_tabs.currentWidget() is panel.planning_data_view
    panel.planning_data_view.setCurrentIndex(panel.planning_data_view.model().index(0, 1))
    panel.planning_tables.setCurrentIndex(2)
    assert panel.planning_tabs.currentWidget() is panel.planning_variables_view
    assert panel.planning_variables_view.currentIndex().row() == 1
    assert panel.planning_tables.currentIndex() == 2
    panel.planning_tabs.setCurrentWidget(panel.manual_planning)
    QApplication.processEvents()
    assert panel.planning_tables.currentIndex() == 0
    assert [action.text() for action in panel.export_menu_button.menu().actions()] == [
        "完整复现包", "HTML", "PDF", "Word", "Markdown（默认）"]


def test_chart_style_is_persisted_and_used_for_new_figures(bench, tmp_path):
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QDialog
    from research_agent.chart_settings import ChartSettings
    from research_agent.charts import create_charts
    from research_agent.analysis import run_analysis

    def confirm(dialog):
        dialog.select_color(QColor("#a112cb"))
        dialog.style_picker.setCurrentIndex(dialog.style_picker.findData("paper"))
        return QDialog.DialogCode.Accepted

    with patch.object(ChartSettings, "exec", confirm):
        bench.choose_chart_appearance()
    assert bench.load_appearance()[2:] == ("#a112cb", "paper")
    entry = bench.store.save_original(pd.DataFrame({"x": [4., 3., 7., 9., 8., 0.]}), "图表.csv")
    panel = bench.open_analysis(entry["id"])
    panel.method_browser.select("viz_hist")
    panel.outcome.setCurrentIndex(panel.outcome.findData("x"))
    plan = panel.make_plan()
    from research_agent.analysis_workflow import ScheduledStep
    data, prepared = panel.prepare_scheduled_step(ScheduledStep(plan, "自主分析"))
    assert prepared.chart_color == "#a112cb" and prepared.chart_style == "paper"
    charts = create_charts(data, prepared, run_analysis(data, prepared), tmp_path / "charts")
    svg = next(chart for chart in charts if chart.suffix == ".svg")
    assert "#a112cb" in svg.read_text(encoding="utf-8")


def test_sample_type_is_required_before_plan_generation_and_final_calculation(bench):
    frame = pd.DataFrame({"组别": ["甲", "乙", "乙"], "成绩": [11., 23., 37.]})
    panel = bench.open_analysis(bench.store.save_original(frame, "样本类型.csv")["id"])
    panel.show_study_design()
    assert panel.compare_plan_button.menu() is None
    panel.compare_plan_button.click()
    assert "样本类型" in bench.messages[-1] and panel.options is None
    panel.method_browser.select("frequency")
    panel.variables.set_selected(["组别"])
    panel.add_manual_step()
    panel.analysis_confirmed.setChecked(True)
    with patch.object(panel, "execute", side_effect=lambda run, done, label="任务": done(run())) as execute:
        panel.run_button.click()
        assert not execute.called and panel.stack.currentIndex() == 2
        assert panel.planning_tabs.currentWidget() is panel.proposal_tabs
        assert panel.proposal_tabs.currentIndex() == 0 and "样本类型" in bench.messages[-1]
        panel.design.setCurrentIndex(panel.design.findData("independent"))
        processing_choice(panel.compare_plan_button.menu(), "本机处理").trigger()
        assert panel.options and panel.proposal_tabs.currentWidget() is panel.proposal_details
        panel.analysis_confirmed.setChecked(True)
        panel.compute()
        assert execute.called and panel.stack.currentIndex() == 3


def test_paired_analysis_chooses_identifier_in_context(bench):
    from PySide6.QtWidgets import QInputDialog
    from research_agent.analysis import run_analysis

    frame = pd.DataFrame({"样本编号": ["A", "A", "B", "B", "C", "C", "D", "D"],
                          "组别": ["前", "后"] * 4, "得分": [1., 3., 5., 9., 10., 11., 14., 18.]})
    panel = bench.open_analysis(bench.store.save_original(frame, "配对.csv")["id"])
    panel.set_analysis_stage(2)
    panel.design.setCurrentIndex(panel.design.findData("paired"))
    panel.add_saved_direction("按组别比较得分的配对差异")
    with patch.object(QInputDialog, "getItem", return_value=("样本编号", True)) as chooser:
        panel.generate_local_options()
    assert chooser.call_args.args[3] == ["样本编号"]
    panel.adopt_option()
    paired = next(step for step in panel.scheduled_steps if step.plan.kind == "paired_t")
    prepared, plan = panel.prepare_scheduled_step(paired)
    assert plan.design == "paired" and plan.subject == "样本编号"
    assert run_analysis(prepared, plan).n_used == 8


def test_goal_and_reviewed_evidence_drive_adoption_supplement_and_manual_results(bench):
    import json
    from PySide6.QtCore import Qt
    from research_agent.exploration_audit import ExplorationCase

    data = pd.DataFrame({"组别": ["甲", "乙"] * 12,
                         "分数": [float(i + i % 2 * 2) for i in range(24)],
                         "地区": ["东", "西", "南"] * 8})
    entry = bench.store.save_original(data, "规划.csv")
    panel = bench.open_analysis(entry["id"])
    facts = panel.exploration["evidence"]
    grouping = next(item for item in facts if item["kind"] == "groups" and item["fields"] == ["组别", "分数"])
    withdrawn = next(item for item in facts if item["kind"] == "category" and item["fields"] == ["地区"])
    pending = next(item for item in facts if item["kind"] == "numeric")
    panel.explore_cases = {item["id"]: ExplorationCase(item) for item in (grouping, withdrawn, pending)}
    panel.resolve_exploration_cases([grouping["id"]], "保留本机结果")
    panel.resolve_exploration_cases([withdrawn["id"]], "撤下此依据")
    panel.set_analysis_stage(2)
    panel.design.setCurrentIndex(panel.design.findData("independent"))

    panel.generate_local_options()
    assert panel.options.question
    assert panel.proposal_tabs.currentWidget() is panel.proposal_details
    assert not panel.saved_direction_text()
    assert panel.options.steps[0].group == "组别"
    question = "比较组别之间的分数差异"
    panel.add_saved_direction(question, [grouping["id"]])
    directions, supplied = panel.planning_context()
    assert directions == [question]
    assert supplied[0]["id"] == grouping["id"]
    assert supplied[0]["decision"] == "保留本机结果"
    assert {withdrawn["id"], pending["id"]}.isdisjoint(item["id"] for item in supplied)
    panel.generate_local_options()
    assert [step.kind for step in panel.options.steps] == ["descriptive", "independent_t"]
    assert grouping["id"] in panel.options.steps[1].evidence_ids
    assert "Welch" in panel.proposal_report.toPlainText()
    panel.adopt_option()
    assert panel.planning_tabs.currentWidget() is panel.queue_planning
    panel.method_browser.select("frequency")
    panel.variables.set_selected(["组别"])
    panel.add_manual_step()
    assert [item.source for item in panel.scheduled_steps] == ["本机方案", "本机方案", "补充分析"]

    with patch.object(panel, "execute", side_effect=lambda work, done, label="任务": done(work())):
        panel.analysis_confirmed.setChecked(True)
        panel.compute()
        study = panel.run_directory
        results = json.loads((study/"results.json").read_text(encoding="utf-8"))
        assert [step["source"] for step in results["steps"]][-1] == "补充分析"
        assert "Welch" in (study/"report.html").read_text(encoding="utf-8")
        assert "补充分析" in (study/"report.html").read_text(encoding="utf-8")
        assert panel.result_step_picker.count() == 3
        panel.result_step_picker.setCurrentIndex(2)
        assert "频数" in panel.result_text.toPlainText()

        panel.set_analysis_stage(2)
        panel.choose_manual_planning()
        assert panel.planning_tabs.currentWidget() is panel.manual_planning
        assert [item.source for item in panel.scheduled_steps] == ["自主分析"]
        panel.analysis_confirmed.setChecked(True)
        panel.compute()
        manual = json.loads((panel.run_directory/"provenance.json").read_text(encoding="utf-8"))
        assert manual["adopted_proposal"] is None
        assert [step["plan"]["kind"] for step in manual["steps"]] == ["frequency"]


def test_execution_queue_reorder_is_used_for_final_report(bench):
    from PySide6.QtCore import QModelIndex
    from PySide6.QtWidgets import QAbstractItemView

    data = pd.DataFrame({"组别": ["甲", "乙"] * 12, "得分": [float(i) for i in range(24)]})
    panel = bench.open_analysis(bench.store.save_original(data, "顺序.csv")["id"])
    panel.set_analysis_stage(2)
    panel.design.setCurrentIndex(panel.design.findData("independent"))
    for method, field in (("descriptive", "得分"), ("frequency", "组别")):
        panel.method_browser.select(method)
        panel.variables.set_selected([field])
        panel.add_manual_step()
    queue = panel.plan_queue
    assert queue.dragDropMode() == QAbstractItemView.DragDropMode.InternalMove
    root = QModelIndex()
    assert queue.model().moveRow(root, 1, root, 0)
    queue.reordered.emit()
    assert [step.plan.kind for step in panel.scheduled_steps] == ["frequency", "descriptive"]
    assert queue.item(0).text().startswith("1. 自主分析 · 通用方法_频数")
    assert queue.item(1).text().startswith("2. 自主分析 · 通用方法_描述")
    with patch.object(panel, "execute", side_effect=lambda work, done, label="任务": done(work())):
        panel.analysis_confirmed.setChecked(True)
        panel.compute()
    report = (panel.run_directory / "report.md").read_text(encoding="utf-8")
    assert report.index("分析 1 · 频数") < report.index("分析 2 · 描述")
    assert "方法路径　通用方法_频数" in report


def test_automatic_step_loads_actual_method_and_parameters_in_manual_analysis(bench):
    from research_agent.data import demo_data
    from research_agent.export import result_payload

    panel = bench.open_analysis(bench.store.save_original(demo_data(), "复现.csv")["id"])
    panel.set_analysis_stage(2)
    panel.design.setCurrentIndex(panel.design.findData("independent"))
    panel.add_saved_direction("用年龄和指标预测实验组，采用机器学习_随机森林；树数量=20；最大深度=5；随机种子=17")
    panel.generate_local_options()
    assert "机器学习_随机森林" in panel.proposal_report.toPlainText()
    panel.adopt_option()
    panel.plan_queue.setCurrentRow(0)
    step = panel.scheduled_steps[0]
    data, plan = panel.prepare_scheduled_step(step)
    panel.load_plan_step_button.click()
    assert panel.planning_tabs.currentWidget() is panel.manual_planning
    assert panel.manual_method == "ml_forest" and panel.seed.value() == 17
    assert panel.advanced_parameters.values() == {"max_depth": 5, "n_estimators": 20}
    reproduced_plan = panel.make_plan()
    assert reproduced_plan == plan
    from research_agent.analysis import run_analysis
    assert result_payload(run_analysis(data, reproduced_plan)) == result_payload(run_analysis(data, plan))
    panel.seed.setValue(23)
    assert panel.make_plan().seed == 23


def test_invalid_remote_study_displays_local_fallback_with_specific_reason(bench):
    from research_agent.analysis_workflow import StudyProposal, StudyStep
    from research_agent.providers import ProviderConfig

    data = pd.DataFrame({"组别": ["甲", "乙"] * 8, "分数": list(range(16))})
    entry = bench.store.save_original(data, "回退.csv")
    panel = bench.open_analysis(entry["id"])
    panel.set_analysis_stage(2)
    panel.add_saved_direction("比较组别之间的分数差异")
    panel.design.setCurrentIndex(panel.design.findData("independent"))
    invalid = StudyProposal(question="检查统计分布。", steps=[
        StudyStep(kind="normality", outcome="组别", purpose="检查分布。",
                  reason="了解组别分布。", cautions="确认组别含义。")
    ])
    with patch.object(panel, "model_consent", return_value=True), \
         patch.object(panel, "execute", side_effect=lambda work, done, label: done(work())), \
         patch("research_agent.analysis_workflow.structured_call", return_value=invalid) as model:
        panel.generate_ai_options(ProviderConfig())
    assert model.call_count == 2
    assert panel.option_source == "本机备选方案" and panel.adopt_plan_button.isEnabled()
    assert [step.kind for step in panel.options.steps] == ["descriptive", "independent_t"]
    assert "组别" in panel.options.checks[0] and "二分类" in panel.options.checks[0]


def test_conclusion_review_uses_calculated_summary_only(bench, data, tmp_path):
    from research_agent.analysis import AnalysisResult
    from research_agent.models import AnalysisPlan
    from research_agent.result_review import ConclusionCheck, ConclusionReview

    entry=bench.store.save_original(data,"review.csv")
    save_model(bench,"review-model")
    panel=bench.open_analysis(entry["id"])
    assert not panel.review_conclusion_button.isEnabled()
    result=AnalysisResult("描述统计",3,3,0,metrics={"中位数":3.0},
                          tables={"测试集预测":pd.DataFrame({"原行索引":["专有标识"]}),
                                  "描述统计":pd.DataFrame({"均值":[3.25]})})
    plan=AnalysisPlan(outcome="指标",question="观察指标分布")
    response=ConclusionReview(checks=[ConclusionCheck(conclusion="可汇报样本的中位数",
        limitation="描述仅适用于当前样本",evidence_ids=["R002"])],follow_up=["复核样本来源"])
    with patch.object(panel,"model_consent",return_value=True) as consent, \
         patch.object(panel,"execute",side_effect=lambda run,done,label:done(run())), \
         patch("research_agent.result_review.structured_call",return_value=response) as call:
        panel.show_results(result,tmp_path,plan)
        consent.assert_not_called()
        call.assert_not_called()
        processing_choice(panel.review_conclusion_button.menu(),"本机处理").trigger()
        call.assert_not_called()
        processing_choice(panel.review_conclusion_button.menu(),"review-model处理").trigger()
    assert consent.call_args.kwargs["conclusion"]
    config,_,payload,_=call.call_args.args
    assert config.model=="review-model"
    assert "专有标识" not in str(payload) and "均值 = 3.25" in str(payload)
    contents=panel.result_review_view.toPlainText()
    assert "中位数 = 3" in contents and "复核样本来源" in contents
    assert result.metrics=={"中位数":3.0}


def test_result_toolbar_exports_all_three_formats_from_menu(bench, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    from docx import Document
    from research_agent.analysis import AnalysisResult
    from research_agent.models import AnalysisPlan

    key = bench.store.save_original(pd.DataFrame({"成绩": [5., 7., 9.]}), "报告.csv")["id"]
    panel = bench.open_analysis(key)
    result = AnalysisResult("描述统计", 3, 3, 0, warnings=["核实抽样范围"],
                            notes=["前提条件　已清理缺失项 <示例>"])
    source = tmp_path / "report.html"
    source.write_text("<h1>研究报告</h1><p>成绩记录</p>", encoding="utf-8")
    panel.show_results(result, tmp_path, AnalysisPlan(outcome="成绩"))
    assert [panel.result_tabs.tabText(index) for index in range(panel.result_tabs.count())] == ["研究概述", "图表"]
    assert panel.result_tabs.currentWidget() is panel.result_text
    for label in ("采用描述统计", "需核实事项", "处理与诊断", "前提条件"):
        assert panel.result_text.document().find(label).charFormat().fontWeight() >= 700
    assert "<示例>" in panel.result_text.toPlainText()
    layout = panel.result_tabs.parentWidget().layout()
    toolbar = layout.itemAt(2).layout()
    assert [toolbar.itemAt(i).widget().text() for i in range(3)] == ["导出报告", "打开结果文件夹", "复核结论"]

    for extension, action in zip(("html", "pdf", "docx"), panel.export_menu_button.menu().actions()[1:]):
        filename = str(tmp_path / "结果.第一轮")
        with (
            patch.object(QFileDialog, "getSaveFileName", return_value=(filename, "")) as dialog,
            patch.object(panel, "execute", side_effect=lambda work, done, label: done(work())),
        ):
            action.trigger()
        dialog.assert_called_once()
        assert dialog.call_args.args[2] == f"{panel.workspace.source}_分析报告.{extension}"
        assert f"结果.第一轮.{extension}" in bench.messages[-1]
    assert (tmp_path / "结果.第一轮.html").read_bytes() == source.read_bytes()
    assert (tmp_path / "结果.第一轮.pdf").read_bytes().startswith(b"%PDF-")
    assert Document(tmp_path / "结果.第一轮.docx").paragraphs[0].text == "研究报告"
    (tmp_path / "analysis_bundle.zip").write_bytes(b"archive")
    target = tmp_path / "自定义复现包.zip"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")) as dialog:
        panel.export_menu_button.menu().actions()[0].trigger()
    assert dialog.call_args.args[2] == f"{panel.workspace.source}_分析报告.zip"
    assert target.read_bytes() == b"archive"


def test_final_model_option_summarizes_every_step_and_saves_interpretation(bench):
    from research_agent.result_review import ConclusionReview

    entry = bench.store.save_original(pd.DataFrame({
        "组别": ["甲", "乙", "甲", "乙"], "活动": ["机密标签", "北", "南", "北"]}), "综合报告.csv")
    save_model(bench, "final-model")
    panel = bench.open_analysis(entry["id"])
    panel.design.setCurrentIndex(panel.design.findData("independent"))
    panel.method_browser.select("frequency")
    for column in ("组别", "活动"):
        panel.variables.set_selected([column])
        panel.add_manual_step()
    panel.analysis_confirmed.setChecked(True)
    panel.plan_queue.setCurrentRow(0)
    actions = panel.selection_actions.layout()
    assert [actions.itemAt(i).widget().text() for i in range(actions.count())] == ["移除选中步骤", "载入自主分析", "执行选中步骤"]
    menu = panel.execute_step_button.menu()
    menu.aboutToShow.emit()
    assert menu.minimumWidth() == menu.maximumWidth() == panel.execute_step_button.width()

    review = ConclusionReview.model_validate({
        "checks": [{"conclusion": "两步可报告类别构成", "limitation": "只适用于当前记录",
                    "evidence_ids": ["R001"]}],
        "follow_up": ["核对抽样设计"],
    })
    with (
        patch.object(panel, "model_consent", return_value=True) as consent,
        patch.object(panel, "execute", side_effect=lambda work, done, label: done(work())),
        patch("research_agent.result_review.structured_call", return_value=review) as call,
    ):
        processing_choice(panel.run_button.menu(), "final-model处理").trigger()
    consent.assert_called_once()
    assert consent.call_args.kwargs["conclusion"]
    payload = call.call_args.args[2]
    assert [step["step"] for step in payload["steps"]] == [1, 2]
    assert "机密标签" not in str(payload)
    assert panel.result_tabs.tabText(0) == "研究概述"
    assert panel.result_tabs.tabText(panel.result_tabs.count() - 1) == "模型解读"
    assert "两步可报告类别构成" in (panel.run_directory / "report.html").read_text(encoding="utf-8")
    panel.result_step_picker.setCurrentIndex(1)
    assert panel.result_tabs.widget(panel.result_tabs.count() - 1).toPlainText().find("核对抽样设计") >= 0


def test_purging_variable_persists_without_altering_raw_data(window, data):
    from PySide6.QtCore import Qt

    window.accept_data(data,"清理.csv")
    window.generate_proposal()
    ref=data.columns[1]
    window.proposal_table.item(window.variable_row(ref),0).setCheckState(Qt.CheckState.Checked)
    window.recycle_selected_variables()
    window.editor_tabs.setCurrentIndex(3)
    window._recycle_items[ref].setSelected(True)
    window.cancel_recycled_button.click()
    assert not window.delete_recycled_button.isEnabled()
    window._recycle_items[ref].setSelected(True)
    window.delete_recycled_button.click()
    assert ref in window.current_plan().purged and ref not in window._recycle_items
    window.preview_dataset()
    window.set_dataset_sample("independent");window.save_dataset()
    saved,_=window.store.load(window.saved_preview_id)
    assert "性别" not in saved.data and saved.recycled.empty
    pd.testing.assert_frame_equal(saved.raw,data)


def test_warehouse_open_edit_analyze_and_history_are_scoped(bench,data):
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    first=bench.store.save_original(data,"a.csv");second=bench.store.save_original(data,"b.csv");bench.warehouse.refresh()
    key=first["id"]
    bench.warehouse.analysis_button.click()
    analysis=bench.workflow_for("analysis",None).panel
    assert analysis.stack.currentIndex()==0 and not analysis.selection_button.isEnabled()
    analysis.analysis_dataset.setCurrentIndex(analysis.analysis_dataset.findData(key));analysis.selection_button.click()
    assert analysis.stack.currentIndex()==1 and bench.dock_for(analysis).windowTitle()=="数据分析：原始 · a"
    assert not analysis.analysis_steps[0].isHidden()
    analysis.analysis_steps[0].click()
    assert analysis.stack.currentIndex()==0 and analysis.analysis_dataset.currentData()==key
    analysis.analysis_steps[1].click()
    assert analysis.stack.currentIndex()==1
    assert bench.edit_dataset(key) is None and "请关闭" in bench.messages[-1]
    editing=bench.edit_dataset(second["id"])
    assert editing.flow.currentIndex()==1 and bench.open_analysis(second["id"]) is None
    assert bench.open_analysis(key) is analysis
    view=bench.open_data(key);assert view.tabs.currentIndex()==0
    view.tabs.setCurrentIndex(1);assert bench.dock_for(view).windowTitle()=="变量表：原始 · a"
    assert bench.open_data(key,2) is view
    pd.testing.assert_frame_equal(view.raw_view.model().frame,data)
    analysis.set_analysis_stage(2)
    analysis.method_browser.select("frequency")
    analysis.variables.set_selected([data.columns[1]])
    analysis.add_saved_direction("性别样本量");analysis.add_manual_step()
    analysis.design.setCurrentIndex(analysis.design.findData("independent"))
    analysis.analysis_confirmed.setChecked(True);analysis.compute()
    deadline=time.monotonic()+15
    while analysis.busy and time.monotonic()<deadline:
        QApplication.processEvents();time.sleep(.02)
    assert not analysis.busy and analysis.stack.currentIndex()==3
    bench.rename_dataset(key,"调查甲")
    assert bench.dock_for(analysis).windowTitle()=="数据分析：调查甲"
    assert bench.open_data(key,3) is view and view.run_list.count()==1
    other=bench.open_data(second["id"],3);assert other.run_list.count()==0
    bench.dock_for(analysis).close()
    editor=bench.edit_dataset(key);assert editor.flow.currentIndex()==1
    editor.generate_proposal()
    editor.proposal_table.item(0,2).setText("填写所用时间");editor.preview_dataset();editor.set_dataset_sample("independent");editor.save_dataset()
    assert len(bench.store.datasets())==2 and view.revision_list.count()==2 and view.run_list.count()==1
    assert view.data_view.model().frame.columns[0]=="填写所用时间"
    view.revision_list.setCurrentRow(0);assert view.revision_data.model().frame.columns[0]==data.columns[0]


def test_dataset_export_formats(tmp_path,data):
    from research_agent.workbench import write_dataset_export
    workspace=Workspace();workspace.load(data,"x.csv")
    for ext in ("xlsx","tsv","csv","json"):
        path=tmp_path/f"export.{ext}";write_dataset_export(path,workspace)
        if ext=="xlsx":
            assert pd.ExcelFile(path).sheet_names==["数据表","变量表"]
            result=pd.read_excel(path)
        elif ext=="json":result=pd.read_json(path)
        else:result=pd.read_csv(path,sep="\t" if ext=="tsv" else ",")
        pd.testing.assert_frame_equal(result,data)


def test_inline_edits_and_details_never_open_customization_dialog(window,data):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication,QDialog
    window.accept_data(data,"survey.csv");window.generate_proposal()
    window.proposal_table.item(1,2).setText("受访者性别")
    window.show_judgment(data.columns[1]);assert "原题干" in window.detail_text.toPlainText()
    window.preview_dataset();assert window.flow.currentIndex()==2
    assert "受访者性别" in window._preview["full"]
    assert not any(isinstance(w,QDialog) and w.isVisible() for w in QApplication.topLevelWidgets())
    assert window.proposal_table.horizontalScrollBarPolicy()==Qt.ScrollBarPolicy.ScrollBarAlwaysOn
    pd.testing.assert_frame_equal(window.draft.data,data)


def test_pending_variable_names_block_save_and_locate_correct_rows(window):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QInputDialog

    data = pd.DataFrame({"地区": ["东", "西"] * 6, "X": [1, 2, 3] * 4, "Y": [4, 5] * 6})
    window.accept_data(data,"空间.csv")
    window.generate_proposal()
    table = window.proposal_table
    prompt = table.item(1, 2)
    assert prompt.data(Qt.ItemDataRole.DisplayRole) == "待确认"
    assert not prompt.data(Qt.ItemDataRole.EditRole)
    assert prompt.data(Qt.ItemDataRole.FontRole).bold()
    assert table.cellWidget(1, 3).currentText() == "待确定"
    window.editor_filters.search.setText("地区")
    window.preview_dataset()
    assert list(window._preview["full"]) == list(data)
    window.set_dataset_sample("independent");window.save_dataset()
    assert not window.store.datasets() and window.flow.currentIndex() == 1
    assert "第 2 项「X」" in window.messages[-1] and "第 3 项「Y」" in window.messages[-1]
    assert (table.currentRow(), table.currentColumn()) == (window.variable_row("X"), 2)
    assert not table.isRowHidden(window.variable_row("X"))

    table.item(window.variable_row("X"), 2).setText("横向网格")
    table.item(window.variable_row("Y"), 2).setText("纵向网格")
    window.preview_dataset()
    window.set_dataset_sample("independent");window.save_dataset()
    saved = window.store.load(window.saved_preview_id)[0]
    assert list(saved.data) == ["地区", "横向网格", "纵向网格"]
    assert saved.codebook["横向网格"]["variable_type"] == "review"
    window.return_to_editor()
    table.item(window.variable_row("横向网格"), 2).setText("待确认")
    window.preview_dataset()
    with patch.object(QInputDialog, "getText") as name_dialog:
        window.save_dataset_as()
        name_dialog.assert_not_called()
    assert window.flow.currentIndex() == 1 and len(window.store.datasets()) == 1


def test_inline_custom_queue_then_preview_then_save_is_explicit(window,data):
    window.accept_data(data,"x.csv");window.generate_proposal()
    window.custom_category.setCurrentText("无效样本")
    window.custom_operation.setCurrentIndex(window.custom_operation.findText("低用时标记"))
    window.add_custom_fields([0]);window.custom_value.setText("3");window.queue_custom()
    assert len(window.current_plan().user_actions)==1 and window.draft.data.shape==data.shape
    window.preview_dataset();assert len(window._preview["full"].columns)==4
    window.dataset_name.setText("带低用时标记");window.set_dataset_sample("independent");window.save_dataset()
    assert len(window.store.list())==2 and not window.host.workflow_for("analysis",None)


def test_revisions_share_dataset_and_analysis_uses_current(bench,window,data):
    window.accept_data(data,"x.csv");window.generate_proposal();window.preview_dataset()
    window.dataset_name.setText("调查");window.set_dataset_sample("independent");window.save_dataset();first=window.saved_preview_id
    key=window.dataset_id
    window.return_to_editor()
    window.proposal_table.item(1,2).setText("被访者性别");window.preview_dataset();window.set_dataset_sample("independent");window.save_dataset()
    second=window.saved_preview_id
    assert first!=second and len(bench.store.datasets())==1
    assert bench.store.load(first)[0].data.columns[1]=="性别"
    assert bench.store.current(key)["id"]==second and len(bench.store.revisions(key))==2
    window.use_saved_dataset()
    analysis=bench.workflow_for("analysis",key).panel
    assert analysis.stack.currentIndex()==1 and analysis.active_dataset_info["id"]==second
    assert analysis.workspace.data.columns[1]=="被访者性别"


def test_duplicate_save_and_stale_preview_are_refused(bench,window,data):
    bench.store.save_original(data,"existing.csv");bench.warehouse.refresh()
    window.accept_data(data,"x.csv");window.generate_proposal();window.preview_dataset()
    window.dataset_name.setText("原始 · existing");window.set_dataset_sample("independent");window.save_dataset()
    assert "同名" in window.messages[-1] and len(window.store.datasets())==1
    window.current_plan().rows[data.columns[1]]["name"]="改变后的名字"
    window.dataset_name.setText("版本二");window.set_dataset_sample("independent");window.save_dataset()
    assert "重新预览" in window.messages[-1] and len(window.store.datasets())==1


def test_variable_recycle_keeps_raw_and_restores_generated_columns(window,data):
    from PySide6.QtCore import Qt
    window.accept_data(data,"x.csv");window.generate_proposal();plan=window.current_plan()
    i=next(i for i,a in enumerate(plan.optional) if a.action=="multiselect")
    window.toggle_optional(i,True)
    window.proposal_table.item(window.variable_row(data.columns[2]),0).setCheckState(Qt.CheckState.Checked)
    window.proposal_table.item(window.variable_row(data.columns[2]+"__A"),0).setCheckState(Qt.CheckState.Checked)
    window.recycle_selected_variables()
    window.editor_tabs.setCurrentIndex(3)
    assert window.editor_tabs.bar.tabText(3)=="回收站 (2)"
    item=window.recycle_tree.topLevelItem(0)
    assert item.text(1)=="多选"
    window.recycle_tree.itemClicked.emit(item,0)
    assert item.isExpanded() and item.childCount()==1
    from PySide6.QtWidgets import QTableView
    grid=window.recycle_tree.itemWidget(item.child(0),0).findChild(QTableView)
    assert list(grid.model().frame.columns)==["选项","记录数"]
    window.preview_dataset();assert len(window._preview["full"].columns)==5
    window.set_dataset_sample("independent");window.save_dataset();saved,_=window.store.load(window.saved_preview_id)
    assert "信息渠道" not in saved.data and "信息渠道__A" not in saved.data and "信息渠道__B" in saved.data
    assert saved.codebook["信息渠道__B"]["answer_kind"]=="单选"
    pd.testing.assert_frame_equal(saved.raw,data)
    assert list(saved.recycled)==["信息渠道","信息渠道__A"]
    window.return_to_editor()
    found=next(item for ref,item in window._recycle_items.items() if ref=="信息渠道__A")
    found.setSelected(True)
    window.restore_recycled_button.click()
    assert "信息渠道__A" in window._editor_frame and "信息渠道" not in window._editor_frame


def test_local_model_plans_are_separate_and_model_labels_live(window,data):
    window.accept_data(data,"x.csv");window.generate_proposal();window.proposal_table.item(1,2).setText("人工性别")
    first=save_model(window.host,"deepseek-user-model")
    second=save_model(window.host,"another-model")
    def immediate(fn,done,task_label="任务"):done(fn())
    with patch.object(window,"model_consent",return_value=True),patch.object(window,"execute",side_effect=immediate),patch("research_agent.desktop.model_cleaning",return_value=[CleaningAction("rename",data.columns[1],"模型性别","建议",False)]) as call:
        processing_choice(window.generate_button.menu(),"deepseek-user-model处理").trigger()
        assert window.current_plan().source==f"model:{first.profile_id}"
        assert window.proposal_table.item(1,2).text()=="模型性别"
        processing_choice(window.generate_button.menu(),"another-model处理").trigger()
        assert window.current_plan().source==f"model:{second.profile_id}"
    assert window.plans[f"model:{first.profile_id}"].rows[data.columns[1]]["name"]=="模型性别"
    assert window.plans["local"].rows[data.columns[1]]["name"]=="人工性别"
    assert any(a.value=="人工性别" for a in call.call_args.args[3])
    window.select_plan("local");assert window.proposal_table.item(1,2).text()=="人工性别"
    pd.testing.assert_frame_equal(window.draft.data,data)


def test_pending_model_result_ignores_changed_draft(window,data):
    window.accept_data(data,"first.csv");save_model(window.host,"pending-model")
    pending=[]
    with patch.object(window,"model_consent",return_value=True),patch.object(window,"execute",side_effect=lambda fn,done,task_label:pending.append(done)):
        processing_choice(window.generate_button.menu(),"pending-model处理").trigger()
    window.accept_data(data,"second.csv");pending[0]([CleaningAction("rename",data.columns[1],"stale")])
    assert not window.plans and "旧方案未载入" in window.messages[-1]


def test_restart_preserves_warehouse_but_does_not_auto_activate(window,data):
    from research_agent.desktop import MainWindow
    window.accept_data(data,"x.csv");window.generate_proposal();window.preview_dataset();window.set_dataset_sample("independent");window.save_dataset()
    identifier=window.dataset_id
    restart=MainWindow(home=window.home);restart.confirm_close=lambda _:True
    assert list(restart.panels)==["model","warehouse","method-lessons","guide"] and len(restart.store.datasets())==1
    assert not restart.home_page.isHidden()
    analysis=restart.open_analysis(identifier)
    assert restart.home_page.isHidden()
    assert analysis.workspace.data["所用时间"].tolist()==[2,3,3]
    restart.close()


def test_model_profiles_upgrade_and_keep_credentials_separate(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication
    from research_agent.desktop import MainWindow
    app=QApplication.instance() or QApplication([])
    (tmp_path/"model_settings.json").write_text(json.dumps({"provider":"DeepSeek","protocol":"openai","base_url":"https://api.deepseek.com","model":"saved-model"}),encoding="utf-8")
    w=MainWindow(home=tmp_path,restore=False);w.confirm_close=lambda _:True
    editor=w.new_processing()
    assert processing_choice(editor.generate_button.menu(),"saved-model处理").isEnabled()
    assert not w.model.api_key.text()
    w.model.api_key.setText("legacy-secret")
    other=save_model(w,"saved-model",key="another-secret",label="另一账号")
    assert [(title, w.model.saved_provider(config.profile_id).api_key) for title,config in w.model.available_models()]==[
        ("saved-model","legacy-secret"),("另一账号","another-secret")]
    w.model.profile_choice.setCurrentIndex(w.model.profile_choice.findData("legacy"))
    assert w.model.api_key.text()=="legacy-secret"
    contents=(tmp_path/"model_settings.json").read_text(encoding="utf-8")
    assert len(json.loads(contents)["models"])==2 and "secret" not in contents
    w.close()
    reopened=MainWindow(home=tmp_path,restore=False);reopened.confirm_close=lambda _:True
    assert len(reopened.model.available_models())==2
    assert all(not reopened.model.saved_provider(config.profile_id).api_key for _,config in reopened.model.available_models())
    reopened.model.profile_choice.setCurrentIndex(reopened.model.profile_choice.findData(other.profile_id))
    reopened.model.delete_model_button.click()
    assert [title for title,_ in reopened.model.available_models()]==["saved-model"]
    reopened.close()


def test_missing_code_cleanup_precedes_numeric_conversion():
    data=pd.DataFrame({"值":["10","未答","20"]});w=Workspace();w.load(data,"x.csv")
    plan=PlanDraft.from_suggestions(data,w.codebook,[],"local","本机")
    plan.rows["值"].update(storage="numeric",level="连续",answer_kind="单值")
    plan.user_actions.append(CleaningAction("missing","值","未答","用户自定义"))
    cleaned,_,_=plan.preview(w);assert cleaned["值"].isna().sum()==1


def picker_names(grid):
    return [grid.item(row,1).text() for row in range(grid.rowCount())]


def test_variable_picker_filters_projection_and_keeps_valid_selection(window):
    data=pd.DataFrame({"甲":[2,3,4],"含零":[0,1,2],"含负值":[-2,1,2],"常数":[3,3,3],
                       "用时":["2秒","3秒","4秒"],"城市":["北京","上海","北京"],
                       "渠道（多选）":["A;B","A","B"],"建议（开放题）":["样例一","样例二","样例三"]})
    window.accept_data(data,"filter.csv");window.generate_proposal()
    select=lambda title:window.custom_operation.setCurrentIndex(window.custom_operation.findText(title))
    initial=picker_names(window.custom_fields)
    assert len(initial)==8  # Copy accepts every projected column.
    window.add_custom_fields([initial.index("城市"),initial.index("甲")])
    select("自然对数")
    assert picker_names(window.chosen_fields)==["甲"]
    assert picker_names(window.custom_fields)==["常数","用时"]
    select("Z 标准化")
    assert "常数" not in picker_names(window.custom_fields)
    select("两列比值")
    assert "含零" not in picker_names(window.custom_fields) and "第 2 项为分母" in window.custom_field_status.text()
    window.remove_custom_fields([0]);assert "含零" in picker_names(window.custom_fields)
    window.custom_category.setCurrentText("数据编码");select("自动分类编码")
    assert "城市" in picker_names(window.custom_fields) and not any("渠道" in name or "建议" in name for name in picker_names(window.custom_fields))
    select("多选拆分");assert len(picker_names(window.custom_fields))==1 and "渠道" in picker_names(window.custom_fields)[0]


def test_theme_menu_switches_existing_windows_and_remembers_choice(bench):
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    from research_agent.desktop import MainWindow
    from research_agent.themes import DEFAULT_FONT_SIZE, DEFAULT_THEME, THEMES
    app=QApplication.instance()
    assert DEFAULT_FONT_SIZE == bench.font_size == 15
    assert "font-size:15px" in app.styleSheet().split("QMainWindow", 1)[0]
    editor=bench.new_processing()
    menu=bench.window_manager.theme_actions
    assert [action.text() for action in bench.window_manager.theme_button.menu().actions()] == ["主题", "字体", "图表色"]
    assert not bench.window_manager.theme_button.icon().isNull()
    assert list(menu)==["燕麦","黑白","蓝白","青绿","夏橘","科技蓝","护眼"]
    try:
        for name, theme in THEMES.items():
            menu[name].trigger()
            assert bench.theme_name==name and app.property("research_agent_theme")==name and menu[name].isChecked()
            assert editor.palette().color(QPalette.ColorRole.Window).name()==theme.canvas
        assert json.loads(bench.appearance_path.read_text(encoding="utf-8"))["theme"]=="护眼"
        bench.window_manager.font_actions[17].trigger()
        assert app.property("research_agent_font_size") == 17
        assert "font-size:17px" in app.styleSheet()
        restarted=MainWindow(home=bench.home,restore=False)
        assert restarted.theme_name=="护眼" and restarted.window_manager.theme_actions["护眼"].isChecked()
        assert restarted.font_size == 17 and restarted.window_manager.font_actions[17].isChecked()
        restarted.close()
    finally:
        bench.set_theme(DEFAULT_THEME)
        bench.set_font_size(DEFAULT_FONT_SIZE)


def queue_operation(window,category,operation,names,value="",output="",*,model=""):
    window.custom_category.setCurrentText(category)
    window.custom_operation.setCurrentIndex(window.custom_operation.findText(operation))
    window.remove_custom_fields(list(range(window.chosen_fields.rowCount())))
    for name in names:window.add_custom_fields([picker_names(window.custom_fields).index(name)])
    assert picker_names(window.chosen_fields)==names
    window.custom_value.setText(value);window.custom_output.setText(output)
    if model:processing_choice(window.custom_menu,f"{model}处理").trigger()
    else:window.queue_custom()


def test_create_variables_from_projected_names_then_chain_and_save(window):
    data=pd.DataFrame({"1、评分甲？":[1.,2.,3.],"2、评分乙？":[3.,4.,5.]})
    window.accept_data(data,"scale.csv");window.generate_proposal()
    window.proposal_table.item(0,2).setText("评分甲");window.proposal_table.item(1,2).setText("评分乙")
    queue_operation(window,"生成变量","多列求和",["评分甲","评分乙"],output="总分")
    assert "总分" in picker_names(window.custom_fields)
    queue_operation(window,"生成变量","复制为新变量",["总分"],output="总分副本")
    queue_operation(window,"生成变量","Z 标准化",["总分副本"],output="标准分")
    queue_operation(window,"生成变量","两列差值",["总分","标准分"],output="组合指标")
    assert not window.messages
    window.preview_dataset();result=window._preview["full"]
    assert result["总分"].tolist()==[4.,6.,8.]
    assert result["总分副本"].tolist()==[4.,6.,8.] and result["标准分"].tolist()==[-1.,0.,1.]
    assert result["组合指标"].tolist()==[5.,6.,7.]
    pd.testing.assert_frame_equal(window.draft.data,data);assert len(window.store.list())==1
    window.dataset_name.setText("连续生成变量");window.set_dataset_sample("independent");window.save_dataset()
    restored,_=window.store.load(window.saved_preview_id);pd.testing.assert_frame_equal(restored.data,result)
    # The saved flat action log can be replayed from the original data, including dependencies.
    from research_agent.preprocessing import apply_actions
    replay,_,_=apply_actions(data,restored.log)
    pd.testing.assert_frame_equal(replay,result)


def test_optional_split_fields_can_be_used_after_parent_renamed(window,data):
    window.accept_data(data,"survey.csv");window.generate_proposal();plan=window.current_plan()
    index=next(i for i,a in enumerate(plan.optional) if a.action=="multiselect")
    window.toggle_optional(index,True)
    queue_operation(window,"生成变量","多列求和",["信息渠道__A","信息渠道__B"],output="渠道数量")
    window.proposal_table.item(2,2).setText("信息来源")
    assert "信息来源__A" in picker_names(window.chosen_fields)
    queue_operation(window,"生成变量","两列差值",["信息来源__A","信息来源__B"],output="渠道差值")
    frame,_,_=window.current_plan().preview(window.draft)
    assert frame["渠道数量"].tolist()==[2,1,1] and frame["渠道差值"].tolist()==[0,1,1]
    assert not window.messages


def test_recoding_created_variable_stays_after_its_creation(window,data):
    window.accept_data(data,"survey.csv");window.generate_proposal()
    queue_operation(window,"生成变量","复制为新变量",["性别"],output="性别副本")
    queue_operation(window,"数据编码","按对照表重编码",["性别副本"],'{"男":1,"女":2}',"性别重编码")
    queue_operation(window,"数据清洗","转换数值",["性别重编码"],output="性别编码")
    window.custom_category.setCurrentText("生成变量")
    window.custom_operation.setCurrentIndex(window.custom_operation.findText("多列求和"))
    assert "性别编码" not in picker_names(window.custom_fields)
    frame,book,_=window.current_plan().preview(window.draft)
    assert frame["性别编码"].tolist()==[1,2,2] and frame["性别"].tolist()==frame["性别副本"].tolist()==["男","女","女"]
    assert book["性别编码"]["variable_type"]=="binary"
    assert book["性别编码"]["original"]==data.columns[1]
    assert not window.messages


def test_remove_dependency_and_duplicate_names_do_not_corrupt_plan(window,data):
    window.accept_data(data,"survey.csv");window.generate_proposal()
    queue_operation(window,"生成变量","复制为新变量",["所用时间"],output="新用时")
    queue_operation(window,"生成变量","复制为新变量",["新用时"],output="新用时副本")
    signature=window.current_plan().signature();window.custom_queue.setCurrentRow(0);window.remove_custom()
    assert window.current_plan().signature()==signature and "依赖" in window.messages[-1]
    queue_operation(window,"生成变量","复制为新变量",["新用时"],output="新用时副本")
    assert window.current_plan().signature()==signature and "已存在" in window.messages[-1]
    window.custom_queue.setCurrentRow(1);window.remove_custom();window.custom_queue.setCurrentRow(0);window.remove_custom()
    assert not window.current_plan().user_actions
    assert "新用时" not in picker_names(window.custom_fields)+picker_names(window.chosen_fields)
    pd.testing.assert_frame_equal(window.draft.data,data)


def test_title_operation_creates_new_column_from_generated_variable(window,data):
    window.accept_data(data,"survey.csv");window.generate_proposal()
    queue_operation(window,"生成变量","复制为新变量",["所用时间"],output="新变量")
    queue_operation(window,"标题处理","批量命名模板",["新变量"],output="新用时")
    queue_operation(window,"生成变量","多列求和",["新用时","所用时间"],output="二倍用时")
    frame,_,_=window.current_plan().preview(window.draft)
    assert frame["新用时"].tolist()==frame["新变量"].tolist()==[2,3,3] and frame["二倍用时"].tolist()==[4,6,6]
    assert not window.messages


def test_original_recode_after_derivation_does_not_change_earlier_result(window,data):
    window.accept_data(data,"survey.csv");window.generate_proposal()
    queue_operation(window,"生成变量","复制为新变量",["所用时间"],output="原用时副本")
    queue_operation(window,"数据编码","按对照表重编码",["所用时间"],'{"2":20,"3":30}',"重编码用时")
    frame,_,_=window.current_plan().preview(window.draft)
    assert frame["原用时副本"].tolist()==frame["所用时间"].tolist()==[2,3,3]
    assert frame["重编码用时"].tolist()==[20,30,30]
    assert not window.messages


def test_type_choices_have_icons_and_wheel_keeps_closed_choice(window):
    from PySide6.QtCore import QPoint,QPointF,Qt
    from PySide6.QtGui import QWheelEvent
    data=pd.DataFrame({"代码":["01","02"],"用时":["2秒","3秒"],"次数":[1,2],"日期":pd.date_range("2026-01-01",periods=2),
                       "已提交":[True,False],"开放式题：请描述":["文字;文字","另一段;文字"]})
    window.accept_data(data,"types.xlsx");window.generate_proposal()
    table=window.proposal_table
    assert [table.cellWidget(i,3).currentText() for i in range(len(data.columns))]==["标识","时长（秒）","数值","日期时间","二分类","文本"]
    assert table.columnCount()==5 and table.horizontalHeaderItem(3).text()=="变量类型"
    types=table.cellWidget(0,3)
    icons=[types.itemIcon(i) for i in range(types.count())]
    assert all(not icon.isNull() for icon in icons) and len({icon.cacheKey() for icon in icons})==types.count()
    for box in (types,window.custom_category,window.custom_operation):
        index=box.currentIndex();box.setFocus()
        wheel=QWheelEvent(QPointF(),QPointF(),QPoint(),QPoint(0,-120),Qt.MouseButton.NoButton,
                          Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
        box.wheelEvent(wheel)
        assert box.currentIndex()==index and not wheel.isAccepted()
    window.preview_dataset();assert window._preview["book"]["开放式题：请描述"]["answer_kind"]=="开放题"
    assert window._preview["full"]["代码"].tolist()==["01","02"]


def test_picker_numbers_are_separate_and_moved_variables_set_operand_order(window):
    data=pd.DataFrame({"甲":[2,3],"乙":[7,8]})
    window.accept_data(data,"test.csv");window.generate_proposal()
    assert window.custom_fields.item(0,0).text()=="001" and window.custom_fields.item(0,1).text()=="甲"
    queue_operation(window,"生成变量","两列差值",["乙","甲"],output="差值")
    assert picker_names(window.chosen_fields)==["乙","甲"] and picker_names(window.custom_fields)==["差值"]
    assert window.chosen_fields.item(0,0).text()=="002"
    frame,_,_=window.current_plan().preview(window.draft)
    assert list(frame)==["甲","乙","差值"] and frame["差值"].tolist()==[5,5]
    window.remove_custom_fields([0]);assert picker_names(window.chosen_fields)==["甲"]
    assert picker_names(window.custom_fields)==["乙","差值"]

def test_saved_sample_type_controls_editor_analysis_and_history(bench, window):
    frame=pd.DataFrame({"组别":["甲","乙","甲","乙"],"成绩":[13,16,15,18]})
    window.accept_data(frame,"样本结构.csv")
    window.generate_proposal()
    window.preview_dataset()
    window.save_dataset()
    assert not window.saved_preview_id and "样本类型" in bench.messages[-1]
    window.set_dataset_sample("paired")
    window.save_dataset()
    key=window.dataset_id
    assert bench.store.current(key)["sample_type"]=="paired"
    window.use_saved_dataset()
    analysis=bench.workflow_for("analysis",key).panel
    assert analysis.design.isHidden() and analysis.design.currentData()=="paired"
    assert analysis.method_browser.methods["ml_forest"].isDisabled()
    assert not analysis.method_browser.methods["paired_t"].isDisabled()
    analysis.record_activity("复核记录","已查看")
    data=bench.open_data(key,3)
    assert any(row[2]=="复核记录" for row in data.activity)
    assert any("配对/重复测量" in str(row[3]) for row in data.activity)


def test_double_click_edits_a_filtered_row_and_persists_only_the_processed_data(window, bench):
    from PySide6.QtWidgets import QInputDialog

    frame = pd.DataFrame({"次数": [1, 7, 4], "分组": ["A", "B", "C"]})
    window.accept_data(frame, "单元格演示.csv")
    window.generate_proposal()
    plan = window.current_plan()
    plan.user_actions.append(CleaningAction("filter_range", "次数", "2,7"))
    window.render_proposal()
    window.editor_tabs.setCurrentIndex(1)

    def edit(column, value):
        model = window.editor_data.model()
        index = model.index(0, model.frame.columns.get_loc(column))
        with patch.object(QInputDialog, "getMultiLineText", return_value=(value, True)):
            window.editor_data.doubleClicked.emit(index)

    edit("次数", "无效")
    assert "数值" in bench.messages.pop()
    assert len(window.current_plan().user_actions) == 1
    edit("次数", "5.5")
    assert window._editor_frame["次数"].tolist() == [5.5, 4]
    edit("分组", "")
    assert pd.isna(window._editor_frame["分组"].iloc[0])
    window.custom_queue.setCurrentRow(2)
    window.remove_custom()
    assert window._editor_frame["分组"].tolist() == ["B", "C"]
    window.preview_dataset()
    window.set_dataset_sample("independent")
    window.save_dataset()
    stored, _ = bench.store.load(window.saved_preview_id)
    assert stored.data["次数"].tolist() == [5.5, 4]
    assert stored.raw["次数"].tolist() == [1, 7, 4]
    assert any(action["action"] == "edit_cell" and "第 2 行" in action["reason"] for action in stored.log)


def test_guide_chapters_use_packaged_demo_assets(bench):
    from PySide6.QtWidgets import QTabWidget
    from research_agent.usage_guide import ASSETS, DEMO_FILE, GuideFigure

    guide = bench.panels["guide"].panel
    tabs = guide.findChild(QTabWidget)
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "首页与窗口","模型配置","数据集仓库","数据处理","数据分析","方法演绎","其他说明"
    ]
    for i in range(tabs.count()):
        assert all(not figure.original.isNull() for figure in tabs.widget(i).findChildren(GuideFigure))
        assert tabs.widget(i).findChildren(GuideFigure)
    assert len(pd.read_csv(ASSETS / DEMO_FILE)) == 72


def test_malformed_warehouse_metadata_does_not_hide_valid_datasets(tmp_path):
    store = DatasetStore(tmp_path)
    good = store.save_original(pd.DataFrame({"数值": [1, 2]}), "valid.csv")
    malformed = store.root / ("a" * 32)
    malformed.mkdir()
    (malformed / "dataset.json").write_text("null", encoding="utf-8")
    assert store.datasets() == [good]
    with pytest.raises(ValueError, match="元信息"):
        store.get(malformed.name)
