import numpy as np
import pandas as pd
import pytest
from scipy import stats
from research_agent.analysis import run_analysis, AnalysisError
from research_agent.catalog import CATEGORIES,METHODS
from research_agent.models import AnalysisPlan
from research_agent.special_catalog import SPECIAL

from research_agent.smoke_data import method_fixture as fixture

@pytest.mark.parametrize("kind",list(METHODS))
def test_every_catalog_entry_computes(kind):
    from research_agent.variable_info import infer_dictionary
    d,p=fixture(kind)
    book=infer_dictionary(d)
    if kind in SPECIAL:
        from research_agent.special_lessons import make_special_lesson
        book=make_special_lesson(kind).book
    if kind=="viz_wordcloud":
        book[p.outcome].update(level="文本",answer_kind="开放题")
    if kind=="rwg":
        for c in p.variables:
            book[c].update(level="定序",answer_kind="单选")
    r=run_analysis(d,p,codebook=book)
    assert r.method and (r.n_used>=3 or kind in SPECIAL and not SPECIAL[kind].fields)
    assert r.tables or r.metrics

@pytest.mark.parametrize("kind",[k for k in METHODS if k.startswith("viz_")])
def test_visualizations_export_three_formats(kind,tmp_path):
    from research_agent.charts import create_charts
    d,p=fixture(kind);r=run_analysis(d,p);files=create_charts(d,p,r,tmp_path/kind)
    assert {file.suffix for file in files}=={".png",".svg",".pdf"}
    assert all(file.stat().st_size>100 for file in files)

def test_catalog_has_all_categories_and_no_empty_or_duplicate_entries():
    assert len(CATEGORIES)==15 and len(METHODS)==180
    assert all(any(m.category==c for m in METHODS.values()) for c in CATEGORIES)

def test_levene_matches_scipy_and_ml_split_is_disjoint():
    d,p=fixture("levene");r=run_analysis(d,p)
    assert r.metrics["p"]==pytest.approx(stats.levene(*[a.y for _,a in d.groupby("g")],center="median").pvalue)
    d,p=fixture("ml_forest");r=run_analysis(d,p);table=r.tables["样本划分"]
    train=set(table.loc[table["用途"]=="训练","原行索引"]);test=set(table.loc[table["用途"]=="测试","原行索引"])
    assert not train&test and len(train|test)==len(d)
    assert set(r.tables["测试集预测"]["原行索引"])==test

def test_regression_task_and_ahp_consistency():
    d,p=fixture("ml_tree");p.task="regression";p.outcome="y"
    assert "测试RMSE" in run_analysis(d,p).metrics
    d,p=fixture("ahp");r=run_analysis(d,p)
    np.testing.assert_allclose(r.tables["权重"]["权重"],[1/6,2/6,3/6])
    assert r.metrics["一致性比率CR"]<1e-10

def test_topsis_directions_and_nonfinite_guard():
    d=pd.DataFrame({"benefit":[1.,2.,3.],"cost":[3.,2.,1.]})
    p=AnalysisPlan(kind="topsis",outcome="benefit",variables=list(d),cost_variables=["cost"],duplicates_acknowledged=True)
    scores=run_analysis(d,p).tables["评价得分"]["得分"]
    assert scores.iloc[2]>scores.iloc[1]>scores.iloc[0]
    p.weights=[1.]
    with pytest.raises(AnalysisError,match="权重"):run_analysis(d,p)

def test_ui_categories_search_and_parameters(tmp_path,monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    from PySide6.QtWidgets import QApplication
    from research_agent.desktop import MainWindow
    app=QApplication.instance() or QApplication([]);bench=MainWindow(home=tmp_path,restore=False);bench.confirm_close=lambda _:True
    from research_agent.data import demo_data
    dataset=bench.store.save_original(demo_data(),"synthetic-test.csv",sample_type="independent")
    window=bench.open_analysis(dataset["id"])
    browser = window.method_browser
    assert len(browser.categories) == len(CATEGORIES) and window.manual_form.isHidden()
    for category in CATEGORIES:
        assert browser.categories[category].childCount() == sum(m.category == category for m in METHODS.values())
    browser.search.setText("forest")
    assert [key for key, node in browser.methods.items() if not node.isHidden()] == ["viz_forest", "ml_forest"]
    assert window.manual_form.isHidden()
    browser.select("ml_forest")
    assert window.manual_method == "ml_forest"
    window.analysis_confirmed.setChecked(True);window.test_fraction.setValue(.3)
    assert not window.analysis_confirmed.isChecked()
    browser.search.clear()
    browser.select("pls")
    assert window.parameters_form.isRowVisible(window.components)
    assert window.alpha.value() == .05
    assert not window.parameters_form.isRowVisible(window.alpha)
    browser.select("kaplan_meier")
    assert not window.form.isRowVisible(window.predictors)
    assert window.form.isRowVisible(window.time_column) and window.form.isRowVisible(window.event_column)
    assert "必选" in window.form.labelForField(window.time_column).text()
    browser.select("poisson")
    assert window.parameters_form.isRowVisible(window.alpha)
    assert not window.parameters_form.isRowVisible(window.positive)
    browser.select("adf")
    assert not any(window.parameters_form.isRowVisible(widget) for widget in
                   (window.season, window.arima_order, window.forecast_steps))
    assert "选填" in window.form.labelForField(window.time_column).text()
    bench.close()

def test_mediation_rejects_collinear_mediator():
    d,p=fixture("mediation");d["z"]=d["x"]
    with pytest.raises(AnalysisError,match="共线性"):run_analysis(d,p)

def test_kappa_rejects_constant_ratings():
    d,p=fixture("kappa");d["binary"]=0;d["b1"]=0
    with pytest.raises(AnalysisError,match="两个类别"):run_analysis(d,p)


def test_fisher_uses_exact_p_as_primary_result():
    frame = pd.DataFrame({"row": [0] * 6 + [1] * 8, "column": [0] * 5 + [1] + [0] * 2 + [1] * 6})
    plan = AnalysisPlan(kind="fisher", outcome="column", group="row", design="independent",
                        duplicates_acknowledged=True)
    result = run_analysis(frame, plan)
    assert result.method == "Fisher 双侧精确检验"
    assert result.metrics["p"] == pytest.approx(stats.fisher_exact([[5, 1], [2, 6]]).pvalue)


def test_descriptive_selected_columns_respect_alpha_and_design():
    frame = pd.DataFrame({"x": [1., 2., 3., 5., 8.], "y": [2., 5., 3., 1., 4.]})
    plan = AnalysisPlan(outcome="x", variables=["x", "y"], design="independent", alpha=.1)
    result = run_analysis(frame, plan).tables["描述统计"]
    assert result["变量"].tolist() == ["x", "y"]
    expected = stats.t.interval(.9, len(frame) - 1, loc=frame.x.mean(), scale=stats.sem(frame.x))
    np.testing.assert_allclose(result.loc[0, ["均值CI下限", "均值CI上限"]].to_numpy(float), expected)
    unconfirmed = run_analysis(frame, plan.model_copy(update={"design": "unknown"}))
    assert "均值CI下限" not in unconfirmed.tables["描述统计"]
