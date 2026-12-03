import json
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

from research_agent.analysis import AnalysisError, run_analysis
from research_agent.data import demo_data, profile_data, read_table
from research_agent.export import clean_json, load_snapshot, save_run, save_snapshot, spreadsheet_safe
from research_agent.models import AnalysisPlan


def test_hc3_with_singleton_categorical_level_reports_only_estimable_inference():
    random = np.random.default_rng(42)
    n = 66
    x = random.normal(size=n)
    frame = pd.DataFrame({"x": x, "y": 2*x + random.normal(size=n),
                          "month": ["apr"] * 30 + ["aug"] * 35 + ["nov"]})
    plan = AnalysisPlan(kind="regression", outcome="y", predictors=["x"], covariates=["month"],
                        categorical_covariates=["month"], design="independent")
    full = run_analysis(frame, plan)
    removed = run_analysis(frame.iloc[:-1], plan)
    coefficients = full.tables["回归系数"].set_index("变量")
    reference = removed.tables["回归系数"].set_index("变量")
    unavailable = ["HC3标准误", "p", "CI下限", "CI上限"]
    assert np.isfinite(coefficients.loc["month = nov", "系数"])
    assert coefficients.loc["month = nov", unavailable].isna().all()
    np.testing.assert_allclose(coefficients.loc[reference.index, unavailable], reference[unavailable])
    assert sorted(full.tables["回归类别与样本量"]["有效记录数"]) == [1, 30, 35]
    assert full.diagnostics["杠杆值接近 1 的记录数"] == 1


def test_random_forest_advanced_parameters_reach_estimator(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier

    fit = RandomForestClassifier.fit
    trained = []

    def record(model, x, y, **kwargs):
        trained.append(model.get_params())
        return fit(model, x, y, **kwargs)

    monkeypatch.setattr(RandomForestClassifier, "fit", record)
    random = np.random.default_rng(14)
    data = pd.DataFrame({"x": random.normal(size=100), "z": random.normal(size=100)})
    data["y"] = np.where(data.x > 0, "甲", "乙")
    options = {"criterion": "entropy", "feature_rule": "count", "max_features": 1,
               "min_samples_split": 5, "min_samples_leaf": 4, "max_depth": 3,
               "n_estimators": 20, "bootstrap": True, "oob_score": True}
    plan = AnalysisPlan(kind="ml_forest", outcome="y", predictors=["x", "z"], design="independent", options=options)
    restored = AnalysisPlan.model_validate_json(plan.model_dump_json())
    assert restored.options == options
    result = run_analysis(data, restored)
    assert all(trained[0][key] == value for key, value in options.items() if key != "feature_rule")
    assert 0 <= result.metrics["训练集袋外准确率"] <= 1
    with pytest.raises(ValueError, match="有放回"):
        AnalysisPlan(kind="ml_forest", outcome="y", options={"bootstrap": False, "oob_score": True})


def test_advanced_tests_and_missing_policy_use_real_engine():
    frame = pd.DataFrame({"y": [4., 7., 3., 9., 11., 18., 10., 25.], "g": ["a"] * 4 + ["b"] * 4})
    settings = {"kind": "independent_t", "outcome": "y", "group": "g", "design": "independent"}
    plan = AnalysisPlan(**settings, options={"equal_variance": True, "alternative": "less", "missing_rows": "require"})
    expected = stats.ttest_ind(frame.y[:4], frame.y[4:], equal_var=True, alternative="less")
    assert run_analysis(frame, plan).metrics["p"] == pytest.approx(expected.pvalue)
    frame.loc[0, "y"] = np.nan
    with pytest.raises(AnalysisError, match="缺失"):
        run_analysis(frame, plan)


def test_welch_matches_reference():
    df = pd.DataFrame({"y": [1., 4, 3, 7, 5, 12, 7, 9], "g": ["A"]*4+["B"]*4})
    plan = AnalysisPlan(kind="group_comparison", outcome="y", group="g", design="independent")
    result = run_analysis(df, plan)
    expected = stats.ttest_ind(df.y[:4], df.y[4:], equal_var=False)
    assert result.metrics["p"] == pytest.approx(expected.pvalue)
    assert result.metrics["差值CI下限"] == pytest.approx(expected.confidence_interval().low)
    assert result.n_used == 8


def test_multigroup_welch_holm():
    df = demo_data()
    result = run_analysis(df, AnalysisPlan(kind="group_comparison", outcome="指标", group="实验组", design="independent"))
    arrays = [d["指标"].dropna().to_numpy() for _, d in df.groupby("实验组")]
    assert result.metrics["p"] == pytest.approx(anova_oneway(arrays, use_var="unequal").pvalue)
    pairs = result.tables["两两比较"]
    assert len(pairs) == 3
    assert (pairs["Holm校正p"] >= pairs["p"]).all()
    assert result.n_dropped == 3


def test_unknown_design_blocks_inference():
    with pytest.raises(AnalysisError, match="研究设计"):
        run_analysis(demo_data(), AnalysisPlan(kind="group_comparison", outcome="指标", group="实验组"))
    result = run_analysis(demo_data(), AnalysisPlan(outcome="指标"))
    assert "均值CI下限" not in result.tables["描述统计"]


def test_repeated_subjects_are_not_independent():
    df = demo_data()
    df.loc[1, "样本ID"] = df.loc[0, "样本ID"]
    with pytest.raises(AnalysisError, match="多行"):
        run_analysis(df, AnalysisPlan(kind="regression", outcome="指标", predictors=["年龄"], subject="样本ID", design="independent"))


def test_paired_complete_cases_and_direction():
    df = pd.DataFrame({"id": [1, 2, 3, 4, 1, 2, 3, 4, 5], "condition": ["A"]*4+["B"]*5,
                       "y": [1., 2, 4, 8, 2, 4, 5, 10, 12]})
    result = run_analysis(df, AnalysisPlan(kind="group_comparison", outcome="y", group="condition", subject="id", design="paired"))
    reference = stats.ttest_rel([1, 2, 4, 8], [2, 4, 5, 10])
    assert result.metrics["p"] == pytest.approx(reference.pvalue)
    assert result.metrics["均值差"] == -1.5
    assert result.n_used == 8 and result.n_dropped == 1
    assert len(result.plot_data) == 8
    assert result.tables["描述统计"]["n"].tolist() == [4, 4]


def test_duplicate_technical_repeats_block_paired():
    df = pd.DataFrame({"id": [1, 1, 2, 3, 1, 2, 3], "g": ["A"]*4+["B"]*3, "y": [1., 2, 4, 3, 2, 5, 7]})
    with pytest.raises(AnalysisError, match="技术重复"):
        run_analysis(df, AnalysisPlan(kind="group_comparison", outcome="y", group="g", subject="id", design="paired"))


def test_perfect_batch_confounding_blocks_model():
    df = demo_data()
    df["批次"] = df["实验组"]
    with pytest.raises(AnalysisError, match="完全共线性"):
        run_analysis(df, AnalysisPlan(kind="group_comparison", outcome="指标", group="实验组", batch="批次", design="independent"))


def test_adjusted_model_and_omnibus():
    result = run_analysis(demo_data(), AnalysisPlan(kind="group_comparison", outcome="指标", group="实验组", batch="批次", covariates=["年龄"], design="independent"))
    assert 0 <= result.metrics["p"] <= 1
    assert result.metrics["分子自由度"] == 2
    assert len(result.tables["回归系数"]) == 6
    assert "残差" in result.plot_data


def test_regression_matches_independent_matrix_reference():
    import statsmodels.api as sm
    df = demo_data().dropna(subset=["指标", "年龄"])
    result = run_analysis(df, AnalysisPlan(kind="regression", outcome="指标", predictors=["年龄"], design="independent"))
    expected = sm.OLS(df["指标"], sm.add_constant(df[["年龄"]])).fit(cov_type="HC3", use_t=True)
    np.testing.assert_allclose(result.tables["回归系数"]["系数"], expected.params)
    np.testing.assert_allclose(result.tables["回归系数"]["CI下限"], expected.conf_int().iloc[:, 0])


def test_batch_role_cannot_duplicate_predictor():
    with pytest.raises(AnalysisError, match="批次不能"):
        run_analysis(demo_data(), AnalysisPlan(kind="regression", outcome="指标", predictors=["年龄"], batch="年龄", design="independent"))


def test_reserved_plot_column_names_are_safe(tmp_path):
    from research_agent.charts import create_charts
    df = pd.DataFrame({"残差": [1., 3, 6], "拟合值": [3., 6, 9]})
    plan = AnalysisPlan(outcome="残差")
    r = run_analysis(df, plan)
    paths = create_charts(df, plan, r, tmp_path)
    assert (tmp_path/"distribution.png") in paths


def test_pearson_and_missing_only_required_fields():
    df = demo_data()
    df["unrelated"] = np.nan
    p = AnalysisPlan(kind="correlation", outcome="指标", predictors=["响应值"], design="independent")
    result = run_analysis(df, p)
    d = df[["指标", "响应值"]].dropna()
    expected = stats.pearsonr(d["响应值"], d["指标"])
    assert result.n_used == 87
    assert result.metrics["相关系数"] == pytest.approx(expected.statistic)
    assert result.metrics["CI上限"] == pytest.approx(expected.confidence_interval().high)


def test_spearman_seed_reproducibility():
    df = demo_data().head(25)
    p = AnalysisPlan(kind="correlation", outcome="指标", predictors=["响应值"], correlation_method="spearman", design="independent")
    a, b = run_analysis(df, p), run_analysis(df, p)
    assert a.metrics == b.metrics
    assert a.metrics["CI下限"] < a.metrics["CI上限"]


def test_duplicate_rows_need_acknowledgement():
    df = pd.concat([demo_data(), demo_data().iloc[[0]]], ignore_index=True)
    with pytest.raises(AnalysisError, match="重复行"):
        run_analysis(df, AnalysisPlan(outcome="指标"))
    result = run_analysis(df, AnalysisPlan(outcome="指标", duplicates_acknowledged=True))
    assert result.n_input == 91


def test_csv_encodings_and_ambiguous_headers():
    data = "组别;指标\n对照;1\n处理;2\n".encode("gb18030")
    df = read_table(data, "数据.csv")
    assert df.columns.tolist() == ["组别", "指标"]
    assert len(df) == 2
    with pytest.raises(ValueError, match="表头"):
        read_table(b"a,a\n1,2", "bad.csv")


def test_xlsx_sheets_and_duplicate_headers():
    import io
    from research_agent.data import excel_sheets
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        demo_data().head(3).to_excel(writer, sheet_name="实验一", index=False)
        pd.DataFrame([[1, 2]], columns=["a", "a"]).to_excel(writer, sheet_name="重复表头", index=False)
    assert excel_sheets(buf.getvalue()) == ["实验一", "重复表头"]
    assert len(read_table(buf.getvalue(), "a.xlsx", "实验一")) == 3
    with pytest.raises(ValueError, match="表头"):
        read_table(buf.getvalue(), "a.xlsx", "重复表头")


def test_delimited_text_import_options():
    from research_agent.data import read_dataset

    data = "组别\t指标\n对照\t1\n处理\t2\n".encode("utf-16")
    for name in ("中文.txt", "中文.TSV", "中文.tab"):
        frame, _ = read_dataset(data, name)
        assert frame.to_dict("list") == {"组别": ["对照", "处理"], "指标": [1, 2]}
    frame, _ = read_dataset(b'\"group A\"  1\nB     2\n', "data.txt", separator=r"\s+", has_header=False)
    assert frame.to_dict("list") == {"变量 1": ["group A", "B"], "变量 2": [1, 2]}
    frame, _ = read_dataset(b'notes\nhello, world\nsecond note\n', "notes.txt", separator="\x1f")
    assert frame["notes"].tolist() == ["hello, world", "second note"]
    with pytest.raises(ValueError, match="表头"):
        read_dataset(b"A\t A\n1\t2\n", "duplicate.txt")


@pytest.mark.parametrize("suffix,writer", [(".dta", "write_dta"), (".xpt", "write_xport")])
def test_statistical_import_reads_numeric_data(tmp_path, suffix, writer):
    import pyreadstat
    from research_agent.data import read_dataset

    file = tmp_path / f"values{suffix}"
    getattr(pyreadstat, writer)(pd.DataFrame({"score": [10., 13.]}), file, column_labels={"score": "得分"})
    frame, labels = read_dataset(file.read_bytes(), file.name)
    assert frame["score"].tolist() == [10., 13.]
    assert labels["score"]["label"] == "得分"


def test_nonfinite_values_and_profile():
    df = pd.DataFrame({"y": [1., 2., np.inf, 4.]})
    r = run_analysis(df, AnalysisPlan(outcome="y"))
    assert r.n_dropped == 1
    assert profile_data(df)["fields"][0]["非有限值"] == 1
    assert clean_json({"p": float("nan")}) == {"p": None}


def test_snapshot_preserves_floats_and_text_ids(tmp_path):
    df = pd.DataFrame({"ID": ["001", "NA", "03"], "x": [0.12345678901234567, 1e-20, np.nan]})
    path = tmp_path/"snapshot.json"
    save_snapshot(df, path)
    pd.testing.assert_frame_equal(load_snapshot(path), df)


def test_formula_cells_escaped():
    safe = spreadsheet_safe(pd.DataFrame({"name": ["=1+1", " +cmd", "普通文本"]}))
    assert safe.iloc[0, 0] == "'=1+1"
    assert safe.iloc[1, 0].startswith("'")


def test_bundle_runs_without_api_and_report_is_escaped(tmp_path):
    df = demo_data()
    p = AnalysisPlan(kind="group_comparison", outcome="指标", group="实验组", design="independent",
                     question="<script>alert(1)</script>", unit="ng/mL")
    result = run_analysis(df, p)
    directory = save_run(df, p, result, "demo.csv", output_root=tmp_path)
    with zipfile.ZipFile(directory/"analysis_bundle.zip") as z:
        assert "reproduce.py" in z.namelist()
        assert "input_snapshot.json" in z.namelist()
        assert "charts/distribution.svg" in z.namelist()
        assert not any(".env" in n for n in z.namelist())
    report = (directory/"report.html").read_text(encoding="utf-8")
    assert "<script>" not in report
    completed = subprocess.run([sys.executable, str(directory/"reproduce.py")], cwd=directory, capture_output=True, timeout=90)
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    original = json.loads((directory/"results.json").read_text(encoding="utf-8"))
    reproduced = json.loads((directory/"reproduced/results.json").read_text(encoding="utf-8"))
    assert original == reproduced
