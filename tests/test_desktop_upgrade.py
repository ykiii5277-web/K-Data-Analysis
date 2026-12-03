import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from research_agent.analysis import run_analysis, AnalysisError
from research_agent.models import AnalysisPlan
from research_agent.preprocessing import suggest_cleaning, apply_actions, CleaningAction, parse_duration
from research_agent.workspace import Workspace
from research_agent.discovery import explore, local_options, CleaningSuggestions
from research_agent.providers import ProviderConfig, structured_call


def test_survey_cleaning_and_original_dictionary():
    df = pd.DataFrame({"所用时间": ["488秒", "2分3秒", "00:30"], "1、您的性别是？": ["男", "女", "男"], "2、您的年龄是？": ["19-24岁", "14-18岁", "19-24岁"]})
    clean, book, log = apply_actions(df, suggest_cleaning(df))
    assert clean["所用时间"].tolist() == [488., 123., 30.]
    assert "性别" in clean and "年龄段" in clean
    assert clean["年龄段"].tolist() == df.iloc[:, 2].tolist()
    assert book["性别"]["original"] == "1、您的性别是？"
    assert book["所用时间"]["unit"] == "秒"
    assert df["所用时间"].dtype.kind not in "fi"


def test_duration_mixed_units_and_strict_errors():
    assert parse_duration(pd.Series(["1小时2分3秒", "1:02:03", "2min", "abc"])).iloc[:3].tolist() == [3723, 3723, 120]
    with pytest.raises(ValueError, match="无法解析"):
        apply_actions(pd.DataFrame({"t": ["2秒", "未知"]}), [CleaningAction("duration", "t")])


def test_numeric_identifier_and_range_not_auto_coerced():
    df = pd.DataFrame({"编号": ["001", "002"], "年龄": ["19-24岁", "25-30岁"], "收入": ["1001-3000元", "3001-5000元"]})
    actions = suggest_cleaning(df)
    assert not any(a.action == "numeric" for a in actions)


def test_atomic_conflicting_renames():
    df = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="重名"):
        apply_actions(df, [CleaningAction("rename", "a", "b")])
    assert list(df.columns) == ["a", "b"]


def test_bulk_missing_recode_and_multiselect():
    df = pd.DataFrame({"sex": ["男", "女", "未答"], "device": ["手机；电脑", "手机", None]})
    cleaned, _, _ = apply_actions(df, [CleaningAction("missing", "sex", "未答"), CleaningAction("recode", "sex", '{"男":1,"女":2}'), CleaningAction("multiselect", "device", "[;；]")])
    assert cleaned["sex"].iloc[:2].tolist() == [1, 2]
    assert pd.isna(cleaned["sex"].iloc[2])
    assert cleaned["device__电脑"].iloc[:2].tolist() == [1, 0]
    assert pd.isna(cleaned["device__手机"].iloc[2])


def test_reverse_scoring_checks_bounds():
    df = pd.DataFrame({"x": [1., 3, 5]})
    clean, _, _ = apply_actions(df, [CleaningAction("reverse", "x", "1,5")])
    assert clean.x.tolist() == [5, 3, 1]
    with pytest.raises(ValueError, match="上下界"):
        apply_actions(df, [CleaningAction("reverse", "x", "1,4")])


def test_numeric_missing_codes_and_recode_normalize_integral_floats():
    df = pd.DataFrame({"x": [1., 999., np.nan]})
    clean, _, _ = apply_actions(df, [CleaningAction("missing", "x", "999"), CleaningAction("recode", "x", '{"1":5}')])
    assert clean.x.iloc[0] == 5
    assert clean.x.isna().sum() == 2


def test_document_restart_persistence(tmp_path):
    w = Workspace()
    w.load(pd.DataFrame({"所用时间": ["1秒", "2秒"]}), "survey.csv")
    w.apply(suggest_cleaning(w.data))
    w.confirmed = True
    w.save(tmp_path)
    restored = Workspace.restore(tmp_path)
    pd.testing.assert_frame_equal(restored.data, w.data)
    pd.testing.assert_frame_equal(restored.raw, w.raw)
    assert restored.confirmed and restored.log == w.log
    assert "api_key" not in (tmp_path/"document.json").read_text(encoding="utf-8")


def test_macro_exploration_does_not_test_hypotheses():
    df = pd.DataFrame({"性别": ["男", "女"]*10, "时长": np.arange(20.)})
    summary = explore(df)
    assert len(summary["questions"]) >= 1
    assert "显著性" in summary["note"]
    assert "p" not in summary["numeric"].columns
    options = local_options(df, "比较不同性别的时长差异")
    assert len(options.options) == 3
    assert all(o.advantages and o.limitations and o.requirements for o in options.options)


def test_exploration_detects_inconsistent_duplicate_calendar_codes():
    frame = pd.DataFrame({"month": ["jan", "feb", "mar"] * 10, "month_code": [1, 2, 2] * 10,
                          "amount": np.arange(30.)})
    summary = explore(frame)
    fact = summary["evidence"][0]
    assert fact["fields"] == ["month", "month_code"]
    assert "1 个编码对应多个原始类别" in fact["text"]
    assert not any(item["kind"] == "groups" and "month_code" in item["fields"] for item in summary["evidence"])


def test_exploration_charts_use_valid_records_and_group_derived_columns():
    from research_agent.variable_info import infer_dictionary

    frame = pd.DataFrame({
        "消费金额": np.arange(24, dtype=float),
        "金额标准化": np.arange(24, dtype=float) / 10,
        "月度支出": np.arange(24, dtype=float) * 10,
        "支付渠道（多选）": ["手机┋电脑"] * 20 + [None]*4,
        "渠道__手机": [1.0]*20 + [None]*4,
        "渠道__电脑": [1.0]*20 + [None]*4,
    })
    book = infer_dictionary(frame)
    book["金额标准化"]["processing_code"] = {"operation": "standardize", "sources": ["消费金额"]}
    for column in ("渠道__手机", "渠道__电脑"):
        book[column]["generation"] = {"source": "支付渠道（多选）"}
    result = explore(frame, book)
    assert result["counts"] == (24, 6, 12, 0)
    missing = [fact for fact in result["evidence"] if fact["kind"] == "missing"]
    assert len(missing) == 1 and "相关的 3 列" in missing[0]["text"]
    correlations = [fact["fields"] for fact in result["evidence"] if fact["kind"] == "association"]
    assert correlations and not any(set(pair)=={"消费金额","金额标准化"} for pair in correlations)
    hist = next(chart for chart in result["charts"]["distribution"] if chart.title=="消费金额 · 直方图")
    assert len(hist.x)==len(hist.y)+1 and sum(hist.y)==24
    assert result["charts"]["quality"][0].kind=="bar"
    assert result["charts"]["relationships"][0].kind=="scatter"
    older=frame.rename(columns={"金额标准化":"消费金额_Z 标准化"})
    book["消费金额_Z 标准化"]={**book.pop("金额标准化"),"processing_code":{},"original":"消费金额"}
    previous=explore(older,book)
    assert not any(set(fact["fields"])=={"消费金额","消费金额_Z 标准化"}
                   for fact in previous["evidence"] if fact["kind"]=="association")


def test_chi_square_reference():
    df = pd.DataFrame({"sex": ["A"]*15+["B"]*15, "choice": ["Y"]*10+["N"]*5+["Y"]*6+["N"]*9})
    r = run_analysis(df, AnalysisPlan(kind="crosstab", outcome="choice", group="sex", design="independent", duplicates_acknowledged=True))
    ref = stats.chi2_contingency(pd.crosstab(df.sex, df.choice), correction=False)
    assert r.metrics["p"] == pytest.approx(ref.pvalue)
    assert "Fisher双侧p" in r.metrics


def test_nonparametric_reference():
    df = pd.DataFrame({"g": ["A"]*5+["B"]*5, "y": [1., 3, 4, 5, 7, 3, 7, 9, 11, 15]})
    r = run_analysis(df, AnalysisPlan(kind="nonparametric", outcome="y", group="g", design="independent"))
    assert r.metrics["p"] == pytest.approx(stats.mannwhitneyu(df.y[:5], df.y[5:]).pvalue)


def test_pair_wilcoxon_and_friedman_reference():
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"id": np.tile(np.arange(12), 3), "cond": np.repeat(["A", "B", "C"], 12), "y": rng.normal(size=36)})
    r = run_analysis(df, AnalysisPlan(kind="friedman", outcome="y", group="cond", subject="id", design="paired"))
    assert r.metrics["p"] == pytest.approx(stats.friedmanchisquare(*[df.y.iloc[i*12:(i+1)*12] for i in range(3)]).pvalue)
    r = run_analysis(df.head(24), AnalysisPlan(kind="wilcoxon", outcome="y", group="cond", subject="id", design="paired"))
    assert r.metrics["p"] == pytest.approx(stats.wilcoxon(df.y[:12], df.y[12:24]).pvalue)


def test_reliability_formula_and_scale_guard():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=50)
    df = pd.DataFrame({c: latent+rng.normal(0,.5,50) for c in ["a", "b", "c"]})
    p = AnalysisPlan(kind="reliability", outcome="a", variables=list(df.columns))
    with pytest.raises(AnalysisError, match="同一构念"):
        run_analysis(df, p)
    p.scale_confirmed = True
    r = run_analysis(df, p)
    reference = 3/2*(1-df.var().sum()/df.sum(axis=1).var())
    assert r.metrics["Cronbach α"] == pytest.approx(reference)


@pytest.mark.parametrize("kind", ["pca", "factor_analysis"])
def test_dimension_reduction_loadings(kind):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    r = run_analysis(df, AnalysisPlan(kind=kind, outcome="a", variables=list(df.columns), n_components=2))
    assert r.tables["载荷矩阵"].shape == (4, 3)
    assert 0 <= r.diagnostics["KMO"] <= 1


def test_logistic_matches_reference():
    import statsmodels.api as sm
    rng = np.random.default_rng(12)
    x = rng.normal(size=200)
    y = rng.binomial(1, 1/(1+np.exp(-(.2+.7*x))))
    df = pd.DataFrame({"x": x, "y": y})
    r = run_analysis(df, AnalysisPlan(kind="logistic", outcome="y", predictors=["x"], positive_class="1", design="independent"))
    ref = sm.Logit(y, sm.add_constant(x)).fit(disp=False)
    np.testing.assert_allclose(r.tables["Logistic系数"]["OR"], np.exp(ref.params))


@pytest.mark.parametrize("protocol", ["anthropic", "gemini"])
def test_native_provider_payloads_and_validation(protocol):
    config = ProviderConfig("test", protocol, "https://example.test/v1", "model-x", "secret-test")
    result_obj = {"actions": []}
    payload = {"content": [{"type": "tool_use", "name": "submit_plan", "input": result_obj}]} if protocol == "anthropic" else {"candidates": [{"content": {"parts": [{"text": json.dumps(result_obj)}]}}]}
    with patch("research_agent.providers.requests.post") as post:
        post.return_value.json.return_value = payload
        result = structured_call(config, "test", {"schema": []}, CleaningSuggestions)
        assert result.actions == []
        call = post.call_args.kwargs
        assert "secret-test" not in json.dumps(call["json"])
        assert call["timeout"] == 90
        assert not call["allow_redirects"]


def test_openai_compatible_tool_protocol():
    msg = SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(name="submit_plan", arguments='{"actions":[]}'))])
    with patch("research_agent.providers.OpenAI") as client:
        client.return_value.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        assert structured_call(ProviderConfig(api_key="test"), "x", {}, CleaningSuggestions).actions == []


def test_connection_error_uses_direct_route_when_local_proxy_fails(monkeypatch):
    from openai import APIConnectionError

    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[], content='{"actions":[]}'))])
    with patch("research_agent.providers.OpenAI") as client, \
         patch("research_agent.providers.DefaultHttpxClient") as direct, \
         patch("research_agent.providers.getproxies", return_value={"https": "http://127.0.0.1:7990"}):
        call = client.return_value.chat.completions.create
        call.side_effect = [APIConnectionError(request=SimpleNamespace()), response]
        assert structured_call(ProviderConfig(api_key="test"), "x", {}, CleaningSuggestions).actions == []
        assert call.call_count == 2
        assert direct.call_args_list == [
            ((), {"trust_env": True, "follow_redirects": False}),
            ((), {"trust_env": False, "follow_redirects": False}),
        ]
        assert client.call_args.kwargs["http_client"] is direct.return_value


def test_model_connection_accepts_http_only_on_loopback():
    from research_agent.providers import validate_endpoint
    assert validate_endpoint("http://localhost:11434/v1")
    assert validate_endpoint("http://[::1]:11434/v1")
    assert not validate_endpoint("https://example.test/v1")
    for address in ("http://example.test", "http://localhost.example.test", "https://user@example.test", "https://example.test?v=1"):
        with pytest.raises(ValueError):
            validate_endpoint(address)


def test_workspace_keeps_nullable_ids_and_category_order(tmp_path):
    from research_agent.workspace import Workspace
    frame = pd.DataFrame({
        "编号": pd.Series([2**62 + 17, None], dtype="Int64"),
        "等级": pd.Categorical(["中", "低"], categories=["低", "中", "高"], ordered=True),
        "时点": pd.Series(["2026-01-01 08:00", None], dtype="datetime64[ns]").dt.tz_localize("Asia/Shanghai"),
    })
    workspace = Workspace()
    workspace.load(frame, "snapshot")
    workspace.save(tmp_path)
    restored = Workspace.restore(tmp_path)
    pd.testing.assert_frame_equal(restored.raw, frame)

