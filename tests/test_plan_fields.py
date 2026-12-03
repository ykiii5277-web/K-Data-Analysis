"""Regression coverage for model references to real questionnaire columns."""
from unittest.mock import patch

import pandas as pd
import pytest

from research_agent.discovery import (PlanOption, PlanOptions, FieldBindingError,
                                      bind_plan_fields, model_options, plan_field_catalog)
from research_agent.providers import ProviderConfig


def options(**changes):
    values = dict(title="描述分布", kind="descriptive", outcome="所用时间", group=None,
                  batch=None, predictors=[], variables=[], covariates=[], correlation_method="pearson",
                  purpose="描述", advantages="直观", limitations="不作推断", requirements="核实单位")
    values.update(changes)
    return PlanOptions(options=[PlanOption(**values), PlanOption(**{**values, "title": "分布诊断"})], questions=[])


@pytest.mark.parametrize("empty", ["", " ", "None", "null", "无", "（不选择）"])
def test_unused_fields_are_optional_not_nonexistent(empty):
    df = pd.DataFrame({"所用时间": [80., 90.]})
    draft = options(group=empty, batch=empty, predictors=[empty], variables=[empty], covariates=[empty])
    result = bind_plan_fields(df, draft)
    for option in result.options:
        assert option.group is None and option.batch is None
        assert option.predictors == option.variables == option.covariates == []
    assert draft.options[0].group == empty  # The model response is not mutated.


def test_actual_column_named_none_is_preserved():
    df = pd.DataFrame({"所用时间": [80., 90.], "无": ["a", "b"]})
    result = bind_plan_fields(df, options(group="无", variables=["无"]))
    assert result.options[0].group == "无"
    assert result.options[0].variables == ["无"]


def test_ids_preserve_long_questionnaire_names_and_all_roles():
    names = ["所用时间", "1、您的性别是？", "2、您的年龄是？", "很长的问卷题干\n（选项与说明）？"]
    df = pd.DataFrame([[1., "a", 20., 3.]], columns=names)
    ids = [f["id"] for f in plan_field_catalog(df)["fields"]]
    result = bind_plan_fields(df, options(outcome=ids[0], group=ids[1], batch=ids[1],
                                        predictors=[ids[2]], covariates=[ids[2]], variables=[ids[3], ids[3]]))
    option = result.options[0]
    assert option.outcome == names[0] and option.group == option.batch == names[1]
    assert option.predictors == option.covariates == [names[2]]
    assert option.variables == [names[3]]


def test_catalog_ids_do_not_collide_with_existing_columns():
    df = pd.DataFrame({"所用时间": [1.], "__field_001__": [2.]})
    fields = plan_field_catalog(df)["fields"]
    assert all(field["id"] not in df for field in fields)
    result = bind_plan_fields(df, options(outcome=fields[1]["id"]))
    assert result.options[0].outcome == "__field_001__"


def test_known_original_names_and_unique_presentation_differences():
    df = pd.DataFrame({"所用时间": [1.], "性别": ["a"], "Q1（分数）": [3.]})
    result = bind_plan_fields(df, options(group="1、您的性别是？", predictors=[" q1(分数) "]),
                              {"性别": {"original": "1、您的性别是？"}})
    assert result.options[0].group == "性别"
    assert result.options[0].predictors == ["Q1（分数）"]


def test_ambiguous_normalization_and_semantic_guesses_are_rejected():
    df = pd.DataFrame({"所用时间": [1.], "Q1（分数）": [1.], "Q1(分数)": [2.]})
    with pytest.raises(FieldBindingError, match="名称对应多个字段"):
        bind_plan_fields(df, options(predictors=["q1(分数)"]))
    with pytest.raises(FieldBindingError, match="游戏时长"):
        bind_plan_fields(df, options(outcome="游戏时长"))


def test_missing_fields_are_reported_with_option_and_role():
    df = pd.DataFrame({"所用时间": [1., 2.]})
    with pytest.raises(FieldBindingError) as error:
        bind_plan_fields(df, options(outcome="满意度总分", covariates=["不存在的年龄"]))
    message = str(error.value)
    assert "方案 1" in message and "结果/主要变量" in message and "协变量" in message
    assert "满意度总分" in message and "不存在的年龄" in message
    assert "数据未改变" in message and "先创建" in message


def test_model_corrects_once_and_sends_no_raw_observations():
    df = pd.DataFrame({"所用时间": ["private-cell-value", "another-private-value"]})
    field_id = plan_field_catalog(df)["fields"][0]["id"]
    with patch("research_agent.discovery.structured_call", side_effect=[options(outcome="虚构总分"), options(outcome=field_id)]) as call:
        result = model_options(df, "描述用时", "独立受访者", ProviderConfig())
    assert call.call_count == 2
    assert result.options[0].outcome == "所用时间"
    assert call.call_args_list[1].args[2]["invalid_references"][0]["value"] == "虚构总分"
    assert "private-cell-value" not in str(call.call_args_list)
    assert "another-private-value" not in str(call.call_args_list)


def test_model_stops_after_one_failed_correction():
    df = pd.DataFrame({"所用时间": [1., 2.]})
    with patch("research_agent.discovery.structured_call", return_value=options(outcome="虚构总分")) as call:
        with pytest.raises(FieldBindingError, match="虚构总分"):
            model_options(df, "描述用时", "", ProviderConfig())
    assert call.call_count == 2


def test_compatible_empty_response_needs_no_second_request():
    df = pd.DataFrame({"所用时间": [1., 2.]})
    with patch("research_agent.discovery.structured_call", return_value=options(group="", batch="null")) as call:
        result = model_options(df, "描述用时", "", ProviderConfig())
    assert call.call_count == 1
    assert result.options[0].group is None


def test_model_retries_when_a_coded_category_is_used_as_a_measurement():
    from research_agent.variable_info import infer_dictionary

    frame=pd.DataFrame({"所用时间":[5.,7.,12.,16.],"组别":[1,2,3,1]})
    book=infer_dictionary(frame)
    with patch("research_agent.discovery.structured_call",
               side_effect=[options(outcome="组别"), options(outcome="所用时间",group="组别")]) as call:
        result=model_options(frame,"比较用时","",ProviderConfig(),book)
    assert result.options[0].group=="组别"
    schema=call.call_args_list[0].args[2]["schema"]["fields"]
    assert schema[1]["variable_type"]=="定类"
    assert "为定类" in call.call_args_list[1].args[2]["invalid_references"][0]["reason"]
