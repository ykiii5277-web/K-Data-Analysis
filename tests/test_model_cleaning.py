from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from research_agent.discovery import (CleaningSuggestion, CleaningSuggestions, CleaningFieldBindingError,
    bind_cleaning_fields, model_cleaning, plan_field_catalog)
from research_agent.preprocessing import CleaningAction, suggest_cleaning
from research_agent.providers import ProviderConfig


def suggestions(column, value="性别", action="rename"):
    return CleaningSuggestions(actions=[CleaningSuggestion(action=action, column=column, value=value, reason="简化题干")])


def test_long_headers_bind_ids_without_changing_rename_target_or_data():
    df = pd.DataFrame({"1、您的性别是？": ["男", "女"], "2、很长的问卷题干\n（请根据您的经历选择）？": ["a", "b"]})
    original = df.copy(deep=True)
    field_id = plan_field_catalog(df)["fields"][1]["id"]
    actions = bind_cleaning_fields(df, suggestions(field_id, "经历"))
    assert actions[0].column == df.columns[1]
    assert actions[0].value == "经历" and not actions[0].selected
    pd.testing.assert_frame_equal(df, original)


def test_pending_short_name_can_reference_original_column():
    df = pd.DataFrame({"1、您的性别是？": ["男", "女"]})
    with patch("research_agent.discovery.structured_call", return_value=suggestions("性别", "受访者性别")) as call:
        actions = model_cleaning(df, ProviderConfig())
    assert call.call_count == 1
    assert actions[0].column == "1、您的性别是？"
    assert call.call_args.args[2]["schema"]["fields"][0]["proposed_names"] == ["性别"]


def test_user_edited_pending_name_and_known_original_are_resolved():
    df = pd.DataFrame({"性别": ["男", "女"]})
    book = {"性别": {"original": "1、您的性别是？"}}
    actions = bind_cleaning_fields(df, suggestions("1、您的性别是？"), book)
    assert actions[0].column == "性别"
    pending = [CleaningAction("rename", "性别", "人口学性别", selected=False)]
    actions = bind_cleaning_fields(df, suggestions("人口学性别"), pending_actions=pending)
    assert actions[0].column == "性别"


def test_ambiguous_pending_names_are_not_guessed():
    df = pd.DataFrame({"a": [1.], "b": [2.]})
    pending = [CleaningAction("rename", c, "分数") for c in df]
    with pytest.raises(CleaningFieldBindingError, match="名称对应多个字段"):
        bind_cleaning_fields(df, suggestions("分数"), pending_actions=pending)


def test_cleaning_retries_one_invalid_reference_with_same_metadata_scope():
    df = pd.DataFrame({"1、您的性别是？": ["private-value-a", "private-value-b"]})
    identifier = plan_field_catalog(df)["fields"][0]["id"]
    with patch("research_agent.discovery.structured_call", side_effect=[suggestions("虚构字段"), suggestions(identifier)]) as call:
        actions = model_cleaning(df, ProviderConfig())
    assert call.call_count == 2 and actions[0].column == df.columns[0]
    assert call.call_args_list[1].args[2]["invalid_references"][0]["column"] == "虚构字段"
    assert "private-value-a" not in str(call.call_args_list)
    assert "private-value-b" not in str(call.call_args_list)


def test_failed_correction_explains_specific_suggestion_and_field():
    df = pd.DataFrame({"所用时间": [1., 2.]})
    with patch("research_agent.discovery.structured_call", return_value=suggestions("虚构字段")) as call:
        with pytest.raises(CleaningFieldBindingError) as error:
            model_cleaning(df, ProviderConfig())
    assert call.call_count == 2
    assert "建议 1" in str(error.value) and "虚构字段" in str(error.value)
    assert "数据未改变" in str(error.value)


def test_blank_source_and_blank_rename_are_rejected_but_empty_list_is_valid():
    df = pd.DataFrame({"所用时间": [1.]})
    with pytest.raises(CleaningFieldBindingError, match="当前数据中没有该字段"):
        bind_cleaning_fields(df, suggestions(""))
    with pytest.raises(CleaningFieldBindingError, match="新变量名为空"):
        bind_cleaning_fields(df, suggestions("所用时间", "  "))
    assert bind_cleaning_fields(df, CleaningSuggestions(actions=[])) == []


def test_model_duplicate_actions_are_not_repeated():
    df = pd.DataFrame({"所用时间": [1.]})
    draft = suggestions("所用时间", "作答用时")
    draft.actions.append(draft.actions[0].model_copy())
    assert len(bind_cleaning_fields(df, draft)) == 1


def test_deepseek_tool_response_to_reviewable_action():
    df = pd.DataFrame({"1、您的性别是？": ["男", "女"]})
    identifier = plan_field_catalog(df)["fields"][0]["id"]
    message = SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(
        name="submit_plan", arguments=suggestions(identifier).model_dump_json()))])
    with patch("research_agent.providers.OpenAI") as client:
        client.return_value.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        actions = model_cleaning(df, ProviderConfig(api_key="test-key"))
    assert actions[0].column == df.columns[0] and not actions[0].selected


def test_opaque_rename_is_candidate_with_verified_cross_field_references():
    df = pd.DataFrame({"X": [1, 2, 3] * 4, "Y": [4, 5] * 6,
                       "补充说明": ["private-value"] * 12})
    x, y, notes = [field["id"] for field in plan_field_catalog(df)["fields"]]
    draft = CleaningSuggestions(actions=[
        CleaningSuggestion(action="rename", column=x, value="发生标志", reason="与 Y 共同变化", related_fields=[y]),
        CleaningSuggestion(action="variable_type", column=x, value="定序", reason="使用整数编码"),
        CleaningSuggestion(action="review_name", column=notes, value="访谈说明", reason="需要确认说明用途"),
    ])
    with patch("research_agent.discovery.structured_call", return_value=draft) as call:
        actions = model_cleaning(df, ProviderConfig())
    context = call.call_args.args[2]
    assert context["pair_context"] == [{"fields": [x, y], "paired_rows": 12, "distinct_pairs": 6,
                                        "repeated_pair_rows": 6, "both_integer_valued": True}]
    assert "private-value" not in str(context)
    assert all(action.action == "review_name" for action in actions)
    assert {action.column for action in actions} == set(df.columns)
    x_review = next(action for action in actions if action.column == "X")
    assert x_review.value == "发生标志" and "结合字段：Y" in x_review.reason

