import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from research_agent.exploration import duplicate_positions, explore, model_research_directions
from research_agent.exploration_audit import revise_evidence, verify_exploration
from research_agent.providers import ProviderConfig
from research_agent.variable_info import infer_dictionary


@pytest.fixture
def summary():
    return {
        "summary": "30 条记录",
        "evidence": [
            {"id": f"E{index:03d}", "kind": "numeric", "fields": ["分数"], "text": "分数有效 30 条。", "priority": 10}
            for index in range(1, 7)
        ],
    }


def test_duplicate_locations_use_table_positions_and_preserve_distinct_nulls():
    frame = pd.DataFrame({"值": [None, None, float("nan"), float("nan"), None]},
                         index=[10, 30, 20, 12, 16], dtype=object)
    groups = duplicate_positions(frame)
    assert groups == [(1, 2, 5), (3, 4)]
    assert sum(len(group) - 1 for group in groups) == frame.duplicated().sum()


@pytest.fixture
def model_replies(monkeypatch):
    def prepare(*replies):
        client = Mock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=[SimpleNamespace(function=SimpleNamespace(
                    name="submit_plan", arguments=json.dumps(reply, ensure_ascii=False)
                ))] if isinstance(reply, dict) else [],
                content=reply if isinstance(reply, str) else "",
            ))]) for reply in replies
        ]
        monkeypatch.setattr("research_agent.providers.OpenAI", Mock(return_value=client))
        return client.chat.completions.create

    return prepare


def test_conclusion_accepts_fenced_json_and_normalizes_review_shape(model_replies):
    from research_agent.result_review import review_conclusion

    facts = [{"id": f"R{i:03d}", "text": f"第 {i} 条已计算依据。"} for i in range(1, 7)]
    long_conclusion = "已报告观察到的类别构成与数据覆盖范围。" * 16
    body = {"review": {"conclusions": {
        "summary": long_conclusion, "evidence": "ｒ００１、R2，R003 / R004 / R005 / R006",
        "limitations": ["记录来自当前样本。"],
    }}, "follow_up": "核对样本范围。"}
    call = model_replies("解读如下。\n```JSON\n" + json.dumps(body, ensure_ascii=False) + "\n```")
    review = review_conclusion(ProviderConfig(api_key="fake"), {"evidence": facts})
    assert call.call_count == 1
    assert review.checks[0].conclusion == long_conclusion
    assert review.checks[0].evidence_ids == [fact["id"] for fact in facts]
    assert review.follow_up == ["核对样本范围。"]


def test_conclusion_retry_retains_verified_sections_and_rejects_unknown_references(model_replies):
    from research_agent.result_review import review_conclusion

    context = {"evidence": [{"id": "R001", "text": "录入样本合计 30 条。"}]}
    valid = {"conclusion": "可报告样本覆盖情况。", "evidence_ids": ["r1"]}
    invalid = {"conclusion": "给出没有计算的推断。", "evidence_ids": ["R001", "R999"]}
    call = model_replies({"checks": [valid, invalid]}, "格式错误，无法读取")
    review = review_conclusion(ProviderConfig(api_key="fake"), context)
    assert call.call_count == 2
    assert "R999" in call.call_args.kwargs["messages"][0]["content"]
    assert [check.evidence_ids for check in review.checks] == [["R001"]]
    assert review.checks[0].conclusion == valid["conclusion"]

    model_replies({"checks": [invalid]}, {"checks": [invalid]})
    with pytest.raises(ValueError, match="未提供能与本次统计依据核对的解读"):
        review_conclusion(ProviderConfig(api_key="fake"), context)


def direction(ids, **changes):
    return {
        "question": "不同组别的分数分布如何？",
        "evidence_ids": ids,
        "rationale": "样本分布可以提示组间比较时应检查哪些条件。",
        "next_step": "按组画箱线图并报告中位数。",
        "check": "核对组别定义和每组的独立样本数。",
        **changes,
    }


def test_five_evidence_ids_are_deduplicated_and_limited_locally(summary, model_replies):
    call = model_replies({
        "directions": [direction(["e1", " E002 ", "E003", "E004", "E005"])],
    })
    review = model_research_directions(summary["evidence"], ProviderConfig(api_key="mock"))
    assert call.call_count == 1
    assert review[0].evidence_ids == ["E001", "E002", "E003", "E004"]
    messages = call.call_args.kwargs["messages"]
    assert "简体中文" in messages[0]["content"]
    sent = json.loads(messages[1]["content"])
    assert sent["evidence"][0]["id"] == "E001" and "priority" not in sent["evidence"][0]


@pytest.mark.parametrize("first_reply", [
    {"directions": [direction(["E001", "E002", "E003", "E004", "E099"])]},
    {"directions": [direction(["E001"], next_step="Compare the distributions.")]},
    "This is plain text, not JSON.",
])
def test_exploration_retries_a_reply_with_bad_references_language_or_format(summary, model_replies, first_reply):
    call = model_replies(first_reply, {"directions": [direction(["E002"])]})
    review = model_research_directions(summary["evidence"], ProviderConfig(api_key="mock"))
    assert call.call_count == 2
    assert "上次" in call.call_args.kwargs["messages"][0]["content"]
    assert review[0].evidence_ids == ["E002"]


def test_failed_retry_preserves_valid_directions(summary, model_replies):
    valid = direction(["E002"])
    invalid = direction(["E099"], question="该建议的依据是否存在？")
    call = model_replies(
        {"directions": [valid, invalid]},
        {"directions": [invalid]},
    )
    review = model_research_directions(summary["evidence"], ProviderConfig(api_key="mock"))
    assert call.call_count == 2
    assert [item.model_dump() for item in review] == [valid]


def test_double_failure_is_reported_in_chinese(summary, model_replies):
    call = model_replies("not JSON", {"directions": []})
    with pytest.raises(ValueError, match="仍未生成可用的中文建议。可以继续查看本机统计。"):
        model_research_directions(summary["evidence"], ProviderConfig(api_key="mock"))
    assert call.call_count == 2


def test_exploration_recomputes_original_numeric_data_after_overflow():
    frame = pd.DataFrame({"浓度": [9e307, 9e307, 9e307, 9e307], "测量值": [10., 20., 42., 50.]})
    book = infer_dictionary(frame)
    summary = explore(frame, book)
    affected = next(fact for fact in summary["evidence"] if fact["fields"] == ["浓度"])
    check = verify_exploration(summary, frame, book)[affected["id"]]
    assert check.differs and "均值" in check.differences[0]
    revised = revise_evidence(summary, affected, check.replacement)
    assert revised["numeric"].set_index("变量").loc["浓度", "均值"] == pytest.approx(9e307)
    assert "均值 9e+307" in check.replacement["text"]
    assert all(not item.differs for item in verify_exploration(revised, frame, book).values())


def test_independent_group_and_rank_results_agree_for_ties_and_missing_values():
    frame = pd.DataFrame({
        "组别": ["甲"] * 15 + ["乙"] * 15,
        "分数": [float(i // 2) for i in range(30)],
        "身高": [float(i // 3) for i in range(30)],
    })
    frame.loc[4, "组别"] = None
    frame.loc[5, "分数"] = None
    frame.loc[7, "身高"] = None
    book = infer_dictionary(frame)
    summary = explore(frame, book)
    checks = verify_exploration(summary, frame, book)
    kinds = {fact["kind"] for fact in summary["evidence"] if fact["id"] in checks}
    assert {"groups", "association", "numeric"} <= kinds
    assert all(not check.differs for check in checks.values())


def test_exploration_recounts_frequency_per_answer_and_preserves_evidence_ids():
    frame = pd.DataFrame({"付费选项": ["道具┋道具┋皮肤", "皮肤", None, "其他〖含┋号〗"], "月份": [1, 2, 1, 1]})
    book = infer_dictionary(frame)
    summary = explore(frame, book)
    assert [fact["id"] for fact in summary["evidence"]] == ["E001", "E002", "E003", "E004"]
    multi = next(fact for fact in summary["evidence"] if fact["kind"] == "multiple")
    assert dict(multi["metrics"]["频数"]) == {"道具": 1, "皮肤": 2, "其他": 1}
    checks = verify_exploration(summary, frame, book)
    assert not checks[multi["id"]].differs
    assert not checks[next(fact["id"] for fact in summary["evidence"] if fact["kind"] == "calendar")].differs
    multi["metrics"]["有效记录"] = 4
    check = verify_exploration(summary, frame, book)[multi["id"]]
    assert check.differs
    revised = revise_evidence(summary, multi, check.replacement)
    assert revised["multiple"]["有效作答"].tolist() == [3, 3, 3]
    assert [fact["id"] for fact in revised["evidence"]] == [fact["id"] for fact in summary["evidence"]]
