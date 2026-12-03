from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from research_agent.analysis import run_analysis
from research_agent.analysis_workflow import local_study_proposal, model_study_proposal, step_plan, StudyProposal
from research_agent.catalog import METHODS
from research_agent.method_selection import _catalog_index
from research_agent.variable_info import infer_dictionary


@pytest.fixture
def study():
    rng = np.random.default_rng(684)
    frame = pd.DataFrame({"工序": ["甲", "乙"] * 90, "工时": rng.uniform(2, 12, 180),
                          "工龄": rng.normal(5, 1, 180), "成本": rng.normal(45, 4, 180),
                          "日收益率": rng.normal(.001, .02, 180),
                          "设备": ["手机", "电脑", "平板"] * 60})
    return frame, infer_dictionary(frame)


@pytest.mark.parametrize("question,kind", [
    ("比较不同工序的工时波动大小", "levene"),
    ("比较不同工序的工时整体分布是否相同", "two_sample_ks"),
    ("研究工龄对成本的条件分位 P90", "quantile"),
    ("分析日收益率最差10%的尾部损失", "fin_risk"),
    ("控制工龄后，工时和成本是否仍然相关", "partial_corr"),
    ("根据工时和成本识别潜在人群，估计归属概率", "latent_lpa"),
    ("根据工序和设备识别潜在人群，估计归属概率", "latent_lca"),
])
def test_estimand_selects_executable_method(study, question, kind):
    frame, book = study
    proposal = local_study_proposal(frame, book, [question], [], "independent")
    assert [item.kind for item in proposal.steps] == [kind], (proposal.checks, proposal.question_limits)
    plan = step_plan(proposal.steps[0], question, book).model_copy(update={"design": "independent"})
    if kind == "quantile":
        assert plan.quantile == .9 and plan.outcome == "成本"
    if kind == "fin_risk":
        assert plan.options["confidence"] == .9
    result = run_analysis(frame, plan, codebook=book)
    assert result.n_used == len(frame)


def test_model_receives_complete_catalog_and_validated_local_alternative(study):
    frame, book = study
    question = "比较不同工序的工时波动大小"
    empty = StudyProposal(question=question, steps=[])
    with patch("research_agent.analysis_workflow.structured_call", return_value=empty) as call:
        result = model_study_proposal(frame, book, [question], [], "", "independent", None, {})
    payload = call.call_args.args[2]
    assert set(payload["methods"]) == set(_catalog_index()) == set(METHODS)
    assert payload["candidate_review"]["validated"][0]["kind"] == result.steps[0].kind == "levene"


def test_incompatible_distribution_request_stays_unresolved(study):
    frame, book = study
    proposal = local_study_proposal(frame, book, ["比较不同设备的工时整体分布是否相同"], [], "independent")
    assert not proposal.steps and "两组" in proposal.question_limits["Q01"]


def test_model_can_refine_parameters_but_user_target_wins(study):
    frame, book = study
    question = "研究工龄对成本的条件分位 P90"
    local = local_study_proposal(frame, book, [question], [], "independent")
    draft = local.model_copy(deep=True)
    draft.steps[0].settings["quantile"] = .5
    draft.steps[0].options["max_iter"] = 6500
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft):
        result = model_study_proposal(frame, book, [question], [], "", "independent", None, {})
    assert len(result.steps) == 1
    plan = step_plan(result.steps[0], question, book)
    assert plan.quantile == .9 and plan.options["max_iter"] == 6500


def test_no_direction_uses_connected_evidence_for_conditional_question(study):
    frame, book = study
    pairs = [("工时", "成本"), ("工龄", "成本"), ("工龄", "工时")]
    evidence = [{"id": f"E00{i}", "fields": list(pair), "kind": "association"} for i, pair in enumerate(pairs, 1)]
    result = local_study_proposal(frame, book, [], evidence, "independent")
    conditional = next(step for step in result.steps if step.kind == "partial_corr")
    assert conditional.covariates == ["工龄"] and set(conditional.evidence_ids) == {"E001", "E002", "E003"}
