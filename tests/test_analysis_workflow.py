from unittest.mock import patch

import numpy as np
import pandas as pd

from research_agent.analysis_workflow import (StudyProposal, StudyStep, local_study_proposal,
                                              model_study_proposal, step_explanation, step_plan, _model_method_constraints)
from research_agent.analysis import run_analysis
from research_agent.catalog import METHODS, method_path
from research_agent.data import demo_data
from research_agent.discovery import plan_field_catalog
from research_agent.providers import ProviderConfig
from research_agent.study_report import step_findings, study_blocks
from research_agent.variable_info import infer_dictionary


def test_model_study_uses_reviewed_summaries_and_repairs_stale_evidence_ids():
    frame = demo_data()
    frame["自由回答"] = pd.Series(["private-observation"] * len(frame), dtype="string")
    book = infer_dictionary(frame)
    fields = {item["name"]: item["id"] for item in plan_field_catalog(frame, book)["fields"]}
    draft = StudyProposal(question="分析实验组的指标差异。", steps=[
        StudyStep(kind="anova", outcome=fields["指标"], group=fields["实验组"], covariates=[fields["批次"]],
                  evidence_ids=["E990"], purpose="估计组间差异。", reason="现有依据显示组间分布不同。",
                  cautions="核实样本独立性。")
    ])
    corrected = draft.model_copy(update={"steps": [draft.steps[0].model_copy(update={"evidence_ids": ["E001"]})]})
    evidence = [{"id": "E001", "kind": "groups", "fields": ["实验组", "指标"], "text": "当前组别可比较。",
                 "method": "比较组内中位数", "decision": "保留本机结果"}]
    with patch("research_agent.analysis_workflow.structured_call", side_effect=[draft, corrected]) as call:
        result = model_study_proposal(frame, book, [], evidence, "", "independent", "样本ID", ProviderConfig())
    assert call.call_count == 2
    assert call.call_args_list[0].args[2]["directions"] == []
    assert call.call_args_list[0].args[2]["evidence"] == evidence
    assert "private-observation" not in str(call.call_args_list)
    assert "E990" in call.call_args_list[1].args[2]["correction"]
    assert result.steps[0].outcome == "指标" and result.steps[0].covariates == ["批次"]
    assert result.steps[0].evidence_ids == ["E001"]


def forest_fields():
    frame = pd.DataFrame({"月份编码": [1] * 8 + [2] * 8, "月份名称": ["一月"] * 8 + ["二月"] * 8,
                          "星期编码": [i % 7 + 1 for i in range(16)],
                          "风速": [float(i) / 2 for i in range(16)],
                          "相对湿度": [float(60 - i + i % 3) for i in range(16)]})
    return frame, infer_dictionary(frame)


def study_step(kind, outcome, **roles):
    return StudyStep(kind=kind, outcome=outcome, purpose="检查月度分布。",
                     reason="变量存在可比较的分组。", cautions="核实统计口径。", **roles)


def test_model_repairs_calendar_descriptions_and_multi_column_normality():
    frame, book = forest_fields()
    draft = StudyProposal(question="分析风速与湿度的月度分布。", steps=[
        study_step("descriptive", "风速", group="月份名称",
                   variables=["相对湿度", "月份名称", "星期编码"]),
        study_step("normality", "风速", variables=["风速", "相对湿度"]),
    ])
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft) as call:
        proposal = model_study_proposal(frame, book, ["分组检查分布"], [], "", "unknown", None, ProviderConfig())
    assert call.call_count == 1
    description, frequency, wind_check, humidity_check = proposal.steps
    assert description.group == "月份名称" and description.variables == ["风速", "相对湿度"]
    assert frequency.kind == "frequency" and frequency.variables == ["星期编码"]
    assert [step.outcome for step in (wind_check, humidity_check)] == ["风速", "相对湿度"]
    assert all(not step.variables for step in (wind_check, humidity_check))
    payload = call.call_args.args[2]
    weekday = next(field["id"] for field in payload["schema"]["fields"] if field["name"] == "星期编码")
    assert weekday in payload["eligible_fields"]["category"]
    assert weekday not in payload["eligible_fields"]["numeric"]
    assert payload["methods"]["normality"]["fields"] == {"outcome": "numeric"}
    assert all(run_analysis(frame, step_plan(step, proposal.question, book), codebook=book).n_used
               == len(frame) for step in proposal.steps)


def test_incompatible_step_does_not_discard_other_steps_after_retry():
    frame, book = forest_fields()
    valid = study_step("normality", "风速")
    invalid = study_step("correlation", "星期编码", predictors=["风速"])
    first = StudyProposal(question="检查森林气象变量。", steps=[valid, invalid])
    second = first.model_copy(update={"steps": [invalid]})
    with patch("research_agent.analysis_workflow.structured_call", side_effect=[first, second]) as call:
        proposal = model_study_proposal(frame, book, [], [], "", "unknown", None, ProviderConfig())
    assert call.call_count == 2
    assert [step.kind for step in proposal.steps] == ["normality"]
    assert "尚需调整" in proposal.checks[0] and "星期编码" in proposal.checks[0]


def test_local_fallback_prefers_month_names_and_keeps_both_median_outcomes():
    frame, book = forest_fields()
    proposal = local_study_proposal(frame, book,
        ["月份间的风速与相对湿度中位数差异是否在样本均衡后可稳定比较？"], [])
    assert [step.kind for step in proposal.steps] == ["descriptive", "nonparametric"] * 2
    assert {step.group for step in proposal.steps} == {"月份名称"}
    assert {step.outcome for step in proposal.steps} == {"风速", "相对湿度"}
    assert "等量抽样" in proposal.checks[0]


def test_step_explanation_uses_real_roles_parameters_and_optional_text():
    _, book = forest_fields()
    step = StudyStep(kind="correlation", outcome="风速", predictors=["相对湿度"], correlation_method="spearman",
                     purpose="检查风速和湿度是否存在单调关联。", reason="两列可按数值排序。")
    plan = step_plan(step, "", book).model_copy(update={"design": "independent", "alpha": .01, "seed": 42})
    sections = dict((label, value) for label, value in step_explanation(step, plan) if value)
    assert "成对记录" in sections["前提条件"]
    assert "Spearman" in sections["数学模型"]
    assert "变量二：相对湿度" in sections["变量选取"]
    assert "0.01" in sections["参数配置"] and "42" in sections["参数配置"]
    assert "解释局限" not in sections


def test_preview_uses_real_ordinal_outcomes_and_audits_model_coverage():
    rng = np.random.default_rng(32)
    engagement = rng.normal(size=480)
    age = rng.choice(["18-25岁", "26-35岁", "36-49岁"], len(engagement))
    frame = pd.DataFrame({"情感投入": pd.cut(engagement, [-np.inf, -.6, .6, np.inf], labels=["低", "中", "高"]),
                          "周游戏时长": pd.cut(engagement + rng.logistic(size=len(engagement)), [-np.inf, -.6, .6, np.inf],
                                              labels=["3小时及以下", "4-7小时", "8小时及以上"]),
                          "年度游戏支出": pd.cut(engagement + rng.logistic(size=len(engagement)), [-np.inf, -.6, .6, np.inf],
                                                labels=["0元", "1-500元", "501元及以上"]),
                          "年龄段": age})
    book = infer_dictionary(frame)
    for info in book.values():
        info["variable_type"] = "ordinal"
    draft = StudyProposal(question="调查样本构成。", steps=[study_step("frequency", "年龄段")])
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft):
        model = model_study_proposal(frame, book, [], [], "", "independent", None, ProviderConfig())
    direction = "情感投入与周游戏时长和年度游戏支出有什么关联？控制年龄段。"
    local = local_study_proposal(frame, book, [direction], [], "independent")
    for proposal in [model, local]:
        assert {step.outcome for step in proposal.steps} == {"周游戏时长", "年度游戏支出"}
        for step in proposal.steps:
            assert step.kind == "ordinal" and step.covariates == ["情感投入", "年龄段"]
            assert "满秩" in " ".join(step.data_checks)
            plan = step_plan(step, "", book).model_copy(update={"design": "independent", "duplicates_acknowledged": True})
            result = run_analysis(frame, plan, codebook=book)
            assert result.n_used == 480
            assert {"各分界独立拟合（诊断）", "有序模型估计"} <= set(result.tables)
            assert result.tables["有序模型估计"]["主要对照 Holm 校正p"].notna().any()
            assert step_findings(plan, result)


def test_automatic_prediction_compares_baseline_and_guards_scope():
    rng = np.random.default_rng(9)
    x = rng.normal(size=132)
    frame = pd.DataFrame({"基线评分": x, "结局": np.where(x + rng.normal(size=len(x)) > .1, "阳性", "阴性")})
    book = infer_dictionary(frame)
    proposal = local_study_proposal(frame, book, ["仅用基线评分预测结局"], [], "independent")
    plan = step_plan(proposal.steps[0], "", book).model_copy(update={"design": "independent"})
    result = run_analysis(frame, plan, codebook=book)
    assert plan.kind == "ml_logistic" and result.metrics["测试样本数"] == 33
    assert set(result.tables["仅训练集交叉验证"]["候选"]) == {"LogisticRegression", "RandomForestClassifier"}
    assert result.tables["独立测试集基线对照"].iloc[0, 1] == .5
    assert result.tables["独立测试集基线对照"].iloc[1, 1] > .5
    for direction in ("基线评分对结局的因果效应", "用未来的基线评分预测结局"):
        bounded = local_study_proposal(frame, book, [direction], [], "independent")
        assert {step.kind for step in bounded.steps} == {"frequency", "descriptive"}
        assert bounded.question_limits and all(step.supporting_only for step in bounded.steps)


def test_explicit_forecast_without_history_keeps_only_relevant_current_baselines():
    rng = np.random.default_rng(71)
    group = np.repeat([0, 1], 100)
    frame = pd.DataFrame({"来源": rng.choice(["链接", "微信"], 200),
                          "周游戏时长": 10 * group + rng.normal(size=200),
                          "年度游戏支出": 100 * group + rng.normal(size=200),
                          "游戏类型偏好": ["动作；益智"] * 200,
                          "游戏类型偏好__动作": rng.integers(0, 2, 200),
                          "游戏类型偏好__益智": rng.integers(0, 2, 200)})
    book = infer_dictionary(frame)
    book["游戏类型偏好"]["variable_type"] = "multiple"
    direction = "预测三年后游戏群体的主要群体类型和玩家最偏爱的游戏类型"
    draft = StudyProposal(question=direction, steps=[study_step("frequency", "来源", question_ids=["Q01"])])
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft):
        proposal = model_study_proposal(frame, book, [direction], [], "", "independent", None, ProviderConfig())
    assert [step.kind for step in proposal.steps] == ["kmeans", "multiple_response"]
    assert all(step.supporting_only for step in proposal.steps)
    assert "跨期预测需要" in proposal.question_limits["Q01"]
    completed = []
    provenance = {"adopted_proposal": proposal.model_dump(), "steps": []}
    for index, step in enumerate(reversed(proposal.steps), 1):
        plan = step_plan(step, direction, book)
        result = run_analysis(frame, plan, codebook=book)
        completed.append((frame, plan, result, "本机方案"))
        provenance["steps"].append({"original_step": index, "proposal_step": step.model_dump()})
    assert completed[1][2].metrics["选定簇数"] == 2
    blocks = list(study_blocks(completed, "测试", provenance, frame, book, []))
    execution = [value for tag, value in blocks if tag == "h3" and value.startswith("分析 ")]
    assert "多选题" in execution[0] and "K-means" in execution[1]
    notes = [value for tag, value in blocks if tag in {"li", "p"}]
    assert any("尚未回答原问题" in note for note in notes)
    assert any("选择人数最多" in note and "现状参考" in note for note in notes)
    orphan = local_study_proposal(frame, book, ["分析尚无字段的流失原因"], [], "independent")
    assert not orphan.steps and orphan.question_limits


def test_forecast_respects_span_and_does_not_shuffle_time():
    frame = pd.DataFrame({"日期": pd.date_range("2015-01-01", periods=75, freq="MS"),
                          "销售额": 20. + np.arange(75) * 2})
    book = infer_dictionary(frame)
    question = "预测未来3个月销售额"
    proposal = local_study_proposal(frame, book, [question], [], "independent")
    assert not proposal.question_limits
    plan = step_plan(proposal.steps[0], question, book)
    assert plan.kind == "arima" and plan.horizon == 3 and plan.time == "日期"
    result = run_analysis(frame, plan, codebook=book)
    assert result.tables["未来分期预测"]["点预测"].tolist() == [170., 172., 174.]
    assert result.metrics["留出MAE"] == 0 and result.metrics["末值基线MAE"] == 4
    broken = frame.drop(index=11)
    limited = local_study_proposal(broken, book, [question], [], "independent")
    assert "间隔不一致" in limited.question_limits["Q01"]
    assert all(step.supporting_only for step in limited.steps)


def test_case_prediction_accepts_categorical_inputs_bound_in_target_first_request():
    rng = np.random.default_rng(11)
    category = rng.choice(["甲", "乙", "丙"], 180)
    frame = pd.DataFrame({"类别": category, "基线值": rng.normal(size=180),
                          "结局": np.where(category == "甲", "阳性", "阴性")})
    book = infer_dictionary(frame)
    proposal = local_study_proposal(frame, book, ["预测结局，输入为类别和基线值"], [], "independent")
    plan = step_plan(proposal.steps[0], "", book).model_copy(update={"design": "independent"})
    assert plan.categorical_predictors == ["类别"]
    result = run_analysis(frame, plan, codebook=book)
    assert result.metrics["测试平衡准确率"] > .95


def test_automatic_catalog_and_method_specific_parameters_match_manual_analysis(tmp_path):
    frame = demo_data()
    book = infer_dictionary(frame)
    methods, _ = _model_method_constraints(frame, book, plan_field_catalog(frame, book))
    assert set(methods) == set(METHODS)
    assert all(item["label"] == method_path(kind) for kind, item in methods.items())
    examples = (
        ("用指标和响应值绘制一个雷达图", "viz_radar", {}, {}),
        ("用指标、年龄和响应值做进阶方法_分层聚类；簇数=3；联接方式=average",
         "hierarchical", {"n_components": 3}, {"linkage": "average"}),
        ("用指标和年龄预测实验组，采用机器学习_随机森林；树数量=120；最大深度=5；随机种子=17；测试集比例=30%",
         "ml_forest", {"seed": 17, "test_fraction": .3, "task": "classification"},
         {"n_estimators": 120, "max_depth": 5}),
    )
    for direction, kind, settings, options in examples:
        proposal = local_study_proposal(frame, book, [direction], [], "independent")
        assert [step.kind for step in proposal.steps] == [kind], (proposal.checks, proposal.question_limits)
        step = proposal.steps[0]
        plan = step_plan(step, direction, book).model_copy(update={"design": "independent"})
        assert plan.options == options and all(getattr(plan, key) == value for key, value in settings.items())
        result = run_analysis(frame, plan, codebook=book)
        assert result.method and result.n_used
        assert dict(step_explanation(step, plan))["方法路径"] == method_path(kind)
        if kind == "viz_radar":
            from research_agent.charts import create_charts
            assert {file.suffix for file in create_charts(frame, plan, result, tmp_path)} == {".png", ".svg", ".pdf"}

    invalid = local_study_proposal(frame, book, ["用指标、响应值绘制雷达图；最大深度=5"], [], "independent")
    assert not invalid.steps and invalid.question_limits
    assert "最大深度" in invalid.checks[0]


def test_model_can_choose_catalog_visual_when_user_leaves_method_open():
    frame = demo_data()
    book = infer_dictionary(frame)
    direction = "描述指标的分布"
    draft = StudyProposal(question=direction, steps=[study_step("viz_hist", "指标", options={"bins": 8})])
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft):
        proposal = model_study_proposal(frame, book, [direction], [], "", "independent", None, ProviderConfig())
    assert [step.kind for step in proposal.steps] == ["viz_hist"]
    assert step_plan(proposal.steps[0], direction, book).options == {"bins": 8}


def test_scatter_resolves_axis_aliases_and_colors_months(tmp_path):
    from research_agent.charts import create_charts

    frame = pd.DataFrame({
        "火灾发生月份": ["mar", "sep", "jan"] * 3,
        "当日气温": [11., 21., 15., 16., 13., 18., 23., 22., 31.],
        "相对湿度": [81., 52., 63., 71., 45., 79., 55., 68., 54.],
    })
    book = infer_dictionary(frame)
    question = "绘制关于不同月份的温度和相对湿度的散点图"
    proposal = local_study_proposal(frame, book, [question], [], "independent")
    assert not proposal.question_limits and "描述" in proposal.assessment[0]
    plan = step_plan(proposal.steps[0], question, book)
    assert (plan.kind, plan.predictors, plan.outcome, plan.group) == (
        "viz_scatter", ["当日气温"], "相对湿度", "火灾发生月份")
    result = run_analysis(frame, plan, codebook=book)
    assert result.n_used == len(frame)
    assert result.plot_data["火灾发生月份"].value_counts().to_dict() == {"mar": 3, "sep": 3, "jan": 3}
    paths = create_charts(frame, plan, result, tmp_path)
    assert {path.suffix for path in paths} == {".png", ".svg", ".pdf"}
    svg = (tmp_path / "viz_scatter.svg").read_text(encoding="utf-8")
    assert svg.index(">jan<") < svg.index(">mar<") < svg.index(">sep<")
    assert all(label in svg for label in ("当日气温", "相对湿度", "火灾发生月份"))


def test_scatter_respects_explicit_axes_and_rejects_ambiguous_names():
    frame = pd.DataFrame({"室内温度": range(10), "室外温度": range(20, 30), "相对湿度": range(50, 60)})
    book = infer_dictionary(frame)
    explicit = "绘制散点图，以相对湿度为纵轴、以室外温度为横轴"
    step = local_study_proposal(frame, book, [explicit], [], "independent").steps[0]
    assert step.predictors == ["室外温度"] and step.outcome == "相对湿度" and step.group is None

    ambiguous = local_study_proposal(frame, book, ["绘制温度和相对湿度的散点图"], [], "independent")
    assert not ambiguous.steps
    assert all(name in ambiguous.checks[0] for name in ("室内温度", "室外温度"))

    measures = pd.DataFrame({"每月支出": range(10, 20), "余额": range(20, 30)})
    plain = local_study_proposal(measures, infer_dictionary(measures),
                                  ["用每月支出和余额绘制散点图"], [], "independent").steps[0]
    assert plain.predictors == ["每月支出"] and plain.outcome == "余额" and plain.group is None


def test_shared_request_binding_across_charts_and_models(tmp_path):
    from research_agent.charts import create_charts

    frame = pd.DataFrame({"火灾发生月份": ["jan", "aug", "sep"] * 9,
                          "当日气温": np.linspace(7, 30, 27),
                          "相对湿度": 45 + 7 * np.sin(np.arange(27)),
                          "当日降雨量": np.linspace(0, 8, 27),
                          "过火面积": 10 + np.arange(27) ** 1.2})
    book = infer_dictionary(frame)
    directions = [
        "按月份绘制温度的直方图，分箱数＝8",
        "按月份绘制温度的直方图，箱数为12",
        "按月份画温度的箱形图",
        "按月份画温度和相对湿度的折线图",
        "用温度、相对湿度和烧毁面积画气泡图",
        "用温度、湿度和降雨画热图",
        "用温度和湿度做斯皮尔曼相关",
        "用温度和湿度解释过火面积，做线性回归",
    ]
    result = local_study_proposal(frame, book, directions, [], "independent")
    assert not result.checks and not result.question_limits
    plans = [step_plan(step, "", book).model_copy(update={"design": "independent"}) for step in result.steps]
    assert [p.kind for p in plans] == ["viz_hist", "viz_hist", "viz_box", "viz_line", "viz_bubble",
                                      "viz_heatmap", "correlation", "regression"]
    assert [plans[i].options["bins"] for i in (0, 1)] == [8, 12]
    assert all(plan.group == "火灾发生月份" for plan in plans[:4])
    assert plans[3].predictors == ["当日气温"] and plans[3].outcome == "相对湿度"
    assert plans[4].variables == ["过火面积"] and plans[5].variables == ["当日气温", "相对湿度", "当日降雨量"]
    assert plans[-2].correlation_method == "spearman"
    assert plans[-1].outcome == "过火面积" and plans[-1].predictors == ["当日气温", "相对湿度"]
    for plan in plans:
        computed = run_analysis(frame, plan, codebook=book)
        assert create_charts(frame, plan, computed, tmp_path / plan.kind)
    assert ">aug<" in (tmp_path / "viz_hist/viz_hist.svg").read_text(encoding="utf-8")

    combined = local_study_proposal(frame, book, [
        "按月份绘制温度直方图，箱数=9，然后用温度和湿度做斯皮尔曼相关",
    ], [], "independent")
    assert [step.kind for step in combined.steps] == ["viz_hist", "correlation"]
    assert combined.steps[0].options == {"bins": 9} and combined.steps[1].group is None

    explicit_roles = local_study_proposal(frame, book, [
        "画温度和相对湿度的气泡图，气泡大小为烧毁面积，按月份分组",
        "做分类汇总，分析变量为温度,湿度，按月份分组",
    ], [], "independent")
    assert not explicit_roles.checks
    assert [step.group for step in explicit_roles.steps] == ["火灾发生月份"] * 2
    assert [step.variables for step in explicit_roles.steps] == [["过火面积"], ["当日气温", "相对湿度"]]


def test_invalid_chart_constraints_are_caught_before_adoption():
    frame = pd.DataFrame({"当日气温": np.arange(12).astype(float), "相对湿度": np.arange(50, 62).astype(float),
                          "过火面积": np.arange(-6, 6).astype(float)})
    book = infer_dictionary(frame)
    for text, error in [
        ("按所在地区画温度直方图", "所在地区"),
        ("用温度和湿度画热图，分组变量为过火面积", "分组变量"),
        ("用温度、湿度、过火面积画气泡图", "非负"),
        ("用温度画直方图，箱数=10，分箱数=14", "多"),
    ]:
        proposal = local_study_proposal(frame, book, [text], [], "independent")
        assert not proposal.steps and error in " ".join(proposal.checks)


def test_structured_model_draft_uses_the_same_aliases():
    frame, book = forest_fields()
    frame["当日气温"] = np.arange(len(frame), dtype=float)
    book = infer_dictionary(frame)
    direction = "查看温度的分布"
    suggested = StudyStep.model_validate({"kind": "可视化_直方图", "outcome": "温度", "group": "月份",
                                         "purpose": "检查气温分布", "reason": "对应字段有实际观测"})
    draft = StudyProposal(question=direction, steps=[suggested])
    with patch("research_agent.analysis_workflow.structured_call", return_value=draft):
        actual = model_study_proposal(frame, book, [direction], [], "", "independent", None, ProviderConfig())
    assert [step.kind for step in actual.steps] == ["viz_hist"]
    assert actual.steps[0].outcome == "当日气温" and actual.steps[0].group == "月份名称"
