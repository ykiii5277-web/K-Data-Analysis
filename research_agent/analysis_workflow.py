"""Build and bind executable proposals from the current exploration context."""
from dataclasses import dataclass
from typing import Literal
import json
import re
import unicodedata
import numpy as np
import pandas as pd
from scipy.stats.contingency import expected_freq

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .analysis_types import CATEGORIES, PAIRED_COLUMNS, eligible, needs_outcome, ordered_values, prepare_variable_data, role_requirement
from .analysis_options import method_options
from .catalog import LABELS, METHODS, method_path
from .discovery import FieldResolver, plan_field_catalog
from .exploration import calendar_code_pairs, normalize_evidence_ids
from .models import AnalysisPlan
from .manual_parameters import (FIELD_ROLES, INDEPENDENT_METHODS, PAIRED_METHODS, XY_METHODS, parameter_captions,
                                parameter_labels, selection_limits, validate_manual_inputs, variable_label)
from .method_selection import catalog_candidates
from .providers import structured_call
from .variable_info import variable_type


AUTOMATIC_METHODS = {
    "descriptive": ("按有效记录计算均值、标准差、中位数和分位数", "描述结果分布，为效应解释提供参照。"),
    "frequency": ("逐列计数，并按有效记录计算比例", "说明类别构成、稀有类别及缺失分布。"),
    "independent_t": ("Welch 独立样本 t 检验，分别估计两组方差", "估计均值差、置信区间和标准化效应量。"),
    "anova": ("两组时用 Welch t 检验；三组及以上用 Welch 单因素方差分析，两两 Welch 检验使用 Holm 校正", "提供组间均值差；三组及以上也报告总体检验和两两比较。"),
    "paired_t": ("对同一受试者的完整两条件差值进行配对 t 检验", "估计配对均值差及置信区间，保留配对结构。"),
    "nonparametric": ("两组用 Mann–Whitney U，多组用 Kruskal–Wallis 及 Holm 校正的两两秩检验", "比较分布位置和秩，报告秩效应或组间两两比较。"),
    "correlation": ("Pearson 乘积矩相关或 Spearman 秩相关", "估计关联方向、强度和可用的置信区间。"),
    "regression": ("普通最小二乘线性回归，以 HC3 稳健标准误作推断", "估计解释变量的条件关联、系数区间和模型拟合度。"),
    "crosstab": ("列联表的 Pearson 卡方独立性检验，2×2 表补充 Fisher 精确检验", "比较类别构成并以 Cramér V 量化关联强度。"),
    "normality": ("Shapiro–Wilk 正态性检验，结合直方图和 Q–Q 图", "说明当前样本的分布形状和可计算的检验结果。"),
    "reliability": ("以题项方差和总分方差计算 Cronbach α，并比较题总相关", "评估同一构念的题项内部一致性。"),
    "pca": ("对标准化指标进行主成分分解", "给出解释方差与载荷，评估可保留的综合维度。"),
    "ordinal": ("累积 Logit（比例优势模型），使用有序类别及分类参考组", "估计较高类别的调整后比值比和置信区间，并诊断各累计分界。"),
    "fisher": ("Fisher 双侧精确检验，固定 2×2 表的边际总数", "报告精确概率及样本比值比。"),
    "ml_logistic": ("用分层交叉验证比较正则化逻辑分类与随机森林", "以留出集平衡准确率与多数类别基线比较，并给出混淆矩阵。"),
    "ml_forest": ("训练内比较岭回归与随机森林，以平均绝对误差选择模型和参数", "以留出集平均绝对误差衡量改进，并与训练集中位数基线比较。"),
    "multiple_response": ("将同一多选题的 0/1 选项逐项计数", "报告每个选项的选择人数和占有效作答者的比例。"),
    "kmeans": ("标准化后以 K-means 比较 2–6 簇，核对簇规模、轮廓系数和重抽样稳定性", "通过筛选时报告各群人数、比例与行为画像。"),
    "arima": ("按真实时间比较末值、漂移和 ARIMA，以滚动误差选型", "报告与请求跨度相同的留出误差、基线误差和未来各期估计。"),
}
DESCRIPTIVE_METHODS = {
    "descriptive", "classified_summary", "frequency", "normality", "pca", "multiple_response",
    "nps", "gini", "theil", "kmeans", "hierarchical", "dbscan",
} | {key for key, method in METHODS.items() if method.category in {"可视化", "综合评价"}}
GROUP_METHODS = {"independent_t", "anova", "paired_t", "nonparametric", "crosstab", "fisher"}
PREDICTION_METHODS = {"ml_logistic", "ml_forest"}
AUTO_KIND = Literal[*METHODS]
Setting = str | int | float | bool | list[int | float | str] | None
OptionValue = str | bool | int | float | None
DESIGN_LABELS = {"unknown": "尚未确认", "independent": "独立样本", "paired": "配对 / 重复测量"}
PRECONDITIONS = {
    "frequency": "每个变量至多 200 个不同取值（含缺失值）。",
    "independent_t": "恰好两组，每组至少 3 条有效数值记录且存在组内变异。",
    "anova": "分组有 2–30 个有效类别，每组至少 3 条有效记录。校正模型还要求解释项可识别。",
    "paired_t": "有两个测量条件和可识别同一对象的标识；每个对象每个条件仅一条记录。",
    "nonparametric": "分组有 2–30 个有效类别；每组至少 3 条有效记录。",
    "correlation": "两个变量具有变异，至少有 4 条完整成对记录；Pearson 要求数值，Spearman 要求可排序。",
    "regression": "结果和主要解释项为数值；系数估计要求设计矩阵满秩且有足够残差自由度。",
    "crosstab": "两个变量各有 2–30 个有效类别；卡方近似的适用性需依据期望频数判断。",
    "normality": "字段为数值且有变异；Shapiro–Wilk 的计算范围为 3–5,000 条有效记录。",
    "reliability": "至少两个有变异的数值题项，分析前需核实构念、计分方向和反向题。",
    "pca": "至少两个有变异的数值指标；有效记录数须大于指标数加 2。",
    "ordinal": "结果类别顺序明确；完整样本中各类别有足够记录，编码后设计矩阵满秩；拟合后核对比例优势假设。",
    "fisher": "两个二分类字段组成 2×2 表；观测记录需要独立。",
}


class StudyStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: AUTO_KIND
    outcome: str = ""
    group: str | None = None
    predictors: list[str] = Field(default_factory=list)
    variables: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    correlation_method: Literal["pearson", "spearman"] = "pearson"
    evidence_ids: list[str] = Field(default_factory=list)
    purpose: str = Field(min_length=2)
    reason: str = Field(min_length=2)
    cautions: str | None = None
    preconditions: str | None = None
    expectation: str | None = None
    question_ids: list[str] = Field(default_factory=list)
    time: str | None = None
    batch: str | None = None
    event: str | None = None
    instruments: list[str] = Field(default_factory=list)
    cost_variables: list[str] = Field(default_factory=list)
    settings: dict[str, Setting] = Field(default_factory=dict)
    options: dict[str, OptionValue] = Field(default_factory=dict)
    direct: bool = False
    horizon: int = Field(default=1, ge=1, le=100)
    supporting_only: bool = False
    category_order: list[str] = Field(default_factory=list)
    primary_term: str | None = None
    data_checks: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    validation: str = ""

    @field_validator("kind", mode="before")
    @classmethod
    def bind_method(cls, value):
        if isinstance(value, str) and value not in METHODS:
            normalized = _normalized(value.strip())
            matches = [key for key, method in METHODS.items()
                       if normalized in {_normalized(key), _normalized(method_path(key)), _normalized(method.label)}]
            if len(matches) == 1:
                return matches[0]
        return value


class StudyProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=2)
    steps: list[StudyStep]
    checks: list[str] = Field(default_factory=list)
    assessment: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    question_limits: dict[str, str] = Field(default_factory=dict)


class NoExecutableStudyError(ValueError):
    """The model returned drafts, and none contained a usable analysis step."""


@dataclass(frozen=True)
class ScheduledStep:
    plan: AnalysisPlan
    source: str
    proposal: StudyStep | None = None


def algorithm(step):
    if step.kind == "correlation":
        if step.correlation_method == "spearman":
            return "Spearman 秩相关。先把两个变量转为秩，再计算秩之间的 Pearson 相关。"
        return "Pearson 相关。用协方差除以两个变量标准差的乘积，区间采用 Fisher z 变换。"
    if step.kind == "anova" and step.covariates:
        return "以组别和协变量拟合普通最小二乘模型，用 HC3 协方差进行组别系数的联合 Wald F 检验。"
    if step.direct and step.kind in PREDICTION_METHODS | {"arima", "kmeans", "ordinal"}:
        return METHODS[step.kind].help
    return AUTOMATIC_METHODS.get(step.kind, (METHODS[step.kind].help, ""))[0]


def step_output(step):
    if step.kind == "anova" and step.covariates:
        return "提供组别总体检验、相对参考组的差值及稳健置信区间。"
    if step.direct and step.kind in PREDICTION_METHODS | {"arima", "kmeans", "ordinal"}:
        return ""
    return AUTOMATIC_METHODS.get(step.kind, ("", ""))[1]


def automatic_step_label(step):
    candidates = {
        "arima": "候选比较 · 末值 / 历史漂移 / " + method_path("arima"),
        "ml_logistic": method_path("ml_logistic") + " / " + method_path("ml_forest") + " · 候选比较",
        "ml_forest": method_path("ridge") + " / " + method_path("ml_forest") + " · 候选比较",
    }
    return candidates[step.kind] if not step.direct and step.kind in candidates else method_path(step.kind)


def step_design(step):
    from .manual_parameters import required_sample_type
    return required_sample_type(step.kind)


def step_plan(step, question, book):
    from .analysis_types import categorized_covariates

    unknown = step.settings.keys() - parameter_labels(step.kind).keys()
    if unknown:
        raise ValueError("该方法不使用这些参数：" + "、".join(sorted(unknown)))
    roles = {role: getattr(step, role) for role in FIELD_ROLES}
    comparison = not step.direct
    parameters = dict(
                        categorical_covariates=categorized_covariates(step.covariates, book),
                        correlation_method=step.correlation_method,
                        category_order=step.category_order, primary_term=step.primary_term,
                        horizon=step.horizon,
                        task="regression" if comparison and step.kind == "ml_forest" else "classification",
                        validate_prediction=comparison and step.kind in PREDICTION_METHODS,
                        comparison_logistic_c=step.settings.get("penalty") if comparison and step.kind == "ml_logistic" else None,
                        categorical_predictors=[name for name in step.predictors if variable_type(book.get(name, {})) in CATEGORIES
                                                and comparison and step.kind in PREDICTION_METHODS],
                        validate_clusters=comparison and step.kind == "kmeans",
                        ordered_features=[name for name in step.variables if variable_type(book[name]) == "ordinal"
                                          and comparison and step.kind == "kmeans"],
                        ordered_feature_labels={name: book[name]["value_labels"] for name in step.variables
                                                if comparison and step.kind == "kmeans" and variable_type(book[name]) == "ordinal"
                                                and book[name].get("value_labels")},
                        validate_forecast=comparison and step.kind == "arima",
                        unit=book.get(step.outcome, {}).get("unit") or "未提供", question=question)
    if step.direct and "forecast" in METHODS[step.kind].roles and "horizon" not in step.model_fields_set:
        parameters["horizon"] = AnalysisPlan.model_fields["horizon"].default
    if step.kind in {"pls", "pca", "efa", "factor_analysis"}:
        supported = (len(step.predictors) if step.kind == "pls" else len(step.variables) - int(step.kind in {"efa", "factor_analysis"}))
        parameters["n_components"] = max(1, min(AnalysisPlan.model_fields["n_components"].default, supported))
    parameters.update(step.settings)
    return AnalysisPlan(kind=step.kind, **roles, **parameters, options=step.options)


def step_fields(step):
    fields = [field for role in FIELD_ROLES for value in [getattr(step, role)]
              for field in ([value] if isinstance(value, str) else value or []) if field]
    return list(dict.fromkeys(fields))


def _step_identity(step, book):
    return step.supporting_only, json.dumps(step_plan(step, "", book).model_dump(mode="json"), sort_keys=True)


def _merge_step(steps, step, book):
    identity = _step_identity(step, book)
    existing = steps.get(identity)
    if existing is None:
        steps[identity] = step
    else:
        existing.question_ids = list(dict.fromkeys([*existing.question_ids, *step.question_ids]))
        existing.evidence_ids = list(dict.fromkeys([*existing.evidence_ids, *step.evidence_ids]))


def step_explanation(step, plan):
    kind = step.kind
    required = step_design(step)
    conditions = [DESIGN_LABELS[required] if required != "unknown" else "", PRECONDITIONS.get(kind, ""),
                  (step.preconditions or "").strip()]
    fields = []
    for role in FIELD_ROLES:
        value = getattr(plan, role)
        if value and (role != "outcome" or needs_outcome(kind, plan.variables)):
            label = variable_label(kind, "costs" if role == "cost_variables" else role)
            fields.append(f"{label}：{value if isinstance(value, str) else '、'.join(value)}")
    if kind == "correlation" and plan.predictors:
        fields = [f"变量一：{plan.outcome}", f"变量二：{plan.predictors[0]}"]
    if plan.subject and required == "paired":
        fields.append(f"配对标识：{plan.subject}")

    settings = []
    if kind == "frequency":
        settings.append("逐列计数；有效百分比以该列非缺失记录为分母")
    else:
        settings.append("按所用字段的完整记录计算")
    settings.extend(parameter_captions(plan))
    forecast = " ".join(filter(None, (step_output(step), (step.expectation or "").strip())))
    return [
        ("方法路径", automatic_step_label(step)),
        ("前提条件", " · ".join(filter(None, conditions))),
        ("已检查的数据条件", " ".join(step.data_checks)),
        ("选择原因", step.reason.strip()),
        ("候选方法比较", " ".join(step.alternatives)),
        ("数学模型", algorithm(step)),
        ("变量选取", " · ".join(fields)),
        ("参数配置", " · ".join(settings)),
        ("研究目标", step.purpose.strip()),
        ("效果预估", forecast),
        ("验证与稳健性", step.validation),
        ("解释局限", (step.cautions or "").strip()),
    ]


def validate_study_step(frame, book, step, design, subject):
    method = METHODS[step.kind]
    for role in FIELD_ROLES[1:]:
        role_key = "costs" if role == "cost_variables" else role
        if role_key not in method.roles and getattr(step, role):
            raise ValueError(f"{method.label}不使用「{variable_label(step.kind, role_key)}」。")
    if any(name not in frame or name not in book for name in step_fields(step)):
        raise ValueError("所选字段不存在，请核对数据集中的分析变量。")
    plan = step_plan(step, "", book).model_copy(update={"design": design, "subject": subject if step_design(step) == "paired" else None})
    validate_manual_inputs(plan, frame)
    if plan.kind in {"ml_logistic", "ml_nb"} and plan.task != "classification":
        raise ValueError("此方法只支持分类。")
    if step.kind in GROUP_METHODS and not step.group:
        raise ValueError(f"{method.label}需要分组字段。")
    if step.kind == "correlation" and len(step.predictors) != 1:
        raise ValueError("相关分析需要一个解释变量。")
    if step.kind == "regression" and not step.predictors:
        raise ValueError("线性回归需要至少一个解释变量。")
    if step.kind in PREDICTION_METHODS and not step.predictors:
        raise ValueError("请明确选择在预测时可获得的特征。")
    if step.kind in {"pca", "reliability", "kmeans", "multiple_response"} and len(set(step.variables)) < 2:
        raise ValueError("至少选择两个不同的指标或题项。")
    required = step_design(step)
    if design != "unknown" and required not in ("unknown", design):
        raise ValueError(f"{method.label}要求{DESIGN_LABELS[required]}。")
    if required == "paired" and not subject:
        raise ValueError("配对分析需要受试者 ID。")
    distinct = [field for field in (step.outcome, step.group, *step.predictors, *step.covariates) if field]
    if len(distinct) != len(set(distinct)):
        raise ValueError("主要变量、分组与解释变量必须互不重复。")
    prepared = prepare_variable_data(frame, plan, book, final=False)
    from .special_catalog import SPECIAL
    if step.kind in SPECIAL and not SPECIAL[step.kind].fields:
        return
    if step.kind == "frequency":
        if any(frame[name].nunique(dropna=False) > 200 for name in step.variables or [step.outcome]):
            raise ValueError("频数分析的变量取值过多。")
        return
    sample = prepared[step_fields(step)].replace([np.inf, -np.inf], np.nan).dropna()
    if sample.empty:
        raise ValueError("相关字段没有完整有效记录。")
    if step.kind.startswith("viz_"):
        from .suite import visualization_sample
        visualization_sample(sample, plan)
    if plan.validate_forecast:
        from .suite import regular_calendar
        if not step.time:
            raise ValueError("跨期预测需要实际日期字段。")
        regular_calendar(frame[step.time])
        if len(sample) != len(frame) or len(sample) < 24 + step.horizon * 3 or sample[step.outcome].nunique() < 2:
            raise ValueError(f"该预测跨度为 {step.horizon} 期。至少需要 {24+step.horizon*3} 条连续有效历史观测，才能按同样跨度滚动验证。")
    if plan.validate_clusters and (len(sample) < 60 or any(sample[name].nunique() < 2 for name in step.variables)):
        raise ValueError("自动聚类需要至少 60 条完整记录，且各个画像指标存在变异。")
    if step.kind == "multiple_response" and not sample[step.variables].eq(1).any(axis=None):
        raise ValueError("这些多选题选项没有可统计的选择记录。")
    if step.kind == "ordinal" and not step.direct:
        from .suite import ordinal_design
        levels = sample[step.outcome].value_counts()
        if (not 3 <= len(levels) <= 10 or levels.min() < 5
                or not set(levels.index.astype(str)).issubset(step.category_order)):
            raise ValueError("自动有序模型需要 3–10 个顺序明确的有效类别，每类至少 5 条完整记录。")
        matrix, _, _ = ordinal_design(sample, step_plan(step, "", book))
        if len(sample) < 5 * (matrix.shape[1] + len(levels) - 1):
            raise ValueError("完整样本相对待估参数过少，请减少调整项。")
    if plan.validate_prediction:
        if len(sample) < 40 or sample[step.outcome].nunique() < 2 or frame.duplicated().any():
            raise ValueError("预测验证需要至少 40 条完整记录、结果存在变异且无完全重复记录。")
        if any(sample[name].nunique() < 2 for name in step.predictors):
            raise ValueError("预测特征中含有常量。")
        if step.kind == "ml_logistic" and (sample[step.outcome].nunique() > 30 or sample[step.outcome].value_counts().min() < 8):
            raise ValueError("分层训练与测试需要每个结果类别至少 8 条完整记录，最多 30 类。")
    if step.kind == "normality" and (len(sample) < 3 or sample[step.outcome].nunique() < 2):
        raise ValueError("正态性检验至少需要 3 条有效记录，且数值不能全部相同。")
    if step.kind in GROUP_METHODS:
        groups = sample[step.group].value_counts()
        if not 2 <= len(groups) <= 30:
            raise ValueError("所选分组需要 2–30 个有效类别。")
        if step.kind in {"paired_t", "independent_t"} and len(groups) != 2:
            raise ValueError("t 检验需要两个有效组或条件。")
        if step.kind in {"anova", "independent_t", "nonparametric"} and groups.min() < 3:
            raise ValueError("每组至少需要 3 条有效记录。")
        if step.kind in {"anova", "independent_t"} and not step.covariates:
            if sample.groupby(step.group, observed=True)[step.outcome].nunique().min() < 2:
                raise ValueError("至少一组结果恒定，无法完成 Welch 检验。")
        if step.kind in {"crosstab", "fisher"} and not 2 <= sample[step.outcome].nunique() <= 30:
            raise ValueError("交叉表两个字段均需有 2–30 个有效类别。")
        if step.kind == "fisher" and (len(groups) != 2 or sample[step.outcome].nunique() != 2):
            raise ValueError("Fisher 精确检验使用 2×2 表。")
    if step.kind in {"correlation", "regression"} and (
        len(sample) < 4 or any(sample[name].nunique() < 2 for name in [step.outcome, *step.predictors])
    ):
        raise ValueError("有效记录不足，或分析变量取值恒定。")


def _normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _name_pattern(folded):
    return (r"(?<![a-z0-9_])" if re.match(r"[a-z0-9_]", folded) else "") + re.escape(folded) + (
        r"(?![a-z0-9_])" if re.search(r"[a-z0-9_]$", folded) else "")


def _mentioned(text, columns):
    remaining, matches = _normalized(text), []
    for name in sorted(columns, key=len, reverse=True):
        if not name:
            continue
        match = re.search(_name_pattern(_normalized(name)), remaining)
        if match:
            start, end = match.span()
            matches.append((start, name))
            for item in reversed(list(re.finditer(match.re, remaining))):
                i, j = item.span()
                remaining = remaining[:i] + " " * (j - i) + remaining[j:]
    return [name for _, name in sorted(matches)]


GOAL_LABELS = {"description": "描述", "inference": "关联与推断", "prediction": "预测", "causal": "因果识别"}


def research_goal(question):
    if re.search(r"因果|干预效果|处理效应|反事实|是否导致", question):
        return "causal"
    if re.search(r"预测|分类器|预报|预估|未来|[年月周天]后", question):
        return "prediction"
    if re.search(r"(?:绘制|画|制作|生成).*(?:散点图|雷达图|折线图|箱线图|直方图|热力图|饼图|可视化)", question):
        return "description"
    if re.search(r"聚类|细分客群|人群细分|用户画像|群体画像|主要群体类型|分群", question):
        return "description"
    if re.search(r"描述|分布|构成|占比|频数", question) and not re.search(r"差异|关联|相关|影响|比较|关系|控制", question):
        return "description"
    return "inference"


def category_order(series):
    order = ordered_values(series)
    if order is None:
        return []
    return (pd.DataFrame({"label": series.astype("string"), "order": order}).dropna()
            .drop_duplicates().sort_values("order")["label"].tolist())


def field_family(name, book):
    info = book[name]
    original = str(info.get("original") or name)
    return original.split("__", 1)[0].casefold()


def same_field_family(first, second, book):
    return (field_family(first, book) == field_family(second, book)
            or first.split("__", 1)[0] == second.split("__", 1)[0])


FIELD_ALIASES = (
    (("温度", "气温"), r"温度|气温|^temp(?:erature)?$", "numeric"),
    (("相对湿度",), r"相对湿度|^RH$|^relative[ _-]?humidity$", "numeric"),
    (("湿度",), r"湿度|^RH$|humidity", "numeric"),
    (("降雨", "雨量", "降水"), r"降雨|降水|雨量|^rain(?:fall)?$", "numeric"),
    (("过火面积", "烧毁面积"), r"过火面积|烧毁面积|^area$", "numeric"),
    (("月份", "月分", "分月", "逐月"), r"月份|月分|^month(?:[_ -]?(?:code|label|number))?$", "category"),
    (("星期", "星期几", "周几"), r"星期|周几|^weekday$|^dayofweek$|^day$", "category"),
    (("年龄",), r"年龄|^age(?:[_ -]?(?:band|group))?$", "frequency"),
    (("收入",), r"收入|^income$", "frequency"),
)
MONTH_GROUPING = re.compile(r"(?:按(?:照)?|不同|各(?:个)?)\s*月[份分]|月[份分]\s*(?:分组|着色)|分月|逐月")
CONTEXT_PREFIX = re.compile(r"^(?:当日|当天|本次|本期|客户|受访者|受试者|答卷人)")


def _field_names(frame, book, query=None):
    names = {}
    original_names = {}
    for name in frame:
        info = book[name]
        metadata = tuple(str(info.get(key) or "") for key in ("original", "label"))
        original_names[name] = (name, *metadata)
        if "__" in name:
            continue
        for source in original_names[name]:
            text = re.sub(r"^\s*\d+[.、)）]\s*", "", _normalized(source)).strip(" ？?。")
            shorter = CONTEXT_PREFIX.sub("", text)
            for alias in {text, shorter}:
                if len(alias) >= 2 and alias != _normalized(name):
                    names.setdefault(alias, set()).add(name)
    codes = calendar_code_pairs(frame.columns, book)
    for aliases, pattern, requirement in FIELD_ALIASES:
        for alias in aliases:
            if query is not None and alias not in query:
                continue
            candidates = {name for name, labels in original_names.items() if "__" not in name
                          and (requirement != "category" or name not in codes)
                          and any(re.search(pattern, label, re.I) for label in labels)
                          and eligible(frame[name], book[name], requirement)}
            if candidates:
                names.setdefault(alias, set()).update(candidates)
    for alias, candidates in names.items():
        if candidates.intersection(codes.values()):
            candidates.difference_update(code for code, label in codes.items() if label in candidates)
    exact_names = {}
    for name in frame:
        exact_names.setdefault(_normalized(name), set()).add(name)
    names.update(exact_names)
    return names


def question_fields(direction, frame, book, *, strict=False):
    query = _normalized(direction)
    names = _field_names(frame, book, query)
    # Axis syntax may contain X or Y in datasets where they also name columns.
    text = re.sub(r"(?<![a-z0-9_])[xy](?=\s*轴)", " ", query)
    named = []
    for alias in _mentioned(text, names):
        candidates = names[alias]
        if len(candidates) == 1:
            named.append(next(iter(candidates)))
        elif strict:
            choices = "、".join(name for name in frame if name in candidates)
            raise ValueError(f"「{alias}」可对应多个字段（{choices}），请用完整变量名。")
    if re.search(r"游戏", direction) and re.search(r"最偏爱|偏好|最常玩|喜欢", direction):
        named.extend(name for name in frame if "__" not in name and re.search(r"游戏类型|游戏品类", name)
                     and variable_type(book[name]) in CATEGORIES | {"multiple"})
    return list(dict.fromkeys(named))


METHOD_ALIASES = {
    "pca": ("主成分分析", "PCA"), "reliability": ("Cronbach α", "信度分析"),
    "kmeans": ("K-means", "KMeans"), "dbscan": ("DBSCAN",), "efa": ("EFA",),
    "anova": ("单因素方差分析", "Welch 方差分析"), "independent_t": ("独立样本 t 检验",),
    "paired_t": ("配对样本 t 检验",), "fisher": ("Fisher 精确检验",),
    "arima": ("ARIMA",), "sarima": ("SARIMA",), "viz_qq": ("Q-Q 图", "Q–Q 图", "P-P 图"),
    "logistic": ("二元 Logistic",), "cox": ("Cox 比例风险回归",),
    "robust": ("稳健回归",), "factor_analysis": ("探索性因子分析",),
    "frequency": ("频数统计", "频数分析"), "descriptive": ("描述统计", "描述性统计"),
    "correlation": ("相关分析", "皮尔逊相关", "斯皮尔曼相关", "Pearson", "Spearman"),
    "crosstab": ("交叉表", "列联表"), "multiple_response": ("多选题统计", "多选频数"),
    "viz_hist": ("频率直方图",), "viz_heatmap": ("热图", "相关热图"),
    "viz_box": ("箱形图", "盒须图"), "viz_line": ("折线图",), "viz_roc": ("ROC曲线",),
}
ROLE_TERMS = {
    "outcome": r"主要变量|因变量|结果变量|目标变量|结局变量|因子载荷结果|纵轴(?:\s*[Yy])?|[Yy]\s*轴",
    "group": r"分组变量|着色分组|分组|测量条件|第一(?:个)?因素",
    "batch": r"批次变量|批次|第二(?:个)?因素",
    "predictors": r"自变量|输入变量|输入特征|特征变量|特征|输入|预测评分|横轴(?:\s*[Xx])?|[Xx]\s*轴",
    "covariates": r"协变量|控制变量|调整变量|中介变量|调节变量|第三(?:个)?因素",
    "variables": r"分析变量|评价指标|题项|测量变量|气泡大小",
    "time": r"时间字段|时间变量|时间列", "event": r"事件字段|事件变量|事件列",
    "instruments": r"工具变量", "cost_variables": r"成本型指标|成本指标",
}
GROUP_PHRASES = (
    r"按(?:照)?\s*([^，,、；;。！？]+?)\s*(?:分组|着色|上色|分层|绘制|画|做|比较|统计|汇总|的)",
    r"(?:不同|各(?:个)?)\s*([^，,、；;。！？]+?)\s*(?:的|之间|分组)",
    r"([^，,、；;。！？]+?)\s*(?:作为|用作)\s*(?:分组变量|着色分组)",
)


def requested_methods(direction, frame):
    remaining = _normalized(direction)
    for name in sorted(frame.columns, key=len, reverse=True):
        remaining = re.sub(_name_pattern(_normalized(name)), lambda match: " " * len(match[0]), remaining)
    labels = {}
    generic = {"描述", "频数", "方差", "相关", "信度", "多选题", "连续性", "二分类", "单个率", "平均值",
               "相关系数", "均值差", "比率", "相关性", "统计图"}
    for key, method in METHODS.items():
        names = [method_path(key), key, *METHOD_ALIASES.get(key, ())]
        if method.label not in generic:
            names.append(method.label)
        for name in names:
            labels[name] = key
    matches = _mentioned(remaining, labels)
    return list(dict.fromkeys(labels[match] for match in matches))


def requested_steps(direction, frame):
    methods = requested_methods(direction, frame)
    if not methods:
        return []
    parts = re.split(r"[；;。\n]+|[，,]?\s*(?:然后|接着|再|并且|并)(?=\s*(?:用|使用|按|对|画|做|绘制|计算|检验|采用|预测|比较))",
                     direction)
    sections, pending = [], []
    for part in parts:
        if not part.strip():
            continue
        kinds = requested_methods(part, frame)
        if kinds:
            sections.append((kinds, "；".join([*pending, part])))
            pending.clear()
        elif sections:
            kinds, text = sections[-1]
            sections[-1] = (kinds, f"{text}；{part}")
        else:
            pending.append(part)
    return [(kind, text) for kinds, text in sections for kind in kinds]


def explicit_settings(kind, direction, task):
    direction = unicodedata.normalize("NFKC", direction)
    labels = parameter_labels(kind)
    options = {spec.key: spec for spec in method_options(kind, task)}
    aliases = {"n_estimators": ("决策树数量", "树数量"), "max_depth": ("最大深度",),
               "alpha": ("显著性水平", "α"), "test_fraction": ("测试比例",),
               "n_components": ("分簇数",), "horizon": ("预测跨度",),
               "linkage": ("联接方式", "连接方式", "链接方法"),
               "bins": ("分箱数", "箱数", "组距数量"), "seed": ("种子",),
               "test_value": ("参考值", "检验值"), "correlation_method": ("相关系数类型",)}

    def extract(key, label, *, array=False):
        terms = sorted({key, label, *aliases.get(key, ())}, key=len, reverse=True)
        matcher = "|".join(map(re.escape, terms))
        boundary = r",\s*(?:[A-Za-z][A-Za-z0-9_ ]*|[\u3400-\u9fff]{2,16}|α)\s*[:=]"
        value = r"([^;。\n]+?)(?=" + boundary + r"|[;。\n]|$)" if array else r"(?:「([^」]+)」|([^,;。\s]+))"
        matches = list(re.finditer(r"(?:" + matcher + r")\s*(?:设为|设置为|取|为|[:=])\s*" + value, direction, re.I))
        values = [next(part for part in match.groups() if part is not None).strip() for match in matches]
        if len(set(values)) > 1:
            raise ValueError(f"「{label}」给出了多个不同值，请在本条方向中确认一个。")
        return values[0] if values else None

    settings, advanced = {}, {}
    for key, label in labels.items():
        list_field = key in {"weights", "order", "category_order"}
        value = extract(key, label, array=list_field)
        if value is not None:
            if list_field:
                value = [part.strip(" （）()[]「」") for part in re.split(r"[,，、]", value) if part.strip()]
            elif key == "test_fraction" and value.endswith("%"):
                value = float(value[:-1]) / 100
            elif key == "task":
                value = {"分类": "classification", "回归": "regression"}.get(value, value)
            elif key == "correlation_method":
                value = {"皮尔逊": "pearson", "斯皮尔曼": "spearman"}.get(value, value.lower())
            settings[key] = value
    for key, spec in options.items():
        value = extract(key, spec.label)
        if value is None:
            continue
        if spec.choices:
            choices = {str(code).casefold(): code for code, _ in spec.choices}
            choices.update({label: code for code, label in spec.choices})
            advanced[key] = choices.get(value.casefold(), value)
        elif spec.text:
            advanced[key] = value
        elif spec.nullable and value in {"自动", "不限", "none", "None"}:
            advanced[key] = None
        else:
            try:
                advanced[key] = int(value) if isinstance(spec.bounds[0], int) else float(value)
            except ValueError as exc:
                raise ValueError(f"「{spec.label}」需要数值，请核对「{value}」。") from exc
    known = {term.casefold() for key, label in [*labels.items(), *((key, spec.label) for key, spec in options.items())]
             for term in (key, label, *aliases.get(key, ()))}
    for match in re.finditer(r"(?:^|[；;，,。])\s*([A-Za-z][A-Za-z0-9_ ]*|[\u3400-\u9fff]{2,16}|α)\s*[:：=＝]", direction):
        term = match[1].strip()
        if (term.casefold() not in known and not any(re.fullmatch(pattern, term) for pattern in ROLE_TERMS.values())):
            raise ValueError(f"该方法没有「{term}」设置，请核对自主分析中的参数名称。")
    return settings, advanced


def explicit_study_step(kind, direction, frame, book, key):
    roles = set(METHODS[kind].roles)
    is_xy = kind in XY_METHODS
    named = question_fields(direction, frame, book, strict=True)
    found = list(re.finditer(r"(?P<role>" + "|".join(
        f"(?P<{role}>{pattern})" for role, pattern in ROLE_TERMS.items()) + r")\s*(?:选用|设为|使用|为|是|用|[:：=＝])\s*", direction))
    assigned = {}
    for index, match in enumerate(found):
        role = next(role for role in ROLE_TERMS if match[role] is not None)
        end = found[index + 1].start() if index + 1 < len(found) else len(direction)
        _, maximum = selection_limits(kind, role)
        separators = (r"[；;。！!？?]|[，,、]\s*(?=" + GROUP_PHRASES[0] + r")"
                      r"|[，,、]\s*(?=[^，,、；;。！？]+?\s*[:：=＝])")
        if maximum == 1:
            separators += r"|[，,]"
        value = re.split(separators, direction[match.end():end], maxsplit=1)[0]
        assigned[role] = question_fields(value, frame, book, strict=True)
    for role, pattern in ROLE_TERMS.items():
        if role not in assigned and (match := re.search(r"以([^，,、；;。]+?)\s*(?:为|作为|用作)(?:" + pattern + ")", direction)):
            assigned[role] = question_fields(match[1], frame, book, strict=True)
    if "group" not in assigned:
        for index, pattern in enumerate(GROUP_PHRASES):
            match = re.search(pattern, direction)
            if match:
                candidates = question_fields(match[1], frame, book, strict=True)
                if candidates or index == 0 or re.search(r"分组|着色|上色|分层", match[0]):
                    if not candidates:
                        raise ValueError(f"没有找到用于分组的「{match[1].strip()}」，请核对字段名称。")
                    assigned["group"] = candidates
                    break
        if "group" not in assigned and MONTH_GROUPING.search(direction):
            assigned["group"] = question_fields("月份", frame, book, strict=True)
    for role in assigned:
        if role == "outcome":
            if not needs_outcome(kind) and assigned[role]:
                raise ValueError("这个方法请使用「分析变量」配置。")
        elif ("costs" if role == "cost_variables" else role) not in roles:
            raise ValueError(f"该方法没有「{variable_label(kind, 'costs' if role == 'cost_variables' else role)}」设置。")
    if is_xy:
        axis_fields = [name for name in named if eligible(frame[name], book[name], "numeric")
                       and name not in assigned.get("group", []) + assigned.get("variables", [])]
        explicit_axes = {role for role in ("outcome", "predictors") if role in assigned}
        if kind == "viz_bubble" and "variables" not in assigned and len(axis_fields) == 3 and not explicit_axes:
            assigned["variables"] = [axis_fields.pop()]
        if not explicit_axes:
            if len(axis_fields) != 2:
                raise ValueError(f"{METHODS[kind].label}需要两个数值轴，请明确指定横轴 X 和纵轴 Y。")
            assigned["predictors"], assigned["outcome"] = [axis_fields[0]], [axis_fields[1]]
        elif len(explicit_axes) == 1:
            axis = next(iter(explicit_axes))
            spare = [name for name in axis_fields if name not in assigned[axis]]
            if len(spare) != 1:
                raise ValueError("请明确指定另一个坐标轴所用的数值字段。")
            assigned["outcome" if axis == "predictors" else "predictors"] = spare
    predictive = re.search(r"(?:仅使用|仅用|使用|根据|用)(.+?)(?:预测|解释)([^，,；;。]+)", direction)
    if predictive and "predictors" in roles:
        assigned.setdefault("predictors", question_fields(predictive[1], frame, book, strict=True))
        assigned.setdefault("outcome", question_fields(predictive[2], frame, book, strict=True))
    if "predictors" in roles and "outcome" not in assigned:
        effect = re.search(r"([^，,；;。]+?)对([^，,；;。]+?)(?:的(?:条件|高分位|低分位|影响|关联)|有何影响)", direction)
        if effect:
            exposure = question_fields(effect[1], frame, book, strict=True)
            outcome = question_fields(effect[2], frame, book, strict=True)
            if exposure and len(outcome) == 1:
                assigned["outcome"] = outcome
                assigned.setdefault("predictors", exposure)
    if kind.startswith("ml_") and "outcome" not in assigned:
        if target := re.search(r"预测\s*([^，,；;。]+)[，,；;]", direction):
            assigned["outcome"] = question_fields(target[1], frame, book, strict=True)
    eligible_outcomes = assigned.get("outcome") or named
    task = "classification"
    if kind.startswith("ml_") and kind not in {"ml_logistic", "ml_nb"} and (
        "回归" in direction or eligible_outcomes and eligible(frame[eligible_outcomes[0]], book[eligible_outcomes[0]], "numeric")
    ):
        task = "regression"
    settings, _ = explicit_settings(kind, direction, task)
    task = settings.get("task", task)
    settings, options = explicit_settings(kind, direction, task)
    if "task" in roles:
        settings["task"] = task
    correlation = str(settings.get("correlation_method", "spearman" if re.search(r"spearman|斯皮尔曼|秩相关", direction, re.I) else "pearson"))
    if "corr" in roles:
        settings.setdefault("correlation_method", correlation)
    paired_role = ("predictors" if kind in {"correlation", "retest", "bland_altman"} else
                   "group" if kind in {"crosstab", "fisher", "medical_chi", "mcnemar", "odds_ratio", "kappa", "correspondence"} else None)
    if paired_role and len(named) == 2 and all(role not in assigned for role in ("outcome", paired_role)):
        assigned["outcome"], assigned[paired_role] = [named[0]], [named[1]]
    if forecast_request(direction) and kind.startswith("ml_"):
        raise ValueError("该方法的独立样本留出不能验证跨期外推，请指定可按时间验证的方案。")
    fields = {}
    reserved = {name for names in assigned.values() for name in names}
    for role in ("outcome", "group", "batch", "time", "event", "predictors", "covariates", "instruments", "variables", "cost_variables"):
        role_key = "costs" if role == "cost_variables" else role
        if role == "outcome" and (not needs_outcome(kind) or kind in {"frequency", "descriptive", "classified_summary"}):
            continue
        if role != "outcome" and role_key not in roles:
            continue
        minimum, maximum = selection_limits(kind, role_key)
        if role == "time" and forecast_request(direction) and "forecast" in roles:
            minimum = 1
        requirement = role_requirement(kind, role, task=task, correlation=correlation)
        free = [name for name in named if name not in reserved or (role == "variables" and name in assigned.get("cost_variables", []))]
        pool = assigned.get(role)
        if pool is None:
            pool = [name for name in free if eligible(frame[name], book[name], requirement)]
            if minimum == 0 and (role not in {"time", "group"} or len(pool) != 1):
                pool = []
        if role in assigned and maximum == 1 and len(pool) != 1:
            raise ValueError(f"请为「{variable_label(kind, role_key)}」指定一个字段。")
        if maximum == 1 and role in {"outcome", "group", "batch", "event", "time"} and len(pool) > 1:
            raise ValueError(f"「{variable_label(kind, role_key)}」有多个候选字段（{'、'.join(pool)}），请明确指定。")
        if role in assigned and maximum is not None and len(pool) > maximum:
            raise ValueError(f"「{variable_label(kind, role_key)}」最多接受 {maximum} 项。")
        chosen = pool[:maximum] if maximum is not None else pool
        if len(chosen) < minimum:
            raise ValueError(f"请明确指定「{variable_label(kind, role_key)}」所需的字段。")
        reserved.update(chosen)
        if chosen:
            fields[role] = chosen[0] if maximum == 1 and role not in {"predictors", "covariates", "variables"} else chosen
    covered = {name for value in fields.values() for name in ([value] if isinstance(value, str) else value)}
    parameter_fields = {name for value in settings.values() if isinstance(value, str)
                        for name in question_fields(value, frame, book)}
    if unused := [name for name in named if name not in covered and name not in parameter_fields]:
        raise ValueError(f"「{'、'.join(unused)}」还没有对应角色，请确认它们应怎样使用。")
    if "forecast" in roles and forecast_request(direction):
        from .suite import regular_calendar
        calendar = regular_calendar(frame[fields["time"]])
        if "horizon" not in settings:
            settings["horizon"] = forecast_span(direction, calendar)
    return StudyStep(kind=kind, **fields, direct=True, settings=settings, options=options, question_ids=[key],
                     purpose=direction, reason="采用研究方向指定的方法，按该方法的字段角色与参数规则校验。")


def wants_segments(direction):
    return bool(re.search(r"聚类|细分客群|人群细分|用户画像|群体画像|主要群体类型|分群", direction))


def forecast_request(direction):
    return bool(re.search(r"未来|将来|下一[期年季周月]|[年月周天期日季]后|时序|时间序列|滚动预测", direction))


def segment_fields(direction, frame, book, named):
    fields = [name for name in named if eligible(frame[name], book[name], "rank") and frame[name].nunique() > 1]
    if not fields and re.search(r"游戏|玩家", direction):
        fields = [name for name in frame if "__" not in name and re.search(r"游戏.*(?:时长|年限|支出|频率)", name)
                  and eligible(frame[name], book[name], "rank") and frame[name].nunique() > 1]
    return fields


def forecast_span(direction, calendar):
    span = r"([0-9]+|[一二两三四五六七八九十]+)\s*(?:个)?(年|季度|月|周|天|日|期)"
    match = re.search(r"(?:未来|将来|往后|接下来|预测|预报)\s*" + span, direction) or re.search(span + r"(?:之)?后", direction)
    if match:
        value, unit = match.groups()
        if value.isdecimal():
            count = int(value)
        else:
            digits = dict(zip("一二三四五六七八九", range(1, 10))) | {"两": 2}
            if "十" in value:
                tens, _, ones = value.partition("十")
                count = 10 * digits.get(tens, 1) + digits.get(ones, 0)
            else:
                count = digits.get(value, 0)
    else:
        next_period = re.search(r"下(?:一)?(年|季度|月|周|天|日|期)", direction)
        if next_period is None:
            raise ValueError("请明确预测跨度，例如未来 3 个月。")
        count, unit = 1, next_period[1]
    if unit == "期":
        steps = count
    else:
        from pandas.tseries.frequencies import to_offset
        offset = to_offset(calendar.freq)
        basis = {"年": 12, "季度": 3, "月": 1, "周": 7, "天": 1, "日": 1}
        code = offset.rule_code
        period = (12 if code.startswith(("YS", "YE")) else 3 if code.startswith(("QS", "QE")) else
                  1 if code in {"MS", "ME"} else 7 if code.startswith("W-") else 1 if code == "D" else 0)
        month_based = code.startswith(("YS", "YE", "QS", "QE")) or code in {"MS", "ME"}
        if not period or month_based != (unit in {"年", "季度", "月"}):
            raise ValueError("预测跨度与历史数据频率不能可靠换算，请使用该序列的周期单位。")
        steps, remainder = divmod(count * basis[unit], period * offset.n)
        if remainder:
            raise ValueError("预测跨度不是历史数据间隔的整倍数。")
    if not 1 <= steps <= 100:
        raise ValueError("自动预测跨度支持 1–100 个完整周期。")
    return steps


def current_scope_steps(frame, book, direction, named, key, supporting):
    steps = []
    if wants_segments(direction):
        features = segment_fields(direction, frame, book, named)
        if len(features) >= 2:
            steps.append(StudyStep(kind="kmeans", outcome=features[0], variables=features, question_ids=[key],
                                   supporting_only=supporting, purpose="识别当前样本中可重复的行为画像。",
                                   reason="聚类特征来自有实际含义的行为或测量指标，候选簇数由区分度与稳定性筛选。",
                                   cautions="簇随特征选取和样本而变，仅用于当前数据中的探索。"))
    for name in named:
        if variable_type(book[name]) != "multiple":
            continue
        flags = [column for column in frame if column.startswith(name + "__") and eligible(frame[column], book[column], "flag")]
        if len(flags) >= 2:
            steps.append(StudyStep(kind="multiple_response", outcome=name, variables=flags, question_ids=[key],
                                   supporting_only=supporting, purpose=f"排序当前样本对「{name}」各选项的选择比例。",
                                   reason="按本题有效作答者为分母汇总各选项。单个玩家可贡献多项选择。",
                                   cautions="选得最多的选项反映当前样本的多选频次，无法识别个人首选或三年后的排行。"))
    return steps


def selection_context(frame, book, directions, design, evidence=()):
    if directions:
        return directions, False
    if design != "independent":
        return [], False
    outcomes = [name for name in frame if re.search(r"时长|花费|支出|消费金额|复购频率|到访频率", name)
                and variable_type(book[name]) == "ordinal" and 3 <= frame[name].nunique() <= 10
                and category_order(frame[name])]
    questions = []
    for outcome in outcomes[:2]:
        context = r"消费.*风险|消费态度|购买意愿" if re.search(r"花费|支出|金额", outcome) else r"情感投入|行为动机|参与动机"
        exposure = next((name for pattern in (context, r"情感投入|接触年限|使用年限|满意度|风险认同")
                         for name in frame if re.search(pattern, name) and not same_field_family(outcome, name, book)
                         and eligible(frame[name], book[name], "adjustment")
                         and 2 <= frame[name].nunique() <= 12), None)
        if exposure:
            questions.append(f"「{exposure}」与「{outcome}」是否相关？调整可用的基本人口特征后，关联如何？")
    if questions:
        preference = next((name for name in frame if variable_type(book[name]) == "multiple"
                           and re.search(r"游戏类型|游戏品类", name)), None)
        if preference:
            questions.append(f"当前问卷中的「{preference}」各选项被选择的比例如何？")
            if len(segment_fields("游戏玩家分群", frame, book, [])) >= 2:
                questions.append("当前游戏玩家能否依据游戏时长、接触年限与支出形成稳定的行为分群？")
    if not questions:
        seen = set()
        numeric_pairs = []
        for fact in evidence:
            fields = fact.get("fields", [])
            if len(fields) != 2 or any(name not in frame for name in fields):
                continue
            first, second = fields
            pair = frozenset(fields)
            if pair in seen or same_field_family(first, second, book):
                continue
            if fact.get("kind") == "groups" and eligible(frame[first], book[first], "category") and eligible(frame[second], book[second], "numeric"):
                questions.append(f"比较「{first}」各组的「{second}」分布和中位数差异。")
            elif fact.get("kind") == "association" and all(eligible(frame[name], book[name], "rank") for name in fields):
                if all(eligible(frame[name], book[name], "numeric") for name in fields):
                    numeric_pairs.append((first, second))
                if len(questions) < 3:
                    questions.append(f"「{first}」与「{second}」的秩关联有多强？")
            else:
                continue
            seen.add(pair)
        # A triangle of observed associations supports a conditional comparison.
        # Pairwise evidence alone does not make the third field a causal confounder.
        neighbors = {}
        for first, second in numeric_pairs:
            neighbors.setdefault(first, set()).add(second)
            neighbors.setdefault(second, set()).add(first)
        for first, second in numeric_pairs:
            controls = neighbors[first] & neighbors[second]
            control = next((name for name in frame if name in controls and all(
                not same_field_family(name, field, book) for field in (first, second))), None)
            if control:
                questions = questions[:2] + [f"控制「{control}」后，「{first}」和「{second}」是否仍有线性关联？"]
                break
        questions = questions[:3]
    return questions, bool(questions)


def analysis_assessment(frame, book, questions, design, subject, *, suggested=False):
    roles = pd.Series([variable_type(book[name]) for name in frame]).value_counts()
    labels = {"numeric": "数值", "duration": "时长", "ordinal": "定序", "binary": "二分类",
              "nominal": "定类", "text": "文本", "identifier": "标识", "multiple": "多选", "datetime": "日期时间"}
    types = "、".join(f"{labels.get(key, '其他')} {count} 列" for key, count in roles.items())
    goals = "、".join(dict.fromkeys(GOAL_LABELS[research_goal(q)] for q in questions)) or "探索性描述与关联"
    intro = "按结果变量的测量尺度和字段含义提出探索问题。" if suggested else ""
    independence = f"样本类型为{DESIGN_LABELS[design]}。"
    if subject in frame:
        independence += (f"所选标识缺失 {frame[subject].isna().sum():,} 条，重复出现 "
                         f"{frame[subject].duplicated().sum():,} 条。")
    else:
        independence += "目前未用对象标识核验独立性，抽样和重复测量情况仍须结合研究设计确认。"
    return [f"研究目标：{goals}。{intro}",
            (f"数据体检：{len(frame):,} 条记录、{len(frame.columns):,} 个字段（{types}）。"
             f"缺失单元格 {frame.isna().sum().sum():,} 个，完全重复记录 {frame.duplicated().sum():,} 条。"),
            independence,
            "模型规划使用字段信息、汇总检查与认可的证据。统计计算及逐行数据保存在本机，复现包保存计划、软件版本和适用的随机种子。"]


def audit_step(frame, book, step, design, subject):
    if step.kind == "ordinal":
        primary = step.primary_term if step.primary_term in step.predictors + step.covariates else None
        if not step.direct:
            primary = primary or next(iter((*step.predictors, *step.covariates)), None)
        levels = step.category_order or category_order(frame[step.outcome])
        step = step.model_copy(update={"category_order": levels, "primary_term": primary})
    if step.kind == "crosstab" and step.group and not step.direct:
        observed = pd.crosstab(frame[step.group], frame[step.outcome])
        if observed.shape == (2, 2) and (expected_freq(observed) < 5).any():
            step = step.model_copy(update={"kind": "fisher", "expectation": None,
                                          "reason": "2×2 表存在小于 5 的期望频数，采用 Fisher 精确概率。"})
    validate_study_step(frame, book, step, design, subject)
    fields = step_fields(step)
    data = prepare_variable_data(frame, step_plan(step, "", book), book, final=False)
    sample = data[fields].replace([np.inf, -np.inf], np.nan).dropna()
    checks = []
    from .special_catalog import SPECIAL
    if step.kind in SPECIAL and not SPECIAL[step.kind].fields:
        checks.append("此方法按设计参数计算，不使用观测记录。")
    elif step.kind == "frequency":
        checks.append("各列有效数：" + "、".join(f"{column} {data[column].notna().sum():,} 条" for column in fields[:6]) + "。")
    else:
        checks.append(f"所用字段共有 {len(sample):,}/{len(frame):,} 条完整记录，排除 {len(frame)-len(sample):,} 条。")
    if step.group:
        sizes = sample[step.group].value_counts()
        if not sizes.empty:
            checks.append(f"分组共 {len(sizes)} 类，观测组样本量 {sizes.min():,}–{sizes.max():,}。")
    if step.kind in {"crosstab", "fisher"}:
        expected = expected_freq(pd.crosstab(sample[step.group], sample[step.outcome]))
        fraction = float((expected < 5).mean())
        checks.append(f"最小期望频数 {expected.min():.2f}，小于 5 的单元格占 {fraction:.1%}。")
        if step.kind == "crosstab" and ((expected < 1).any() or fraction > .2):
            raise ValueError("列联表过稀疏，卡方近似未经支持。请先按领域依据定义类别，或仅汇报构成。")
    if step.outcome and needs_outcome(step.kind, step.variables) and eligible(data[step.outcome], book[step.outcome], "numeric"):
        values = sample[step.outcome]
        if len(values) >= 4:
            low, high = values.quantile([.25, .75])
            iqr = high - low
            extreme = int((values.lt(low - 1.5 * iqr) | values.gt(high + 1.5 * iqr)).sum())
            checks.append(f"结果中位数 {values.median():.4g}，中间 50% 为 {low:.4g}–{high:.4g}。")
            if iqr > 0:
                checks.append(f"有 {extreme:,} 条位于 1.5 倍四分位距外，保留供敏感性检查。")
            zeros = int(values.eq(0).sum())
            if zeros:
                checks.append(f"结果零值 {zeros:,} 条（{zeros / len(values):.1%}）。")
    alternatives, validation = step.alternatives, step.validation
    if step.kind == "ordinal" and not step.direct:
        from .suite import ordinal_design
        matrix, _, _ = ordinal_design(sample, step_plan(step, "", book))
        sizes = sample[step.outcome].value_counts()
        checks.append(f"结果有 {len(sizes)} 个有序类别，每类 {sizes.min():,}–{sizes.max():,} 条。解释项编码后 {matrix.shape[1]} 列，含常数的矩阵满秩。")
        if step.primary_term and step.primary_term in step_plan(step, "", book).categorical_covariates:
            coverage = pd.crosstab(sample[step.primary_term], sample[step.outcome])
            empty = int(coverage.eq(0).sum().sum())
            checks.append(f"主要解释项与结果的交叉表有 {coverage.size} 格，其中空格 {empty} 格。")
            if empty:
                checks.append("空格提示部分对照可能不稳定，执行时继续检查累计分界的分离与收敛。")
        alternatives = ["频数和秩检验可作分布与粗关联参照；调整比较需要允许协变量进入的模型。",
                        "线性回归需要为这些类别赋予可度量的间距。多项 Logit 可放宽共同效应约束，但会增加参数并弃用自然顺序。"]
        validation = "使用同一完整样本比较未调整与调整估计。拟合后分别诊断每个累计分界，检查比例优势是否存在明显冲突。"
    elif step.kind in PREDICTION_METHODS and not step.direct:
        alternatives = (["多数类为基线，在训练内比较正则化 Logit 和受限深度的随机森林。"]
                        if step.kind == "ml_logistic" else
                        ["训练集中位数为基线。先考虑带正则化的线性模型，再比较浅层森林能否改善训练内验证误差。"])
        validation = "先固定留出集。仅在训练集交叉验证并拟合预处理，最终与同一留出集上的简单基线比较。"
    elif step.kind in {"crosstab", "fisher"}:
        alternatives = ["2×2 稀疏表选择 Fisher；类别数更多时，卡方近似须通过期望频数检查。"]
    elif step.kind in {"nonparametric", "anova", "independent_t"}:
        alternatives = ["均值差对应 Welch；以秩检验比较有序结果或分布。组内中位数与分布形状帮助解释秩差。"]
    elif step.kind == "correlation":
        alternatives = ["Spearman 适合有序量尺或单调关联。Pearson 用于有意义的数值间距及线性关联。"]
    elif step.kind == "regression":
        validation = "检视拟合值与残差、与拟合程度相关的偏差及影响点。HC3 推断仍依赖均值模型和观测设计。"
    elif step.kind == "arima" and not step.direct:
        alternatives = ["比较末值、历史漂移和 ARIMA(1,1,0)。"]
        validation = "使用限制在起点前的数据估计并按同样跨度滚动验证。单独留出最后一段衡量误差。"
    elif step.kind == "kmeans" and not step.direct:
        alternatives = ["既有类别可以直接列表；需要识别未知画像时，以有序或数值特征尝试聚类。"]
        validation = "比较簇数、轮廓系数、最小簇规模和重抽样调整兰德指数，条件不足时只报告诊断。"
    return step.model_copy(update={"data_checks": checks, "alternatives": alternatives, "validation": validation})


def focused_steps(frame, book, direction, question_id):
    named = question_fields(direction, frame, book)
    goal = research_goal(direction)
    if goal == "prediction":
        if forecast_request(direction):
            from .suite import regular_calendar
            dates = [name for name in frame if pd.api.types.is_datetime64_any_dtype(frame[name])]
            selected_dates = [name for name in dates if name in named] or dates
            values = [name for name in named if eligible(frame[name], book[name], "numeric")]
            if len(values) != 1 or len(selected_dates) != 1 or wants_segments(direction):
                raise ValueError("跨期预测需要一项明确的数值结果和连续、同口径的多期历史记录。预测玩家构成和类型排行时，还需要可比较的历期类别占比或追踪数据。现有数据仅支持相关基线。")
            time = selected_dates[0]
            horizon = forecast_span(direction, regular_calendar(frame[time]))
            return [StudyStep(kind="arima", outcome=values[0], time=time, horizon=horizon, purpose=direction,
                              question_ids=[question_id], reason="使用按时间排列的真实历史观测，按请求跨度比较预测候选和末值基线。",
                              cautions="结果依赖历史模式延续。外部冲击和制度变化仍需另行评估。")]
        # Automatic random splitting assumes prospectively available inputs and independent observations.
        match = re.search(r"(?:仅使用|仅用|使用|根据|用)(.+?)预测(.+)", direction)
        outcome_first = re.search(r"预测(.+?)[，,，。；;]\s*(?:特征(?:为|用)|输入(?:为|用)|(?:仅)?用|使用|根据)(.+)", direction)
        if not (match or outcome_first) or re.search(r"纵向|重复测量|同一对象", direction):
            raise ValueError("预测需明确结果和预测时已有的输入，例如“仅用年龄和基线评分预测结果”。时序或重复观测需另设验证划分。")
        predictors_text, outcome_text = match.groups() if match else (outcome_first[2], outcome_first[1])
        outcomes = question_fields(outcome_text, frame, book)
        if len(outcomes) != 1:
            raise ValueError("预测需要唯一且明确的结果字段。")
        outcome = outcomes[0]
        predictors = question_fields(predictors_text, frame, book)
        if not predictors or any(same_field_family(name, outcome, book) for name in predictors):
            raise ValueError("预测输入需明确并独立于结果及其派生字段。")
        numeric_target = eligible(frame[outcome], book[outcome], "numeric")
        kind = "ml_forest" if numeric_target else "ml_logistic"
        task = "regression" if numeric_target else "classification"
        settings, options = explicit_settings(kind, direction, task)
        if "task" in settings and settings["task"] != task:
            raise ValueError("指定任务与结果变量的测量尺度不一致，请确认目标或变量类型。")
        return [StudyStep(kind=kind, settings=settings, options=options,
                          outcome=outcome, predictors=predictors, purpose=direction, question_ids=[question_id],
                          reason="按用户明确指定的待预测结果与可用输入构建训练与留出测试。",
                          cautions="请核实所有输入在真实预测时点已可获得。部署、泛化和业务阈值需外部验证。")]
    if goal != "inference":
        return []
    controls = re.search(r"(?:控制|调整|扣除)([^，,；;。？]*?)(?:之后|以后|后|[，,；;])", direction)
    if controls and re.search(r"相关|关联", direction):
        adjustment = question_fields(controls[1], frame, book)
        pair = [name for name in named if name not in adjustment]
        if len(pair) == 2 and adjustment and all(eligible(frame[n], book[n], "numeric") for n in named):
            sample = frame[named].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(sample) <= len(adjustment) + 3 or sample.nunique().min() < 2:
                raise ValueError("完整样本或字段变异不足以估计调整后的相关。")
            control_matrix = np.column_stack([np.ones(len(sample)), sample[adjustment]])
            if np.linalg.matrix_rank(control_matrix) != control_matrix.shape[1]:
                raise ValueError("调整变量线性相关，无法区分各自的作用。")
            return [StudyStep(kind="partial_corr", outcome=pair[0], predictors=[pair[1]],
                              covariates=adjustment, direct=True, question_ids=[question_id], purpose=direction,
                              reason=f"对两个指标分别扣除「{'、'.join(adjustment)}」的线性关联，再比较残差。",
                              alternatives=["普通相关会混入已明确要求控制的变量；偏相关直接对应调整后的线性关联。"],
                              validation="核对控制后的残差是否仍有变化，并检查离群记录对关联的影响。")]
    if len(named) == 2 and re.search(r"一致性|一致程度|测量误差", direction) and not re.search(r"内部一致性|量表", direction):
        first, second = named
        if all(eligible(frame[name], book[name], "numeric") for name in named):
            return [StudyStep(kind="bland_altman", outcome=first, predictors=[second], direct=True,
                              purpose=direction, question_ids=[question_id],
                              reason="两列数值测量可用配对差值评估一致性。须确认每行来自同一对象。")]
        if all(eligible(frame[name], book[name], "category") for name in named):
            return [StudyStep(kind="kappa", outcome=first, group=second, direct=True,
                              purpose=direction, question_ids=[question_id],
                              reason="两列类别评定可用 Kappa 估计扣除偶然一致后的符合程度。须核对两列编码。")]
    ordinal_outcomes = [name for name in named if variable_type(book[name]) == "ordinal"
                        and category_order(frame[name]) and frame[name].nunique() >= 3]
    outcomes = [name for name in ordinal_outcomes if re.search(r"时长|支出|花费|频率|金额|结果", name)]
    if not outcomes:
        match = re.search(r"(?:解释|关联于|对)(.+?)(?:的关系|的影响|进行回归|调整|[，。？]|$)", direction)
        outcomes = [name for name in _mentioned(match[1], frame.columns) if name in ordinal_outcomes] if match else []
    if not outcomes or len(named) < 2:
        return []
    other = [name for name in named if not any(same_field_family(name, outcome, book) for outcome in outcomes)
             and eligible(frame[name], book[name], "adjustment") and frame[name].nunique() > 1]
    if not other:
        return []
    main_text = re.split(r"控制|调整|校正|纳入协变量", direction, maxsplit=1)[0]
    primary_fields = [name for name in _mentioned(main_text, frame.columns) if name in other] or other[:1]
    controls = [name for name in other if name not in primary_fields]
    if re.search(r"基本人口|人口特征|人口学", direction):
        for name in frame:
            if (re.fullmatch(r"年龄(段|组)?|性别|(?:月)?(?:可支配)?收入(?:段|组)?", name)
                    and not any(same_field_family(name, field, book) for field in (*outcomes, *primary_fields, *controls))
                    and eligible(frame[name], book[name], "adjustment") and frame[name].nunique() > 1):
                controls.append(name)
    exposure = primary_fields[0]
    return [
        StudyStep(kind="ordinal", outcome=outcome, covariates=[exposure, *controls, *primary_fields[1:]],
                  primary_term=exposure, purpose=f"评估「{exposure}」与「{outcome}」的关联。",
                  question_ids=[question_id],
                  reason="把分档结果按原顺序建模，并用明确指定的调整项估计条件关联。",
                  cautions="横截面关联受抽样、遗漏因素和测量时点限制。各探索问题之间未合并控制多重比较。")
        for outcome in outcomes
    ]


def configure_candidate(step, direction, frame, book):
    """Set only identifiable parameters; explicit settings take precedence."""
    sample = frame[step_fields(step)].replace([np.inf, -np.inf], np.nan).dropna()
    if step.kind in {"latent_lpa", "latent_lca"}:
        counts = sample[step.variables].nunique()
        categorical = step.kind == "latent_lca"
        if (counts < 2).any() or (categorical and (counts > 10).any()):
            raise ValueError("各指标必须有变异，类别指标每列须有 2–10 类。")
        per_class = int((counts - 1).sum()) if categorical else 2 * len(counts)
        # A planning cap for an exploratory mixture, not a test of identifiability.
        cap = min(8, max(2, len(sample) // (5 * (1 + per_class))))
        limit = step.options.setdefault("max_classes", cap)
        if not 30 + 2 * limit <= len(sample) <= 20000:
            raise ValueError(f"比较到 {limit} 类需要 {30 + 2 * limit}–20,000 条完整记录。")
        step.reason += f" 当前有 {len(sample)} 条完整记录、{len(counts)} 个指标，从单一群体基线比较到 {limit} 类。"
        step.alternatives = ["连续指标可用潜在剖面，类别指标可用潜在类别；两者均可估计归属概率。K-means 提供距离分群。"]
        step.validation = "比较收敛候选的 BIC，同时查看小群人数及个体归属概率；允许单一群体胜出。"
    elif step.kind in {"levene", "two_sample_ks"}:
        counts = sample.groupby(step.group, observed=True).size()
        if not 2 <= len(counts) <= 30 or counts.min() < 3 or step.kind == "two_sample_ks" and len(counts) != 2:
            raise ValueError("需有效分组且每组至少 3 条；整体分布的两样本比较限两组。")
        if step.kind == "levene":
            step.options.setdefault("center", "median")
        step.alternatives = ["Levene 检验针对组间离散程度，Welch 检验针对均值，两样本 KS 比较整体分布。"]
    elif step.kind == "quantile":
        match = re.search(r"(?:(?<![a-zA-Z])[Pp]\s*(\d{1,2})(?!\d)|第\s*(\d{1,2})\s*百分位)", direction)
        if match:
            step.settings["quantile"] = int(match[1] or match[2]) / 100
        if "quantile" not in step.settings and re.search("高分位|低分位", direction):
            raise ValueError("请明确希望解释哪个分位点，例如 P90。")
        q = float(step.settings.setdefault("quantile", 0.5))
        tail = len(sample) * min(q, 1-q)
        if tail < len(step.predictors) + 2:
            raise ValueError(f"{len(sample)} 条完整记录在指定分位点的较短一侧不足以支持当前解释项。")
        step.alternatives = [f"线性均值回归解释条件均值；此问题关注条件分位点 {q:g}，按该分位点拟合。"]
    elif step.kind == "fin_risk":
        if len(sample) < 5 or sample[step.outcome].nunique() < 2:
            raise ValueError("至少需要五条有变化的有效收益记录。")
        tail = re.search(r"(?:最差|最坏|尾部)\s*(\d+(?:\.\d+)?)\s*%", direction)
        if tail:
            step.options["confidence"] = 1 - float(tail[1]) / 100
        confidence = float(step.options.get("confidence", .95))
        step.reason += f" 以 {confidence:.1%} 置信水平衡量单期损失，当前尾部对应约 {len(sample)*(1-confidence):.1f} 条观测。"
        step.alternatives = ["波动率概括双向变动；VaR 描述损失分位点，ES 概括超过该点的损失。"]
        step.cautions = "收益率以小数表示。尾部观测少时，分位点与尾部均值容易受个别记录影响。"
    elif step.kind == "mixed_glmm":
        y = sample[step.outcome]
        if not y.isin([0, 1]).all():
            if not re.search("计数|次数|例数", direction) or not (y.ge(0) & y.mod(1).eq(0)).all():
                raise ValueError("请说明结果是二元事件还是非负计数。")
            step.options.setdefault("glm_family", "poisson")
    return step


def matched_catalog_step(frame, book, direction, key, named, design, subject):
    """Compare identifiable catalog candidates, validating each against actual data."""
    if not named or research_goal(direction) in {"prediction", "causal"}:
        return None, []
    candidates = catalog_candidates(direction, named)
    accepted, rejected = [], []
    for kind, phrase, score in candidates:
        try:
            step = explicit_study_step(kind, direction, frame, book, key)
            if not step_fields(step):
                continue
            if kind == "mixed_lmm" and re.search("二元|二分类|计数|次数", direction):
                raise ValueError("此响应需要二项或计数模型。")
            step.reason = f"研究方向关注「{phrase}」。{METHODS[kind].help}"
            step = configure_candidate(step, direction, frame, book)
            step = audit_step(frame, book, step, design, subject)
            accepted.append((score, step))
        except ValueError as exc:
            rejected.append(f"{method_path(kind)}：{exc}")
    if not accepted:
        return None, rejected
    score, selected = accepted[0]
    if any(other_score == score for other_score, _ in accepted[1:]):
        tied = "、".join(method_path(step.kind) for s, step in accepted if s == score)
        return None, [f"{tied} 均可绑定当前字段，请明确目标量或指定方法。"]
    selected.alternatives.extend(rejected[:2])
    return selected, []


def local_study_proposal(frame, book, directions, evidence, design="unknown", subject=None):
    directions, suggested = selection_context(frame, book, directions, design, evidence)
    numeric = [name for name in frame if eligible(frame[name], book[name], "numeric")]
    ranks = [name for name in frame if eligible(frame[name], book[name], "rank") and frame[name].nunique() > 1]
    categories = [name for name in frame if eligible(frame[name], book[name], "category")
                  and 2 <= frame[name].nunique() <= 30]
    identities = {}
    steps, checks, focuses, limits = [], [], [], {}

    def add_step(step):
        names = set(step_fields(step))
        matching = [fact for fact in evidence if names.intersection(fact["fields"])]
        matching.sort(key=lambda fact: (-len(names.intersection(fact["fields"])),
                                        not fact.get("supports_selected_direction"), not bool(fact.get("decision"))))
        references = [fact["id"] for fact in matching]
        step.evidence_ids = references[:4]
        try:
            step = audit_step(frame, book, step, design, subject)
        except ValueError as exc:
            checks.append(str(exc))
            return
        before = len(identities)
        _merge_step(identities, step, book)
        if len(identities) > before:
            steps.append(step)

    def add(kind, outcome, purpose, reason, cautions, **fields):
        add_step(StudyStep(kind=kind, outcome=outcome, purpose=purpose, reason=reason,
                           cautions=cautions, question_ids=[f"Q{direction_index:02d}"] if direction else [], **fields))

    for direction_index, direction in enumerate(directions or [""], 1):
        key = f"Q{direction_index:02d}"
        goal = research_goal(direction)
        before = len(steps)
        explicit = requested_steps(direction, frame)
        if explicit:
            if goal == "causal":
                limits[key] = "指定方法可用于相关分析。因果结论仍需确认处理分配、时间顺序与混杂控制等识别条件。"
            for kind, instruction in explicit:
                try:
                    configured = explicit_study_step(kind, instruction, frame, book, key)
                    configured = configure_candidate(configured, instruction, frame, book)
                    if goal == "causal":
                        configured.supporting_only = True
                    add_step(configured)
                except ValueError as exc:
                    checks.append(f"{method_path(kind)}。{exc}")
            covered = {step.kind for step in steps if key in step.question_ids}
            if missing := [method_path(kind) for kind, _ in explicit if kind not in covered]:
                limits[key] = f"尚无法配置「{'、'.join(missing)}」。请核对该方法所需字段、参数与样本条件。"
            continue
        try:
            named = question_fields(direction, frame, book, strict=True)
        except ValueError as exc:
            limits[key] = str(exc)
            continue
        selected, unresolved = matched_catalog_step(frame, book, direction, key, named, design, subject)
        if selected:
            add_step(selected)
            continue
        if unresolved:
            limits[key] = "；".join(unresolved[:3])
            checks.extend(unresolved[:3])
            continue
        if (design != "paired" or forecast_request(direction)) and goal in {"inference", "prediction"}:
            try:
                focused = focused_steps(frame, book, direction, f"Q{direction_index:02d}")
            except ValueError as exc:
                focused = []
                checks.append(str(exc))
                if goal == "prediction":
                    limits[key] = str(exc)
            if focused:
                for step in focused:
                    add_step(step)
                if len(steps) > before or any(f"Q{direction_index:02d}" in step.question_ids for step in steps):
                    continue
        if goal in {"description", "causal", "prediction"} or (named and any(variable_type(book[n]) == "multiple" for n in named) and len(named) == 1):
            if goal == "causal":
                limits[key] = "现有资料尚不能验证因果效应。需要明确处理分配、时间先后、对照与混杂控制。"
            if goal == "prediction":
                limits.setdefault(key, "当前尚无通过预检的预测方案。需要核对可用特征、有效样本及预测时点。")
            for step in current_scope_steps(frame, book, direction, named, key, goal in {"causal", "prediction"}):
                add_step(step)
            for name in named:
                if name in categories or name in numeric:
                    purpose = f"描述「{name}」的分布和记录数。"
                    focuses.append(purpose)
                    add("frequency" if name in categories else "descriptive", name, purpose,
                        "先核对测量尺度、样本量和分布。", "描述依据当前记录与统计口径。",
                        supporting_only=goal in {"causal", "prediction"})
            if len(steps) == before and not any(key in step.question_ids for step in steps):
                limits.setdefault(key, "没有找到与这条方向匹配的可执行字段；请补充字段名或确认分析口径。")
            continue
        if not any(name in categories for name in named):
            for period in ("月份", "星期"):
                if period in direction:
                    label = next((name for name in (period + "名称", period + "标签", period, period + "编码")
                                  if name in categories), None)
                    if label:
                        named.append(label)
        if direction and not named:
            limits[key] = "未能将这条方向绑定到真实字段。请补充结果、比较对象或需要使用的字段名。"
            continue
        grounded = [fact for fact in evidence
                    if set(named).intersection(fact["fields"]) or not named]
        priority = {fact["id"]: index for index, fact in enumerate(grounded)}
        grounded.sort(key=lambda fact: (-len(set(named).intersection(fact["fields"])),
                                       not fact.get("supports_selected_direction"),
                                       fact.get("decision") not in {"保留本机结果", "采用复算结果"},
                                       priority[fact["id"]]))
        groups = next((fact["fields"] for fact in grounded if fact["kind"] == "groups"), [])
        pair = next((fact["fields"] for fact in grounded if fact["kind"] == "association"), [])
        main_pattern = next((fact["kind"] for fact in grounded if fact["kind"] in {"groups", "association"}), "")
        preferred = named if direction else list(dict.fromkeys(field for fact in grounded for field in fact["fields"]))
        nums = [name for name in preferred if name in numeric] if direction else [name for name in preferred if name in numeric] or numeric
        cats = [name for name in preferred if name in categories] if direction else [name for name in preferred if name in categories] or categories
        rank_fields = [name for name in preferred if name in ranks] if direction else [name for name in preferred if name in ranks] or ranks
        named_categories = [name for name in named if name in categories]
        named_numbers = [name for name in named if name in ranks]
        relationship = any(marker in direction for marker in ("相关", "关系", "回归", "影响", "预测", "关联"))
        comparison = any(marker in direction for marker in ("比较", "差异", "分组", "组间", "配对"))
        before = len(steps)
        if any(marker in direction for marker in ("信度", "量表", "内部一致性", "主成分")):
            items = [name for name in named if name in ranks]
            if len(items) >= 2:
                kind = "pca" if "主成分" in direction else "reliability"
                add(kind, items[0], direction, "使用研究方向中明确指定的题项。",
                    "请核实同一构念、计分方向及反向题。", variables=items)
            else:
                checks.append("量表分析需要明确指定题项和计分规则。")
        if len(steps) == before and len(named_categories) >= 2 and not named_numbers and design != "paired":
            outcome, group = named_categories[:2]
            focuses.append(f"评估「{outcome}」与「{group}」的类别关联。")
            add("crosstab", outcome, focuses[-1], "研究方向指定的两个字段都是类别变量。",
                "核实独立观测和期望频数。", group=group)
        grouped_comparison = comparison and (named_categories or groups)
        if len(steps) == before and design != "paired" and not grouped_comparison and (
            relationship or (not direction and main_pattern == "association") or len(named_numbers) >= 2
        ) and len(rank_fields) >= 2 and (not named_categories or len(named_numbers) >= 2):
            outcome, predictor = rank_fields[:2] if direction or not pair else pair
            if len(named_numbers) >= 2:
                first, second = named_numbers[:2]
                folded = direction.casefold()
                between = folded[folded.find(first.casefold()) + len(first.casefold()):folded.find(second.casefold())]
                if any(marker in between for marker in ("对", "预测")):
                    outcome, predictor = second, first
            focuses.append(f"评估「{outcome}」与「{predictor}」的关联。")
            linear = bool(re.search("线性关联|线性关系|线性相关", direction)) and {outcome, predictor} <= set(numeric)
            add("correlation", outcome, focuses[-1],
                "目标是两个数值指标的线性关联，使用 Pearson。" if linear else "有序或数值变量可按秩评价单调关联。",
                "观察应独立。相关性不能单独解释因果。", predictors=[predictor],
                correlation_method="pearson" if linear else "spearman")
            if any(marker in direction for marker in ("回归", "影响", "预测")) and {outcome, predictor} <= set(numeric):
                controls = [name for name in named if name not in {outcome, predictor}
                            and (name in numeric or name in categories)]
                add("regression", outcome, direction, "连续结果可用线性项估计解释变量的条件关联。",
                    "核实线性假设、残差与共线性。", predictors=[predictor], covariates=controls)
        if len(steps) == before and nums and cats and (comparison or (not direction and main_pattern == "groups")):
            group, outcome = (cats[0], nums[0]) if direction or not groups else groups
            adjust = any(marker in direction for marker in ("控制", "考虑", "调整", "校正"))
            targets = [name for name in named if name in numeric] if not adjust else []
            if any(marker in direction for marker in ("样本均衡", "等量抽样")):
                checks.append("当前按各组原有有效记录比较，等量抽样后的稳定性需先明确抽样规则。")
            for measure in targets or [outcome]:
                focuses.append(f"比较「{group}」各组的「{measure}」。")
                add("descriptive", measure, "汇总各组样本量与分布。", "先核对组间样本结构及离散程度。",
                    "解释时结合缺失与样本来源。", group=group)
                levels = frame[[group, measure]].dropna()[group].nunique()
                controls = [name for name in named if name not in {group, measure}
                            and (name in numeric or name in categories)] if adjust and design != "paired" else []
                if "中位数" in direction and design != "paired" and not controls:
                    add("nonparametric", measure, focuses[-1], "用分组中位数描述位置，并用秩检验比较分布。",
                        "秩检验的差异应结合组间分布形状解释。", group=group)
                else:
                    kind = "paired_t" if design == "paired" else "independent_t" if levels == 2 and not controls else "anova"
                    add(kind, measure, focuses[-1], "根据已观察到的分组结构比较组间均值。",
                        "请核实样本设计、每组有效记录量及模型条件。", group=group, covariates=controls)
        if len(steps) == before and len(cats) >= 2 and design != "paired" and (len(named) >= 2 or not nums):
            outcome, group = cats[:2]
            focuses.append(f"评估「{outcome}」与「{group}」的类别关联。")
            add("crosstab", outcome, focuses[-1], "两个字段都是类别变量，适合比较列联表。",
                "核实独立观测和期望频数。", group=group)
        if len(steps) == before and not any(key in step.question_ids for step in steps):
            outcome = next((name for name in named if name in numeric or name in categories), (nums or cats or [""])[0])
            if outcome:
                focuses.append(f"刻画「{outcome}」的分布及有效样本。")
                add("descriptive" if outcome in numeric else "frequency", outcome, focuses[-1],
                    "现有字段可直接支持分布汇总。", "描述结果适用于当前数据与统计口径。", supporting_only=bool(direction))
            if direction:
                limits[key] = "当前字段只支持相关描述，尚未找到可回答原问题的分析。请核对需要比较的变量、调整项和适用条件。"
    if not steps and not directions:
        raise ValueError("当前数据没有可自动配置的分析步骤。可在「自主分析」中指定方法及变量。")
    questions = directions or list(dict.fromkeys(focuses))
    return StudyProposal(question="\n\n".join(questions), steps=steps,
                         checks=list(dict.fromkeys(checks)), questions=questions,
                         question_limits=limits,
                         assessment=analysis_assessment(frame, book, questions, design, subject, suggested=suggested))


def _model_method_constraints(frame, book, catalog):
    methods = {}
    for key, method in METHODS.items():
        role_keys = {"cost_variables" if role == "costs" else role for role in method.roles}
        roles = set(FIELD_ROLES) & role_keys
        if needs_outcome(key):
            roles.add("outcome")
        fields = {role: role_requirement(key, role) for role in sorted(roles)}
        settings = parameter_labels(key)
        methods[key] = {"label": method_path(key), "requirements": method.help, "fields": fields,
                        "settings": settings, "limits": {role: selection_limits(key, "costs" if role == "cost_variables" else role)
                                                         for role in sorted(roles)}}
        advanced = {}
        for task in (("classification", "regression") if key.startswith("ml_") and key not in {"ml_logistic", "ml_nb"} else ("classification",)):
            advanced[task] = {spec.key: {"label": spec.label, "default": spec.default,
                                          **({"choices": [value for value, _ in spec.choices]} if spec.choices
                                             else {"type": "text"} if spec.text
                                             else {"range": spec.bounds, "nullable": spec.nullable})}
                              for spec in method_options(key, task)}
        methods[key]["options"] = next(iter(advanced.values())) if len(advanced) == 1 else advanced
        if key.startswith("ml_") and "outcome" in fields and key not in {"ml_logistic", "ml_nb"}:
            methods[key]["regression_outcome"] = "numeric"
        if key in PREDICTION_METHODS:
            methods[key]["automatic_comparison_predictors"] = "adjustment"
        if key == "correlation":
            methods[key]["spearman_fields"] = {"outcome": "rank", "predictors": "rank"}
    requirements = {value for method in methods.values() for value in method["fields"].values()} | {"rank"}
    eligible_fields = {
        requirement: [field["id"] for field in catalog["fields"]
                      if eligible(frame[field["name"]], book[field["name"]], requirement)]
        for requirement in sorted(requirements)
    }
    return methods, eligible_fields


def _bind_study_step(step, resolver, valid_ids):
    references = normalize_evidence_ids(step.evidence_ids)
    missing = set(references) - valid_ids
    if missing:
        raise ValueError(f"方案引用了不可用依据 {'、'.join(sorted(missing))}。")
    return step.model_copy(update={
        "outcome": resolver.resolve(step.outcome, optional=not needs_outcome(step.kind, step.variables)
                                    or step.kind == "normality" and bool(step.variables)) or "",
        **{role: resolver.resolve(getattr(step, role), optional=True) for role in ("group", "batch", "time", "event")},
        "primary_term": resolver.resolve(step.primary_term, optional=True),
        **{role: list(dict.fromkeys(resolver.resolve(name) for name in getattr(step, role)))
           for role in ("predictors", "variables", "covariates", "instruments", "cost_variables")},
        "direct": step.direct or step.kind not in {"ordinal", "crosstab"} or bool(step.settings or step.options),
        "evidence_ids": references,
    })


def _expand_model_step(frame, book, step):
    """Repair list-shaped requests when the methods and variable meanings are unambiguous."""
    fields = list(dict.fromkeys(name for name in (step.outcome, *step.variables) if name))
    if step.kind == "normality" and step.variables and not (step.group or step.predictors or step.covariates):
        return [step.model_copy(update={"outcome": name, "variables": [],
                                        "purpose": f"检查「{name}」的分布与正态性。", "expectation": None})
                for name in fields], "正态性检验按变量逐项配置。"
    if step.kind != "descriptive" or step.predictors or step.covariates:
        return [step], ""
    measures = [name for name in fields if eligible(frame[name], book[name], "numeric")]
    categories = [name for name in fields if eligible(frame[name], book[name], "category")]
    if len(measures) + len(categories) != len(fields) or (step.group and not measures):
        return [step], ""
    if not categories and step.outcome:
        return [step], ""
    results = []
    if measures:
        results.append(step.model_copy(update={"outcome": measures[0], "variables": measures if len(measures) > 1 else [],
                                               "purpose": "汇总数值变量的分布。",
                                               "reason": "数值度量适合汇总中位数、分位数等分布信息。",
                                               "expectation": None}))
    frequencies = [name for name in categories if name != step.group]
    if frequencies:
        results.append(step.model_copy(update={
            "kind": "frequency", "outcome": frequencies[0], "variables": frequencies, "group": None,
            "purpose": "统计类别频数和占比。",
            "reason": "类别值区分组别或标签，频数和占比适合呈现这些字段的构成。",
            "cautions": "百分比应结合有效记录数和类别含义解释。", "preconditions": None, "expectation": None,
        }))
    note = ""
    if categories:
        note = f"「{'、'.join(categories)}」按类别角色处理。"
        if step.group in categories:
            note += f"「{step.group}」保留为分组。"
        if frequencies:
            note += f"「{'、'.join(frequencies)}」单独汇总频数。"
    return results, note


def _validate_model_draft(draft, resolver, valid_ids, frame, book, design, subject):
    steps, notes, errors = {}, [], []
    for index, step in enumerate(draft.steps, 1):
        try:
            bound = _bind_study_step(step, resolver, valid_ids)
            candidates, adjustment = _expand_model_step(frame, book, bound)
        except ValueError as exc:
            errors.append(f"第 {index} 步「{LABELS[step.kind]}」{exc}")
            continue
        if adjustment:
            notes.append(f"第 {index} 步已调整。{adjustment}")
        for candidate in candidates:
            try:
                candidate = audit_step(frame, book, candidate, design, subject)
            except ValueError as exc:
                errors.append(f"第 {index} 步「{LABELS[candidate.kind]} · {candidate.outcome}」{exc}")
                continue
            _merge_step(steps, candidate, book)
    return list(steps.values()), notes, errors


def align_study_proposal(frame, book, proposal, questions, suggested, evidence, design, subject, baseline=None):
    questions = questions or [proposal.question]
    assessment = analysis_assessment(frame, book, questions, design, subject, suggested=suggested)
    if not suggested and all(re.fullmatch(r"(?:分组)?(?:检查|查看|描述)(?:数据)?(?:概况|分布|构成)[。？]?", question)
                             for question in questions):
        steps = [step for step in proposal.steps if step.kind in DESCRIPTIVE_METHODS]
        return proposal.model_copy(update={"steps": steps, "assessment": assessment, "questions": questions,
                                           "question_limits": {}})
    baseline = baseline or local_study_proposal(frame, book, questions, evidence, design, subject)
    preferred = [step for step in baseline.steps if step.kind in {"ordinal", "multiple_response", "kmeans", "arima", *PREDICTION_METHODS}
                 or step.supporting_only or step.direct]
    retained, checks = [], list(proposal.checks)
    replaced = set()
    limits = dict(baseline.question_limits)
    for step in proposal.steps:
        used = set(step_fields(step))
        valid = []
        for index, question in enumerate(questions, 1):
            key = f"Q{index:02d}"
            goal = research_goal(question)
            names = set(question_fields(question, frame, book))
            explicit = requested_methods(question, frame)
            if explicit:
                # The local parse preserves the user's explicitly stated parameters and fields.
                continue
            catalog_matches = {kind for kind, _, _ in catalog_candidates(question, names)}
            if goal not in {"prediction", "causal"} and step.kind in catalog_matches and names and names <= used:
                # A provider can resolve roles the deterministic parser found ambiguous.
                # Recheck the same method-specific constraints and requested options.
                try:
                    configured = step.model_copy(deep=True)
                    requested, options = explicit_settings(step.kind, question, step_plan(step, "", book).task)
                    configured.settings.update(requested)
                    configured.options.update(options)
                    configured = configure_candidate(configured, question, frame, book)
                    configured = audit_step(frame, book, configured, design, subject)
                except ValueError:
                    continue
                if step.question_ids and key not in step.question_ids:
                    continue
                direct_local = [item for item in preferred if item.direct and key in item.question_ids
                                and item.kind == configured.kind]
                if direct_local:
                    # Compare role assignments, not just the set of column names.
                    for item in direct_local:
                        if all(getattr(item, role) == getattr(configured, role) for role in FIELD_ROLES):
                            configured.evidence_ids = list(dict.fromkeys([*configured.evidence_ids, *item.evidence_ids]))
                            configured.alternatives = list(dict.fromkeys([*item.alternatives, *step.alternatives]))
                            replaced.add((key, id(item)))
                        else:
                            break
                    else:
                        retained.append(configured.model_copy(update={"question_ids": [key], "supporting_only": False}))
                    continue
                retained.append(configured.model_copy(update={"question_ids": [key], "supporting_only": False}))
                limits.pop(key, None)
                continue
            if goal == "prediction":
                anchors = [item for item in preferred if key in item.question_ids and not item.supporting_only
                           and item.kind in PREDICTION_METHODS]
                candidate_plan = step_plan(step, "", book)
                if (step.kind.startswith("ml_") and not forecast_request(question) and any(
                    item.outcome == step.outcome and set(item.predictors) == set(step.predictors)
                    and candidate_plan.task == step_plan(item, "", book).task
                    and candidate_plan.seed == step_plan(item, "", book).seed
                    and candidate_plan.test_fraction == step_plan(item, "", book).test_fraction
                    for item in anchors)):
                    valid.append(key)
                continue
            if step.kind.startswith("ml_") or step.kind in {"arima", "sarima"}:
                continue
            if goal in {"description", "causal"} and step.kind not in DESCRIPTIVE_METHODS:
                continue
            if not names:
                continue
            overlap = {name for name in names if any(same_field_family(name, field, book) for field in used)}
            outcome_matches = not needs_outcome(step.kind, step.variables) or any(
                same_field_family(step.outcome, name, book) for name in names)
            if outcome_matches and (goal in {"description", "causal"} and overlap or len(overlap) >= 2):
                valid.append(key)
        if step.question_ids:
            valid = [key for key in valid if key in step.question_ids]
        if valid:
            if step.kind == "ordinal" and any(
                set(item.question_ids).intersection(valid) and item.outcome == step.outcome
                and item.primary_term in used for item in preferred
            ):
                # Preserve the grounded adjustment contract, including its designated comparison.
                continue
            support_only = all(key in baseline.question_limits for key in valid)
            if support_only and step.kind not in DESCRIPTIVE_METHODS | {"correlation", "crosstab", "fisher"}:
                continue
            retained.append(step.model_copy(update={"question_ids": valid, "supporting_only": support_only}))
    steps = []
    for item in preferred:
        remaining = [key for key in item.question_ids if (key, id(item)) not in replaced]
        if remaining:
            steps.append(item.model_copy(update={"question_ids": remaining}))
    steps.extend(retained)
    for index, question in enumerate(questions, 1):
        key = f"Q{index:02d}"
        direct = [step for step in steps if key in step.question_ids]
        descriptive_question = research_goal(question) in {"description", "causal"}
        if not direct or (not descriptive_question and all(step.kind in DESCRIPTIVE_METHODS for step in direct)):
            steps.extend(step for step in baseline.steps if key in step.question_ids and step not in steps)
    checks.extend(baseline.checks)
    if preferred:
        checks.append("核心问题绑定到可执行的结果变量与主要解释项。其余步骤作为分布、假设检查或补充比较。")
    unique = {}
    for step in steps:
        _merge_step(unique, step, book)
    return proposal.model_copy(update={"question": "\n\n".join(questions), "steps": list(unique.values()),
                                      "assessment": assessment, "questions": questions,
                                      "question_limits": limits,
                                      "checks": list(dict.fromkeys(checks))})


def model_study_proposal(frame, book, directions, evidence, notes, design, subject, config):
    catalog = plan_field_catalog(frame, book)
    resolver = FieldResolver(frame, book, catalog)
    for alias, names in _field_names(frame, book).items():
        # Keep the resolver's exact catalog-field and identifier handling.
        for name in names:
            resolver.add_alias(alias, name)
    valid_ids = {item["id"] for item in evidence}
    methods, eligible_fields = _model_method_constraints(frame, book, catalog)
    questions, suggested = selection_context(frame, book, directions, design, evidence)
    baseline = local_study_proposal(frame, book, questions, evidence, design, subject) if questions else None
    payload = {"schema": catalog, "directions": directions, "evidence": evidence, "design": DESIGN_LABELS[design],
               "questions": [{"id": f"Q{index:02d}", "question": question, "goal": GOAL_LABELS[research_goal(question)]}
                             for index, question in enumerate(questions, 1)],
               "data_assessment": analysis_assessment(frame, book, questions, design, subject, suggested=suggested),
               "notes": notes, "has_subject": bool(subject), "methods": methods, "eligible_fields": eligible_fields}
    if baseline:
        payload["candidate_review"] = {
            "validated": [step.model_dump(include={"question_ids", "kind", "outcome", "variables", "group",
                "predictors", "covariates", "reason", "settings", "options", "alternatives", "data_checks",
                "validation", "supporting_only"}) for step in baseline.steps],
            "limits": baseline.question_limits,
        }
    system = (
        "生成一套可顺序执行的深层分析方案，所有说明用中文。覆盖已选研究方向；未选方向时根据当前依据与数据结构提出研究问题。"
        "candidate_review 是本机已绑定字段的备选方案和检验条件。逐题与目录中能回答同一目标的备选方案比较，"
        "在 alternatives 明确给出候选方法、取舍和数据依据。可以提出目录中更合适的方案。优先比较目标量、设计、"
        "有效样本与参数个数；只添加能解决不同子问题或检验稳健性的步骤。说明实际参数的取值理由。"
        "每步用 purpose 说明具体研究目标，用 reason 说明为何对当前数据选择该方法，"
        "并在 evidence_ids 引用确实支持该选择的依据。可用 preconditions 补充需核实的研究条件，"
        "用 cautions 说明解释的限制。只有现有依据足以提出可验证预期时才填写 expectation，"
        "措辞必须体现不确定性，不能预报效应量、显著性或把预期当成结论。可省略不适用的可选说明。"
        "优先安排能直接回答问题的方法，并可附加稳健性或分布诊断。方法公式、变量角色和实际参数由程序按已校验的配置展示。"
        "每一步用 question_ids 标出它直接回答或补充的 questions 编号。先明确描述、关联推断、预测或因果识别，再检查覆盖。"
        "频数只作构成或基础参照；有关联调整的选择能使用协变量的最简模型。"
        "对有自然顺序的分档行为，考虑 ordinal，把主要解释项放首位，分类解释项在 covariates 中配置。"
        "讨论更简单的方法缺少什么，以及复杂候选增加了哪些不可识别的假设或参数。"
        "说明模型拟合后需要检查什么；数据条件和候选比较会由本机补充，禁止宣称尚未执行的检验已通过。"
        "缺少暴露分母、对照或完整观测时段时在 checks 说明影响。缺少可识别设计时只安排描述，不作因果主张。"
        "研究方向由用户提供时必须保持研究对象、结果、时间跨度与结果含义。提交渠道、标识和其他无关字段禁止充当结果。"
        "预测仅使用用户明确指定在预测时点可获得的字段。跨期预测需要真实同口径时间序列，并按指定跨度验证。"
        "暂无可执行步骤可返回空 steps，并说明数据或字段缺口。"
        "HC3 调整标准误，无助于消除共线性，也无法修正错误的模型设定；仅在与该步有关时说明这些限制。"
        "kind 必须来自 methods。每种方法的 fields 列出了允许的字段角色及其类型要求。"
        "全部目录方法均可考虑。显式要求的方法按原要求配置，使用方法的实际字段角色与参数。"
        "基础参数放 settings，进阶参数放 options，百分比比例用小数。每一步说明为何适合数据及怎样验证。"
        "每个角色只使用 eligible_fields 中对应类型的 id。即使以数字存储，月份或星期编码也按类别处理。"
        "当可用依据指出编码和名称对应不一致时，按名称字段分组。"
        "正态性检验每步只填写一个数值 outcome，多列请拆成多个步骤。"
        "不使用的分组填 null，不使用的数组填空。不得猜测原始记录、发明字段、计算结果或执行代码。"
        "依据为空或无适用依据时可仅依据字段结构并填空 evidence_ids。研究设计尚未确认时，在 checks 里列明执行条件。"
    )
    best, best_errors = None, []
    errors = []
    for _ in range(2):
        try:
            draft = structured_call(config, system, payload, StudyProposal)
        except ValueError as exc:
            reason = "返回内容缺少必填字段或格式有误。" if isinstance(exc, ValidationError) else str(exc)
            errors = [reason]
        except Exception:
            if best is None:
                raise
            best_errors = [*best_errors, "模型未完成第二次修订。"]
            break
        else:
            steps, adjustments, errors = _validate_model_draft(draft, resolver, valid_ids, frame, book, design, subject)
            candidate = draft.model_copy(update={"steps": steps, "checks": [*adjustments, *draft.checks]})
            if not errors:
                if questions:
                    return align_study_proposal(frame, book, candidate, questions, suggested, evidence, design, subject, baseline)
                if steps:
                    return candidate.model_copy(update={"questions": [draft.question], "question_limits": {},
                                                        "assessment": analysis_assessment(frame, book, [draft.question], design, subject)})
                return local_study_proposal(frame, book, [], evidence, design, subject)
            if steps and (best is None or len(steps) >= len(best.steps)):
                best, best_errors = candidate, errors
        payload = {**payload, "correction": "请按所允许的字段角色修正上一份方案。\n" + "\n".join(errors[:8])}
    if best is not None:
        omitted = [f"尚需调整 · {issue}" for issue in best_errors]
        result = best.model_copy(update={"checks": [*omitted, *best.checks]})
        if questions:
            return align_study_proposal(frame, book, result, questions, suggested, evidence, design, subject, baseline)
        return result.model_copy(update={"questions": [best.question], "question_limits": {},
                                         "assessment": analysis_assessment(frame, book, [best.question], design, subject)})
    raise NoExecutableStudyError("模型草案暂无可执行步骤。" + "\n".join(errors[:8]))
