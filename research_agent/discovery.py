from typing import Literal
import re
import unicodedata

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .data import schema_for_model
from .exploration import explore
from .models import AnalysisKind, KIND_LABELS
from .providers import structured_call
from .analysis_types import eligible, prepare_variable_data
from .preprocessing_context import contextual_pairs, pending_name
from .variable_info import TYPE_LABELS, infer_dictionary


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlanOption(StrictModel):
    title: str
    kind: AnalysisKind
    outcome: str
    group: str | None
    predictors: list[str]
    variables: list[str]
    covariates: list[str]
    batch: str | None
    correlation_method: Literal["pearson", "spearman"]
    purpose: str
    advantages: str
    limitations: str
    requirements: str


class PlanOptions(StrictModel):
    options: list[PlanOption] = Field(min_length=2, max_length=5)
    questions: list[str]


class CleaningSuggestion(StrictModel):
    action: Literal["rename", "review_name", "trim", "variable_type", "numeric", "duration", "datetime", "text", "level", "answer_kind", "multiselect", "label", "flag_missing", "standardize", "minmax", "log", "sqrt"]
    column: str
    value: str
    reason: str
    related_fields: list[str] = Field(default_factory=list)


class CleaningSuggestions(StrictModel):
    actions: list[CleaningSuggestion]


class VariableCreationAdvice(StrictModel):
    approved: bool
    name: str = Field(max_length=60)
    reason: str = Field(min_length=2,max_length=220)


def review_variable_creation(config, payload):
    prompt=("审核使用者选定的数据处理方法及参数，结合字段类型判断是否合适。"
            "合理时 approved=true，说明依据。缺少关键信息或用法明显不合适时 approved=false，说明具体问题。"
            "只在 allow_name=true 时给新变量一个简洁名称，否则 name 为空。"
            "禁止改变原操作、操作数或参数。不要提交代码或推测具体观测值。")
    return structured_call(config,prompt,payload,VariableCreationAdvice)


def local_options(df, question, codebook=None):
    book=infer_dictionary(df,codebook)
    nums=[c for c in df if eligible(df[c],book[c],"numeric")]
    ranks=[c for c in df if eligible(df[c],book[c],"rank") and df[c].nunique()>1]
    cats=[c for c in df if eligible(df[c],book[c],"category") and 2<=df[c].nunique()<=30]
    if not nums and not cats:
        raise ValueError("当前没有能用于本机统计方案的数值或类别字段。可先确认变量类型、多选拆列，或手动选择适合文本的可视化。")
    outcome = next((c for c in nums if c in question), (nums or cats)[0])
    group = next((c for c in cats if c in question), cats[0] if cats else None)
    options = []
    def add(kind, outcome=outcome, group=None, predictors=None, variables=None, purpose="", advantages="", limitations="", requirements="", corr="pearson"):
        options.append(PlanOption(title=KIND_LABELS[kind], kind=kind, outcome=outcome, group=group,
            predictors=predictors or [], variables=variables or [], covariates=[], batch=None,
            correlation_method=corr, purpose=purpose, advantages=advantages, limitations=limitations, requirements=requirements))
    if any(t in question for t in ("信度", "量表", "因子", "维度")) and len(ranks) >= 3:
        scores=sorted(ranks,key=lambda c:(book[c]["variable_type"]!="ordinal",c not in question))
        for kind, purpose, advantage, limitation in [("reliability", "检查同构念题项的内部一致性", "提供 α 和校正题总相关", "不能证明单维性或效度"),
            ("factor_analysis", "探索共同潜在维度", "共同因子模型，提供旋转载荷与适用性诊断", "依赖因子数、分布及样本规模；需理论解释"),
            ("pca", "压缩数值变量信息", "提供方差解释比例与载荷", "成分不等同于潜变量")]:
            add(kind, outcome=scores[0], variables=scores[:8], purpose=purpose, advantages=advantage, limitations=limitation, requirements="核实题项含义、共同构念与计分方向")
    elif any(t in question for t in ("相关", "关系", "回归", "影响", "预测")) and len(nums) >= 2:
        x = next(c for c in nums if c != outcome)
        add("correlation", predictors=[x], purpose="评价线性关联", advantages="系数和区间易解释", limitations="受异常值影响，不控制混杂", requirements="独立样本、数值变量、适当分布条件")
        add("correlation", predictors=[x], purpose="评价单调关联", advantages="适合有序或偏态变量", limitations="渐近 p 值小样本需谨慎，不解释因果", requirements="有序/数值变量，独立样本", corr="spearman")
        add("regression", predictors=[x], purpose="调整协变量后解释结果指标", advantages="可加入批次与混杂因素", limitations="依赖模型设定，不能处理未建模重复测量", requirements="连续结果、足够样本、无完全共线性")
    elif any(t in question for t in ("相关","关系","回归","影响","预测")) and len(ranks)>=2:
        y=next((c for c in ranks if c in question),ranks[0])
        x=next(c for c in ranks if c!=y)
        add("correlation",outcome=y,predictors=[x],corr="spearman",purpose="评价有序关联",advantages="依据秩计算",limitations="不能推断因果",requirements="两变量顺序明确，观测独立")
        add("frequency",outcome=y,purpose="观察等级构成",advantages="按原有等级汇总",limitations="描述单个变量",requirements="类别含义明确")
    elif nums and group:
        add("descriptive", group=group, purpose="先观察各组分布和缺失情况", advantages="假设少、直观展示", limitations="不给出组别差异推断", requirements="核实每行含义与类别编码")
        add("group_comparison", group=group, purpose="比较组间均值，可加批次/协变量调整", advantages="效应差值和置信区间明确，Welch 允许不等方差", limitations="需要独立性、分布和模型条件", requirements="连续结果、每组足够样本；配对另需 ID")
        add("nonparametric", group=group, purpose="比较不同组的秩/分布", advantages="对偏态与极端值较稳健", limitations="不直接等价于均值/中位数差，不能调整混杂", requirements="独立组、有序或数值结果")
    elif len(cats) >= 2:
        add("frequency", outcome=cats[0], purpose="描述类别构成", advantages="直接呈现人数与比例", limitations="不检验变量间关联", requirements="准确类别编码")
        add("crosstab", outcome=cats[0], group=cats[1], purpose="评价两个类别变量关联", advantages="提供交叉表、χ²、Cramér V 与 2×2 Fisher", limitations="小期望频数会影响近似，不控制混杂", requirements="独立观测，非多选题直接混合编码")
    else:
        add("descriptive" if nums else "frequency", purpose="明确数据分布", advantages="作为后续研究起点", limitations="描述结果不构成因果或差异证据", requirements="正确变量类型")
        if nums:
            add("normality", purpose="检查分布条件", advantages="提供偏度、峰度及正态性诊断", limitations="不能只凭正态性 p 值选方法", requirements="非恒定数值变量")
            add("one_sample", purpose="与预先确定的理论值比较", advantages="提供均值区间与标准化差异", limitations="理论参考值必须有实际依据，不能由数据临时挑选", requirements="独立数值样本、预设参考值")
    if len(options) < 2:
        add("viz_pie",outcome=group or outcome,purpose="展示各类别占比",advantages="直观比较构成",limitations="仅描述占比",requirements="类别数较少")
    return PlanOptions(options=options, questions=["每行是独立受访者、配对测量还是多次随访？", "哪些列是量表题项、哪些是人口学类别？是否存在反向题与特殊缺失编码？"])


class FieldBindingError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        labels = {"outcome": "结果/主要变量", "group": "分组", "batch": "批次",
                  "predictors": "解释变量", "variables": "分析变量", "covariates": "协变量"}
        lines = ["请核对模型方案的字段及其用途。"]
        for issue in issues[:8]:
            value = str(issue["value"])[:90]
            lines.append(f"方案 {issue['option']}（{issue['title'][:45]}）· {labels[issue['role']]}：{value!r}（{issue['reason']}）")
        if len(issues) > 8:
            lines.append(f"另有 {len(issues)-8} 个未匹配字段。")
        lines.append("当前方案未采用，数据未改变。可使用本机方案比较，或在下方自行选择实际变量；派生指标需先创建后再分析。")
        super().__init__("\n".join(lines))


def plan_field_catalog(df, codebook=None):
    """Short references avoid asking a model to reproduce long survey headings."""
    prefix = "__field_"
    while any(f"{prefix}{i:03d}__" in df.columns for i in range(1, len(df.columns)+1)):
        prefix = "_"+prefix
    schema = schema_for_model(df)
    schema["fields"] = [{"id": f"{prefix}{i:03d}__", **field}
                        for i, field in enumerate(schema["fields"], 1)]
    if codebook is not None:
        for field in schema["fields"]:
            info=codebook[field["name"]]
            field["variable_type"]=TYPE_LABELS[info["variable_type"]]
    return schema


def _field_key(value):
    # Only presentation differences; never infer that two questions mean the same thing.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()


class FieldReferenceError(ValueError):
    pass


class FieldResolver:
    """Both model workflows bind fields through this single resolver."""
    def __init__(self, df, codebook=None, catalog=None, pending_actions=None):
        self.columns = set(df.columns)
        self.ids = {f["id"]: f["name"] for f in (catalog or plan_field_catalog(df))["fields"]}
        self.aliases = {}
        for column in df.columns:
            self.add_alias(column, column)
            original = (codebook or {}).get(column, {}).get("original")
            if original:
                self.add_alias(original, column)
        for action in pending_actions or []:
            if action.action == "rename" and action.column in self.columns and action.value.strip():
                self.add_alias(action.value, action.column)
        for identifier, column in self.ids.items():
            self.add_alias(identifier, column)

    def add_alias(self, name, column):
        self.aliases.setdefault(_field_key(name), set()).add(column)

    def resolve(self, value, optional=False):
        if value in self.columns:
            return value
        if value in self.ids:
            return self.ids[value]
        key = _field_key(value) if value is not None else ""
        candidates = self.aliases.get(key, set())
        if len(candidates) == 1:
            return next(iter(candidates))
        if optional and not candidates and key in {"", "null", "none", "n/a", "无", "不适用", "不选择", "(不选择)"}:
            return None
        raise FieldReferenceError("名称对应多个字段" if candidates else "当前数据中没有该字段")


def bind_plan_fields(df, result, codebook=None, catalog=None, *, validate_types=False):
    resolver = FieldResolver(df, codebook, catalog)
    issues, options = [], []
    for number, option in enumerate(result.options, 1):
        def resolve(value, role, optional):
            try:
                return resolver.resolve(value, optional)
            except FieldReferenceError as exc:
                issues.append({"option": number, "title": option.title, "role": role,
                               "value": value, "reason": str(exc)})
                return None
        values = {role: resolve(getattr(option, role), role, role != "outcome")
                  for role in ("outcome", "group", "batch")}
        for role in ("predictors", "variables", "covariates"):
            resolved = [resolve(value, role, True) for value in getattr(option, role)]
            values[role] = list(dict.fromkeys(value for value in resolved if value is not None))
        bound=option.model_copy(update=values)
        if validate_types and not any(issue["option"]==number for issue in issues):
            try:
                prepare_variable_data(df,bound,codebook,final=False)
            except ValueError as exc:
                issues.append({"option":number,"title":option.title,"role":"outcome","value":bound.outcome,"reason":str(exc)})
        options.append(bound)
    if issues:
        raise FieldBindingError(issues)
    return result.model_copy(update={"options": options})


def model_options(df, question, notes, config, codebook=None):
    system = ("你是科研方案顾问。根据变量结构和研究方向给出3种可执行、相互有差别的分析方案（最多5种），逐一说明目的、优势、局限与前提，提出必要澄清问题。"
              "只使用提供的方法和字段，不给出结果或虚构数值。变量类型不确定时询问。"
              "outcome、group、batch、predictors、variables、covariates 中的字段引用必须使用 schema.fields 提供的 id，程序会还原真实列名。"
              "outcome 必须引用一个现有字段；不用的 group/batch 必须为 JSON null，不用的列表必须为 []。"
              "不得改写变量名，不得将尚未创建的总分、因子、维度或研究概念作为字段；需要派生指标时在 questions 中说明。"
              "按 variable_type 和方法要求选择字段。数字编码的类别不能当作数值，定序可用于 Spearman 或有序模型，量表题项需核实计分。"
              "支持类别调整的模型把类别变量放入 covariates。原始多选、标识和待确认字段不能作为数值指标。")
    book=infer_dictionary(df,codebook) if codebook is not None else None
    catalog = plan_field_catalog(df,book)
    from .catalog import METHODS
    payload = {"schema": catalog, "direction": question, "notes": notes,
               "supported": {key:{"name":m.label,"category":m.category,"roles":m.roles,"requirements":m.help} for key,m in METHODS.items()}}
    result = structured_call(config, system, payload, PlanOptions)
    try:
        return bind_plan_fields(df, result, book, catalog, validate_types=book is not None)
    except FieldBindingError as exc:
        # One correction, with the same consented schema and no raw observations.
        correction = {**payload, "previous_options": result.model_dump(), "invalid_references": exc.issues,
                      "correction": "上一组方案含无法匹配的字段。请按当前字段 id 重新生成完整方案；无法执行的研究方向请提出澄清，不得创造字段。"}
        repaired = structured_call(config, system, correction, PlanOptions)
        return bind_plan_fields(df, repaired, book, catalog, validate_types=book is not None)


class CleaningFieldBindingError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        lines = ["整理建议中的以下字段未能对应到当前数据："]
        for issue in issues[:8]:
            lines.append(f"建议 {issue['suggestion']} · {issue['action']}：{str(issue['column'])[:90]!r}（{issue['reason']}）")
        if len(issues) > 8:
            lines.append(f"另有 {len(issues)-8} 项。")
        lines.append("已请求纠正，仍未能匹配。本机建议和你编辑的内容已保留，数据未改变；可继续预览或手动批量处理。")
        super().__init__("\n".join(lines))


def bind_cleaning_fields(df, result, codebook=None, pending_actions=None, catalog=None):
    from .preprocessing import CleaningAction
    resolver = FieldResolver(df, codebook, catalog, pending_actions)
    actions, issues, seen = [], [], set()
    for index, suggestion in enumerate(result.actions, 1):
        try:
            column = resolver.resolve(suggestion.column)
            action = suggestion.action
            value = suggestion.value.strip() if action in {"rename", "review_name"} else suggestion.value
            if action == "rename" and not value:
                raise FieldReferenceError("新变量名为空")
            if action == "rename" and pending_name(value):
                action, value = "review_name", ""
            if action=="rename" and len(value)>20:
                raise FieldReferenceError("变量名超过 20 字符，请概括为简短构念名称，而非复述题干")
            from .variable_info import LEVELS,ANSWER_KINDS,infer_variable
            if action=="variable_type":
                value={label:key for key,label in TYPE_LABELS.items()}.get(value,value)
                if value == "待确认":value = "review"
                if value not in TYPE_LABELS:raise FieldReferenceError("变量类型不受支持")
                if value not in {"multiple","text","review"} and infer_variable(df[column],column)["answer_kind"]=="多选":
                    raise FieldReferenceError("发现多选答案，请选择多选或先拆分")
            if suggestion.action=="level" and value not in LEVELS:raise FieldReferenceError("测量类型不受支持")
            if suggestion.action=="level" and value not in {"定类","文本"} and infer_variable(df[column],column)["answer_kind"]=="多选":raise FieldReferenceError("多选字段不能标为连续、定序或二分类；需先拆分")
            if suggestion.action=="answer_kind" and value not in ANSWER_KINDS:raise FieldReferenceError("答案结构不受支持")
            if suggestion.action=="answer_kind" and value=="单选" and infer_variable(df[column],column)["answer_kind"]=="多选":raise FieldReferenceError("本机发现多选证据，不得将组合标为单选")
            related = list(dict.fromkeys(resolver.resolve(ref) for ref in suggestion.related_fields))
            reason = suggestion.reason
            if others := [ref for ref in related if ref != column]:
                reason += "\n结合字段：" + "、".join(others)
        except FieldReferenceError as exc:
            issues.append({"suggestion": index, "action": suggestion.action,
                           "column": suggestion.column, "reason": str(exc)})
            continue
        key = (action, column, value)
        if key not in seen:
            actions.append(CleaningAction(action, column, value, reason, False))
            seen.add(key)
    if issues:
        raise CleaningFieldBindingError(issues)
    return actions


def model_cleaning(df, config, codebook=None, pending_actions=None):
    from .preprocessing import CleaningAction, contextual_name_actions, suggest_cleaning
    pending = suggest_cleaning(df, codebook) if pending_actions is None else pending_actions
    dictionary=infer_dictionary(df,codebook)
    local_context = contextual_name_actions(df, dictionary)
    unresolved = {action.column: action for action in local_context if action.action == "review_name"}
    verified = {action.column: action for action in local_context if action.action == "rename"}
    catalog = plan_field_catalog(df,dictionary)
    for field in catalog["fields"]:
        info=dictionary[field["name"]]
        field.update({key:info[key] for key in ("separator","max_answers","multiple_rows","numeric_parseable_fraction","leading_zero_codes","evidence","unit")})
        field["proposed_names"] = list(dict.fromkeys(a.value for a in pending
            if a.action == "rename" and a.column == field["name"] and a.value.strip()))
        field["needs_semantic_review"] = field["name"] in unresolved
        if meaning := verified.get(field["name"]):
            field["verified_meaning"] = {"name": meaning.value, "basis": meaning.reason}
    system = ("提出完整且独立的数据整理方案，与本机方案分开供使用者比较。"
              "变量名优先为 3–12 个汉字，最多 20 字符，概括研究构念，不得复述问句或用机械截断；不同题项不合并，必要时加简短维度或序号。"
              "例如：最常使用哪种设备玩游戏→游戏设备；最近半年平均每周花在游戏上的总时间→周游戏时长；持续游玩最重要原因→持续游玩动机；游戏消费时主要考虑因素→消费决策因素。"
              "遇到简写、编号或含义不明的字段，结合整表字段及 pair_context 复核。说明哪些其他变量或统计结构支持这个推断，related_fields 填对应字段 id。"
              "整数或高相关性本身无法证明某列是发生标志、等级或坐标。已有 verified_meaning 时沿用已核实定义。"
              "含义仍不确定时，使用 review_name，value 可填待核实的候选名称或留空，reason 说明推断依据和缺少的资料；此时勿建议类型或转换。"
              "优先建议 rename、review_name、trim、variable_type，也可以建议多选拆分、变量标签、缺失标记，以及需审核的数值转换。"
              "设置类型时统一用 variable_type，value 只能是 数值/时长（秒）/定类/定序/二分类/多选/文本/日期时间/标识/待确定。"
              "多选应保留多选类型，年龄/收入区间用定序，开放回答用文本。不要任意编码、插补或删除。"
              "只看到字段结构，没有原始行，证据不足时不要建议类型转换。"
              "每项建议的 column 必须填写 schema.fields 中的 id；rename 的 value 填建议的新变量名。"
              "name 是尚未修改的实际列名；proposed_names 只是待审核名称，不代表数据已重命名。"
              "不得在 column 中自行简写题干，不得引用不存在的字段；不需要补充时返回 actions:[]。")
    field_ids = {field["name"]: field["id"] for field in catalog["fields"]}
    payload = {"schema": catalog, "pair_context": contextual_pairs(df, field_ids, set(unresolved) | set(verified))}
    result = structured_call(config, system, payload, CleaningSuggestions)
    try:
        actions = bind_cleaning_fields(df, result, codebook, pending, catalog)
    except CleaningFieldBindingError as exc:
        correction = {**payload, "previous_suggestions": result.model_dump(), "invalid_references": exc.issues,
                      "correction": "请纠正字段引用，重新返回完整建议。column 使用当前字段 id，新名字只填 value；不要推测或创造字段。"}
        repaired = structured_call(config, system, correction, CleaningSuggestions)
        actions = bind_cleaning_fields(df, repaired, codebook, pending, catalog)
    review = {**unresolved, **{a.column: a for a in actions if a.action == "review_name"}}
    suggestions = {a.column: a for a in actions if a.action == "rename"}
    output = [a for a in actions if a.column not in review and a.column not in verified]
    output.extend(a for a in local_context if a.column in verified)
    for column, action in review.items():
        if column in verified:
            continue
        candidate = suggestions.get(column)
        value = action.value or (candidate.value if candidate else "")
        reason = action.reason
        if candidate and candidate.reason != reason:
            reason += "\n候选名称依据：" + candidate.reason
        output.append(CleaningAction("review_name", column, value, reason, False))
    return output
