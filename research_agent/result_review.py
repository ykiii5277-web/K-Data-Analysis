"""Prepare a review request from completed analysis summaries."""
from math import isfinite
from numbers import Real
from json import JSONDecodeError
import re
import unicodedata

from pydantic import Field, ValidationError, model_validator

from .discovery import StrictModel
from .providers import structured_call


AGGREGATE_TABLES = {"描述统计", "分类汇总", "分组描述", "配对条件描述", "系数与区间",
                    "回归系数", "Logistic系数", "两两比较", "Tukey HSD", "末段留出对照"}


class ConclusionCheck(StrictModel):
    conclusion: str = Field(min_length=2)
    limitation: str = ""
    evidence_ids: list[str] = Field(min_length=1)


class ConclusionReview(StrictModel):
    checks: list[ConclusionCheck] = Field(min_length=1)
    follow_up: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_model_reply(cls, value):
        if isinstance(value, list):
            value = {"checks": value}
        if not isinstance(value, dict):
            return value
        if "checks" not in value and isinstance(value.get("review"), dict):
            value = {**value, **value["review"]}
        items = value.get("checks", value.get("conclusions"))
        if items is None and ("conclusion" in value or "summary" in value):
            items = value
        if isinstance(items, dict):
            items = [items]
        checks = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, ConclusionCheck):
                item = item.model_dump()
            if not isinstance(item, dict):
                continue
            conclusion = reply_text(item.get("conclusion", item.get("summary")))
            limitation = reply_text(item.get("limitation", item.get("limitations")))
            cited = item.get("evidence_ids", item.get("evidence"))
            ids = reply_evidence_ids(cited)
            if len(conclusion) >= 2 and ids:
                checks.append({"conclusion": conclusion, "limitation": limitation, "evidence_ids": ids})
        follow_up = value.get("follow_up")
        if isinstance(follow_up, str):
            follow_up = [follow_up]
        suggestions = []
        if isinstance(follow_up, list):
            suggestions = [item.strip() for item in follow_up if isinstance(item, str) and item.strip()]
        figures = value.get("figures")
        return {"checks": checks, "follow_up": suggestions,
                "figures": [v for v in figures if isinstance(v, str)] if isinstance(figures, list) else []}


def reply_text(value):
    if isinstance(value, list):
        return "\n".join(item.strip() for item in value if isinstance(item, str) and item.strip())
    return value.strip() if isinstance(value, str) else ""


def reply_evidence_ids(value):
    tokens = value if isinstance(value, list) else [value]
    ids = []
    for token in tokens:
        if isinstance(token, dict):
            token = token.get("id")
        if not isinstance(token, str) and type(token) is not int:
            continue
        text = unicodedata.normalize("NFKC", str(token)).strip().upper()
        if re.fullmatch(r"#?\d{1,6}", text):
            ids.append(f"R{int(text.lstrip('#')):03d}")
            continue
        for prefix, number in re.findall(r"(?<![A-Z\d])([A-Z])[\s#_-]*(\d{1,6})(?![A-Z\d])", text):
            ids.append(f"{prefix}{int(number):03d}")
    return list(dict.fromkeys(ids))


def format_stat(value):
    if isinstance(value, Real) and isfinite(value):
        return f"{value:.6g}"
    return None


def conclusion_context(result, plan):
    evidence = []

    def add(text):
        evidence.append({"id": f"R{len(evidence) + 1:03d}", "text": text})

    add(f"输入 {result.n_input:,} 行，纳入 {result.n_used:,} 行，排除 {result.n_dropped:,} 行。")
    if plan.kind in {"multiple_response", "kmeans", "arima"}:
        from .study_report import step_findings
        for finding in step_findings(plan, result):
            add(finding)
    for stats in (result.metrics, result.diagnostics):
        for label, value in list(stats.items())[:32]:
            if (formatted := format_stat(value)) is not None:
                add(f"{label} = {formatted}")
    for warning in result.warnings[:10]:
        add(warning[:300])

    for name, table in result.tables.items():
        if name.startswith("频数_") and "频数" in table:
            if not table.empty:
                add(f"「{name}」有 {len(table)} 个频数条目，最高频数 {table['频数'].max():g}。")
        elif name in AGGREGATE_TABLES:
            if len(table) > 4 or table.shape[1] > 10:
                add(f"「{name}」摘录前 4 条汇总及前 10 列。完整结果见本机表格。")
            for index, row in enumerate(table.iloc[:4, :10].itertuples(index=False, name=None), 1):
                values = []
                for label, value in zip(table.columns, row):
                    if (formatted := format_stat(value)) is not None:
                        values.append(f"{label} = {formatted}")
                    elif label in {"变量", "分组", "组别", "条件", "比较", "group1", "group2"} and isinstance(value, str):
                        values.append(f"{label} {value[:80]}")
                if values:
                    add(f"「{name}」第 {index} 项 · " + "、".join(values))
        if len(evidence) >= 72:
            break
    return {
        "method": result.method,
        "question": plan.question,
        "design": plan.design,
        "research_notes": plan.research_notes,
        "alpha": plan.alpha,
        "outcome": plan.outcome,
        "group": plan.group,
        "evidence": evidence,
    }


def study_conclusion_context(completed, provenance=None):
    provenance = provenance or {}
    steps_record = provenance.get("steps") or []
    adopted = provenance.get("adopted_proposal") or {}
    limits = adopted.get("question_limits", {})
    categories = {(record.get("proposal_step") or {}).get("supporting_only", False)
                  for record in steps_record}
    guard = {"question_limits": limits, "only_supporting_evidence": categories == {True}} if limits else {}
    if categories == {True}:
        guard["question"] = "解读实际执行的当前样本参考统计。"
    if len(completed) == 1:
        _, plan, result, _ = completed[0]
        return {**conclusion_context(result, plan), **guard}
    evidence = []
    steps = []
    per_step = max(2, min(10, 120 // len(completed)))
    first_plan = completed[0][1]
    for index, (_, plan, result, _) in enumerate(completed, 1):
        record = steps_record[index - 1] if index <= len(steps_record) else {}
        number = record.get("original_step", index)
        proposal = record.get("proposal_step") or {}
        context = conclusion_context(result, plan)
        facts = context["evidence"]
        references = []
        for fact in facts[:per_step]:
            identifier = f"R{len(evidence) + 1:03d}"
            evidence.append({"id": identifier, "text": f"第 {number} 步 · {result.method} · {fact['text']}"})
            references.append(identifier)
        steps.append({"step": number, "method": result.method, "outcome": plan.outcome, "group": plan.group,
                      "variables": plan.variables, "predictors": plan.predictors, "covariates": plan.covariates,
                      "supporting_only": proposal.get("supporting_only", False),
                      "question_ids": proposal.get("question_ids", []),
                      "alpha": plan.alpha, "evidence_ids": references,
                      "additional_evidence_in_local_report": len(facts) > per_step})
    return {"method": "多步骤数据分析", "question": first_plan.question, "design": first_plan.design,
            "steps": steps, "evidence": evidence, **guard}


def review_conclusion(config, context):
    prompt = (
        "复核已完成的统计分析能支持哪些结论。按给定的研究问题、方法、设计和实际汇总作答。"
        "每项 checks 给出可直接沟通的结论措辞、重要局限和支持它的 evidence_ids。"
        "说明估计方向、不确定性和研究条件，区分统计显著性、实际意义、预测表现与因果推断。"
        "未提供依据时说明需要补查内容，避免推断不存在的数值或诊断结果。"
        "数字由应用展示，正文只陈述判断。请用中文返回 1–4 条 checks，每条引用 1–5 个当前 evidence 的 R 编号。"
        "follow_up 给出最多 3 条可操作的核对项，没有则填 []。只输出一个工具结果或一个 JSON 对象。"
        '结构示例 {"checks":[{"conclusion":"结论表述","limitation":"适用范围","evidence_ids":["R001"]}],"follow_up":[]}。'
        "示例只说明格式，实际只引用当前证据清单里能支持判断的编号。"
    )
    if context.get("available_figures"):
        prompt += ("若补充图形有助于解释本次结论，figures 返回 available_figures 中对应的键。"
                   "按实际解释需要选择，已有图表足够时填空数组。")
    if "steps" in context:
        prompt += ("请综合直接回答研究问题的步骤，写明结论所对应的步骤、有效样本和局限。"
                   "各步骤有效样本可能不同，不能将不同统计口径直接合并，也不要将探索性或重复试验解释为确认性证据。"
                   "提供的依据为摘录，缺少判断所需证据时说明需要查看本机完整结果。")
    if context.get("question_limits"):
        prompt += ("question_limits 中的原研究问题尚未回答，不得用现状参考或其他字段代答。"
                   "为这些问题仅说明具体数据缺口。标记 supporting_only 的步骤仅可作当前样本的描述。")
    valid = {item["id"] for item in context["evidence"]}
    best = None
    for attempt in range(2):
        try:
            review = structured_call(config, prompt, context, ConclusionReview)
        except (JSONDecodeError, ValidationError):
            reason = "回复中没有可读取的带依据结论。请返回 checks 数组，每条带 conclusion 和 evidence_ids。"
        except ValueError:
            if best is not None:
                return best
            raise
        else:
            supported = [check for check in review.checks if set(check.evidence_ids) <= valid]
            if supported:
                parsed = review.model_copy(update={
                    "checks": supported[:4],
                    "figures": [key for key in dict.fromkeys(review.figures) if key in context.get("available_figures", {})],
                    "follow_up": list(dict.fromkeys(review.follow_up))[:3],
                })
                if len(supported) == len(review.checks):
                    return parsed
                if best is None or len(parsed.checks) >= len(best.checks):
                    best = parsed
            unknown = list(dict.fromkeys(key for check in review.checks for key in check.evidence_ids if key not in valid))
            reason = "这些编号不属于本次结果：" + "、".join(unknown[:8]) + "。请只照抄本次清单中的 R 编号。"
        if not attempt:
            prompt += f"上次回复需要修正。{reason}"
    if best is not None:
        return best
    raise ValueError("两次回复均未提供能与本次统计依据核对的解读。可重新生成或换用另一模型。")
