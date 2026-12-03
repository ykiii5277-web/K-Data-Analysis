"""Assemble data-grounded study reports and optional sensitivity checks."""
import base64
import html
import re

import numpy as np
import pandas as pd

from .catalog import method_path
from .analysis_types import needs_outcome
from .manual_parameters import FIELD_ROLES, parameter_captions, variable_label


SENSITIVITY_METHODS = {"anova", "group_comparison", "independent_t", "nonparametric",
                       "correlation", "regression", "crosstab"}


def duplicate_sensitivity(data, plan, result, dropped):
    """Re-run the same model after dropping exact duplicates in the full dataset."""
    if not dropped or plan.kind not in SENSITIVITY_METHODS:
        return
    from .analysis import run_analysis

    keep = np.ones(len(data), dtype=bool)
    keep[dropped] = False
    try:
        alternative = run_analysis(data.iloc[keep], plan)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.warnings.append(f"重复记录敏感性复核无法完成。{exc}")
        return
    metrics = [(key, result.metrics[key], alternative.metrics[key])
               for key in ("p", "相关系数", "均值差", "R²") if key in result.metrics and key in alternative.metrics]
    rows = [{"指标": "有效记录数", "保留所有记录": result.n_used, "相同记录各留一条": alternative.n_used}]
    rows.extend({"指标": key, "保留所有记录": original, "相同记录各留一条": adjusted}
                for key, original, adjusted in metrics)
    result.tables["重复记录敏感性"] = pd.DataFrame(rows)
    result.notes.append(f"重复记录复核　主分析保留原记录；对照按全表字段识别完全相同行，移去 {len(dropped)} 行后重跑同一方法。")
    for key, original, adjusted in metrics:
        if key == "p" and (original < plan.alpha) != (adjusted < plan.alpha):
            result.warnings.append(f"总体 p 值由 {original:.4g} 变为 {adjusted:.4g}，跨过 α={plan.alpha:g}，结论对重复记录口径敏感。")
    for table_name in ("两两秩比较", "两两比较"):
        first, second = result.tables.get(table_name), alternative.tables.get(table_name)
        if first is None or second is None:
            continue
        column = next((key for key in first if key.endswith("校正p") and key in second), None)
        if column is None:
            continue
        both = first[["比较", column]].merge(second[["比较", column]], on="比较", how="outer",
                                            suffixes=("（全记录）", "（相同记录各留一条）"))
        original, adjusted = both.iloc[:, 1], both.iloc[:, 2]
        changed = original.notna() & adjusted.notna() & ((original < plan.alpha) != (adjusted < plan.alpha))
        both["口径变化"] = np.where(changed, "跨过显著性阈值", "")
        result.tables["两两比较的重复记录复核"] = both
        for label, p, q in both.loc[changed].iloc[:, :3].itertuples(index=False, name=None):
            result.warnings.append(f"{label} 的两两比较校正 p 值由 {p:.4g} 变为 {q:.4g}，作为探索性发现。")


def step_findings(plan, result):
    """Return headline candidates tied to concrete result tables or metrics."""
    findings = []
    if "相关系数" in result.metrics:
        label = "Spearman ρ" if plan.correlation_method == "spearman" else "Pearson r"
        findings.append(f"「{plan.outcome}」与「{plan.predictors[0]}」的 {label} 为 "
                        f"{result.metrics['相关系数']:.3g}（有效成对记录 {result.n_used:,} 条）。")
    if "R²" in result.metrics and "调整R²" in result.metrics:
        findings.append(f"「{plan.outcome}」模型在 {result.n_used:,} 条记录上的样本内 R² 为 "
                        f"{result.metrics['R²']:.3g}。系数区间及不可估计项见回归系数表。")
    if plan.group and "p" in result.metrics:
        findings.append(f"「{plan.outcome}」按「{plan.group}」比较，主检验 p={result.metrics['p']:.4g}"
                        f"（有效记录 {result.n_used:,} 条，α={plan.alpha:g}）。")
    if plan.kind == "ordinal" and plan.primary_term:
        estimates = result.tables.get("有序模型估计")
        if estimates is not None and "较高类别 OR" in estimates:
            primary = estimates.loc[estimates["变量与对照"].map(
                lambda value: value == plan.primary_term or value.startswith(plan.primary_term + "｜"))]
            usable = primary.dropna(subset=["较高类别 OR", "区间下限", "区间上限"])
            if not usable.empty:
                row = usable.iloc[-1]
                findings.append(f"「{plan.outcome}」在 {result.n_used:,} 条记录中，"
                                f"{row['变量与对照']}的较高类别 OR 为 {row['较高类别 OR']:.3g}，"
                                f"{(1-plan.alpha):.0%} 区间为 {row['区间下限']:.3g}–{row['区间上限']:.3g}。"
                                "完整对照见估计表，含协变量时为调整后的关联。")
            if len(primary) != len(usable):
                findings.append(f"「{plan.outcome}」有 {len(primary)-len(usable)} 个主要对照的共同 OR 无法可靠解释，详见各分界诊断。")
    baseline = result.tables.get("独立测试集基线对照")
    if baseline is not None:
        metric = baseline.columns[1]
        findings.append(f"预测「{plan.outcome}」的留出集{metric}为 {baseline.iloc[1, 1]:.3g}，"
                        f"同一留出集的简单基线为 {baseline.iloc[0, 1]:.3g}（{result.metrics['测试样本数']:,} 条）。")
    if plan.validate_clusters and "群体画像" not in result.tables:
        findings.append("候选分群未通过区分度、规模和稳定性筛选。")
    if plan.validate_forecast and "未来分期预测" not in result.tables:
        findings.append("候选在同跨度留出检验中弱于末值基线，暂未给出外推值。")
    if plan.kind == "normality":
        for label, value in result.diagnostics.items():
            if "Shapiro-Wilk" in label:
                findings.append(f"「{plan.outcome}」的 Shapiro–Wilk p={value:.4g}（{result.n_used:,} 条）；结合 Q–Q 图判断偏离形态。")
                break
    for name, table in result.tables.items():
        if table.empty:
            continue
        if name.startswith("频数_") and {"取值", "频数", "总百分比"} <= set(table.columns):
            row = table.iloc[table["频数"].argmax()]
            findings.append(f"「{name.removeprefix('频数_')}」记录最多的取值为「{row['取值']}」，"
                            f"{int(row['频数']):,}/{result.n_input:,} 条（{row['总百分比']:.2f}%）。")
        if name == "描述统计" and "中位数" in table:
            counts = table["n"]
            if len(table) > 1 and plan.group:
                findings.append(f"按「{plan.group}」汇总，实际纳入 {table['分组'].nunique()} 组；"
                                f"各字段分组统计每项有 {int(counts.min()):,}–{int(counts.max()):,} 条有效记录。")
            elif len(table) == 1:
                row = table.iloc[0]
                findings.append(f"「{plan.outcome}」中位数 {row['中位数']:.4g}（{int(row['n']):,} 条）。")
        if name == "多选响应":
            leaders = table.loc[table["选择次数"].eq(table["选择次数"].max())]
            first = leaders.iloc[0]
            options = "、".join(f"「{value}」" for value in leaders["选项"])
            findings.append(f"当前样本中，{options}选择人数最多，为 {int(first['选择次数']):,} 人"
                            f"（{first['个案百分比']:.2f}%，分母 {result.metrics['个案分母']:,} 人）。")
        if name == "群体画像":
            first = table.iloc[0]
            findings.append(f"在 {result.n_used:,} 条完整记录中得到 {len(table)} 个探索性画像。"
                            f"人数最多的画像有 {int(first['人数']):,} 人（{first['样本占比（%）']:.1f}%）。")
        if name == "未来分期预测":
            last = table.iloc[-1]
            findings.append(f"「{plan.outcome}」到 {last['时点']} 的点预测为 {last['点预测']:.4g}。"
                            f"同跨度末段留出 MAE 为 {result.metrics['留出MAE']:.4g}，"
                            f"末值基线为 {result.metrics['末值基线MAE']:.4g}。")
    return findings


def study_blocks(completed, source, provenance, frame, codebook, cleaning):
    """Use the same ordered report content for standalone and exported formats."""
    fields = {}
    steps = provenance.get("steps", [])
    adopted = provenance.get("adopted_proposal") or {}
    limits = adopted.get("question_limits", {})
    questions = provenance.get("research_directions") or adopted.get("questions") or list(dict.fromkeys(
        plan.question for _, plan, _, _ in completed if plan.question))
    matches, other = [[] for _ in questions], []
    headlines = []
    for index, (_, plan, result, origin) in enumerate(completed, 1):
        record = steps[index - 1] if index <= len(steps) else {}
        proposal = record.get("proposal_step") or {}
        roles = [plan.outcome, plan.group, plan.batch, plan.subject, plan.time, plan.event,
                 *plan.variables, *plan.predictors, *plan.covariates, *plan.instruments, *plan.cost_variables]
        names = list(dict.fromkeys(name for name in roles if name in frame))
        fields.update(dict.fromkeys(names))
        findings = step_findings(plan, result)
        number = record.get("original_step", index)
        support = bool(proposal.get("supporting_only"))
        if support:
            findings = ["现状参考。"+text for text in findings]
        headlines.extend((number, text) for text in findings)
        refs = set(proposal.get("question_ids", []))
        indices = [i for i, question in enumerate(questions)
                   if f"Q{i+1:02d}" in refs or (not refs and f"Q{i+1:02d}" not in limits
                                               and plan.outcome and plan.outcome in question)]
        item = (number, plan, result, origin, proposal, names, findings)
        if indices:
            for i in indices:
                matches[i].append(item)
        else:
            other.append(item)

    yield "h2", "主要发现"
    if limits:
        yield "p", f"{len(limits)} 项研究问题仍超出本次可回答范围，具体缺口见「按研究问题核对」。"
    seen = set()
    for index, text in headlines:
        if index in seen:
            continue
        yield "li", f"{text} 见分析 {index}。"
        seen.add(index)
        if len(seen) == 4:
            break
    if not seen:
        yield "p", "当前结果需结合下列分析表阅读。"

    dataset = provenance.get("dataset") or {}
    original = dataset.get("source") or source
    sheet = dataset.get("sheet")
    scope = [("来源文件", original), ("工作表", sheet or ("未记录" if str(original).lower().endswith((".xlsx", ".xls", ".ods", ".xlsm")) else "单表输入")),
             ("分析数据", f"{len(frame):,} 行，{len(frame.columns):,} 列"),
             ("观察单位", dataset.get("observation_unit") or "以表格记录为单位；同一对象是否多次出现待确认"),
             ("样本设计", {"independent": "按独立样本处理（适用性取决于记录来源）",
                            "paired": "按配对或重复测量处理"}.get(completed[0][1].design, "观察设计待确认")),
             ("完全相同的行", int(frame.duplicated().sum())),
             ("整理记录", f"{len(cleaning or [])} 项，详见复现包")]
    dates = []
    for column, series in frame.items():
        if pd.api.types.is_datetime64_any_dtype(series) and series.notna().any():
            dates.append(f"{column} {series.min().isoformat()} 至 {series.max().isoformat()}")
    scope.append(("时间覆盖", "；".join(dates) if dates else "无可核对的完整起止时点"))
    scope.append(("缺失单元格", int(frame.isna().sum().sum())))
    yield "h2", "数据口径"
    yield "table", pd.DataFrame(scope, columns=["项目", "实际使用范围"])
    if fields:
        yield "table", pd.DataFrame([
            {"分析字段": name, "原字段": info.get("original") or name,
             "单位": info.get("unit") or "未注明",
             "记录数": int(frame[name].notna().sum()),
             "字段说明": info.get("description") or "待核实"}
            for name in fields for info in [codebook.get(name, {})]
        ])
    if assessment := adopted.get("assessment"):
        yield "h2", "方法选择依据"
        for item in assessment:
            yield "li", item
    yield "h2", "按研究问题核对"
    for index, (question, matched) in enumerate(zip(questions, matches), 1):
        yield "h3", f"{index}. {question}"
        if limit := limits.get(f"Q{index:02d}"):
            yield "p", f"尚未回答原问题。{limit}"
        elif not matched:
            yield "p", "当前执行清单没有可确认对应到此问题的分析。下方列出实际执行项供核查。"
        for number, plan, result, origin, proposal, names, findings in matched:
            fallback = ("现状参考。该步骤输出和适用限制见相应分析表。" if proposal.get("supporting_only")
                        else "该步骤输出和适用限制见相应分析表。")
            yield "li", (" ".join(findings[:2]) or fallback) + f" 见分析 {number}（{result.method}）。"
    if other:
        yield "p", "未明确归入单一问题的补充步骤：" + "、".join(str(item[0]) for item in other) + "。"
    yield "p", "以下为既有样本的统计结果。凡由本数据探索得到的关系，适用范围止于当前记录。比率、趋势或因果结论需核对暴露、观测覆盖与研究设计。"
    yield "h2", "实际计算与复核"
    for index, (_, plan, result, origin) in enumerate(completed, 1):
        record = steps[index - 1] if index <= len(steps) else {}
        number = record.get("original_step", index)
        yield "h3", f"分析 {number} · {result.method}"
        proposal = record.get("proposal_step") or {}
        chosen_path = result.method.split(" · ", 1)[0] if plan.validate_prediction else method_path(plan.kind)
        yield "p", f"方法路径　{chosen_path}"
        if proposal.get("supporting_only"):
            yield "p", "本步骤提供当前样本的相关基线。"
        yield "p", f"{origin}。输入 {result.n_input:,} 条，使用 {result.n_used:,} 条，排除 {result.n_dropped:,} 条。"
        for label, field in (("研究目标", "purpose"), ("选择原因", "reason"), ("需核实前提", "preconditions"),
                             ("解释局限", "cautions"), ("计划的验证与稳健性", "validation")):
            if value := proposal.get(field):
                yield "p", f"{label}　{value}"
        for label, field in (("已检查的数据条件", "data_checks"), ("候选方法比较", "alternatives")):
            if values := proposal.get(field):
                yield "p", f"{label}　{' '.join(values)}"
        if refs := proposal.get("evidence_ids"):
            yield "p", "探索依据　" + "、".join(refs)
        roles = []
        for role in FIELD_ROLES:
            value = getattr(plan, role)
            if value and (role != "outcome" or needs_outcome(plan.kind, plan.variables)):
                label = variable_label(plan.kind, "costs" if role == "cost_variables" else role)
                roles.append(f"{label} {value if isinstance(value, str) else '、'.join(value)}")
        if plan.subject:
            roles.append(f"配对标识 {plan.subject}")
        yield "p", "变量选取　" + " · ".join(roles)
        yield "p", "参数配置　" + " · ".join(parameter_captions(plan))
        if result.metrics:
            yield "table", pd.DataFrame(result.metrics.items(), columns=["指标", "结果"])
        if result.diagnostics:
            yield "h4", "计算诊断"
            yield "table", pd.DataFrame(result.diagnostics.items(), columns=["诊断项", "结果"])
        for name, table in result.tables.items():
            if plan.validate_prediction and name in {"样本划分", "测试集预测"}:
                continue
            yield "h4", name
            yield "table", table
        for warning in result.warnings:
            yield "li", warning
        for note in result.notes:
            if not note.startswith(("方法路径　", "研究目标　", "选择原因　", "参数配置　", "解释局限　", "探索依据　", "变量选取　",
                                    "验证与稳健性　", "已检查的数据条件　", "候选方法比较　")):
                yield "p", note
        yield "charts", index
    yield "h2", "结论与优先核实事项"
    for index, items in enumerate(matches, 1):
        text = limits.get(f"Q{index:02d}") or next(
            (text for _, _, _, _, proposal, _, findings in items if not proposal.get("supporting_only")
             for text in findings), "")
        yield "li", f"问题 {index}。{text or '现有步骤未提供可用于作答的核心数值。'}"
    for item in adopted.get("checks", []):
        yield "li", item
    quality = list(dict.fromkeys(warning for _, _, result, _ in completed for warning in result.warnings
                                 if "敏感" in warning or "校正 p 值由" in warning or "推断不可用" in warning))
    for item in quality:
        yield "li", item
    if missing := provenance.get("failed_steps"):
        for item in missing:
            yield "li", f"未完成 · {item}"
    if not questions:
        yield "p", "当前清单未指定研究问题。结论按实际执行的方法和有效记录汇报。"
    yield "p", "在复现包内运行 python reproduce.py 可重算统计表和图表。"


def write_study_report(directory, completed, provenance, frame, codebook, cleaning, source, charts, model=None):
    from .export import _markdown_table, fmt, render_conclusion_review

    title = "科研数据分析报告"
    md, body = [f"# {title}"], [f"<h1>{title}</h1>"]
    list_open = False
    for tag, value in study_blocks(completed, source, provenance, frame, codebook, cleaning):
        if tag != "li" and list_open:
            body.append("</ul>")
            list_open = False
        elif tag == "li" and not list_open:
            body.append("<ul>")
            list_open = True
        if tag == "table":
            body.append(value.to_html(index=False, escape=True, na_rep="—", float_format=fmt))
            md.append(_markdown_table(value))
        elif tag == "charts":
            for path in charts.get(value, []):
                label = {"qq_plot": "正态 Q–Q 图", "residuals": "残差与拟合值",
                         "coefficients": "系数与区间", "analysis_overview": "分析概览"}.get(path.stem, path.stem)
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                body.append(f'<figure><img alt="{html.escape(label)}" src="data:image/png;base64,{encoded}"></figure>')
                md.append(f"![{label}]({path.relative_to(directory).as_posix()})")
        else:
            text = html.escape(str(value)).replace("\n", "<br>")
            body.append(f"<{tag}>{text}</{tag}>")
            prefix = "#" * int(tag[1]) + " " if re.fullmatch(r"h[1-6]", tag) else "- " if tag == "li" else ""
            md.append(prefix + text)
    if list_open:
        body.append("</ul>")
    if model:
        if "error" in model:
            technical = f"模型解读未生成 · {model['model']}。{model['error']}"
            body.append(f"<p>{html.escape(technical)}</p>")
            md.append(technical)
        else:
            review = render_conclusion_review(model)
            body.append(review)
            md.append(review)
    style = ("body{font:16px/1.7 'Microsoft YaHei',sans-serif;max-width:1050px;margin:42px auto;padding:0 24px;color:#172b43}"
             "h1,h2{color:#156b60}h2{border-bottom:1px solid #dce4eb}table{border-collapse:collapse;display:block;overflow:auto}"
             "th,td{padding:6px 8px;border-bottom:1px solid #dce4eb;text-align:left}img{max-width:100%}figure{margin:22px 0}")
    (directory / "report.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>'
                                           f'<style>{style}</style><body>{"".join(body)}</body></html>', encoding="utf-8")
    (directory / "report.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
