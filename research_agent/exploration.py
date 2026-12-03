"""Compute descriptive evidence locally and let the selected model suggest research directions."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2b
from itertools import combinations
from json import JSONDecodeError
from typing import Literal
import re
import unicodedata

import numpy as np
import pandas as pd
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from requests import RequestException

from .analysis_types import eligible
from .providers import structured_call
from .survey import labeled_series, multiselect_labels
from .variable_info import TYPE_LABELS, calendar_order, infer_dictionary, is_calendar_label


CODE_SUFFIX = re.compile(r"(?:[ _\-]*(?:编码|序号|代码|code|number|num|id|index))$", re.I)
DIRECT_TRANSFORMS = {"copy", "standardize", "minmax", "log", "sqrt", "reverse"}
LEGACY_TRANSFORM_NAME = re.compile(r"^(.+?)_+(?:Z\s*标准化|0[–—-]1\s*归一化)$", re.I)
EXPLORATION_METHODS = {
    "quality": "缺失按空值计数。重复按所有列相同分组，每组从第二条起计入重复数。标签核对只用成对非空记录。",
    "missing": "缺失比例以全部记录为分母。同来源且缺失位置相同的列合并。",
    "numeric": "排除空值和无穷值，保留有限零值。分位数按线性插值计算，均值以有效记录数为分母。",
    "category": "逐列统计非空类别标签的频数，以该列有效记录数为分母。",
    "calendar": "按时间类别标签计数，以该列已收录的非空记录数为分母。",
    "multiple": "每条记录内同一选项只计一次，以本题有至少一个选项的记录数为分母。",
    "association": "仅使用两列均有效的记录，按平均并列秩计算 Spearman 相关；此处只作描述。",
    "groups": "仅使用组别和数值均有效的记录，各组至少 5 条，比较组内中位数。",
}


@dataclass(frozen=True)
class ChartData:
    title: str
    kind: str
    note: str
    x_label: str
    y_label: str = ""
    x: tuple = ()
    y: tuple = ()


def source_fields(column, book):
    info = book[column]
    record = info.get("processing_code", {})
    if record.get("operation") in DIRECT_TRANSFORMS:
        return [name for name in record.get("sources", []) if name in book]
    if match := LEGACY_TRANSFORM_NAME.fullmatch(column):
        source = match[1]
        if source in book and info.get("original") and info["original"] == book[source].get("original"):
            return [source]
    return []


def relation_sources(column, book):
    seen = set()
    pending = [column]
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(source_fields(name, book))
    return seen


def bar_chart(title, counts, note, unit):
    return ChartData(title, "bar", note, unit,
                     x=tuple(str(value) for value in counts.index), y=tuple(float(n) for n in counts))


def frequency_fact(column, counts, n, kind, variable_type):
    if kind == "multiple":
        most = "、".join(f"{str(label)[:70]} {count:,} 人（{count/n:.1%}）" for label, count in counts.head(3).items())
        text = f"「{column}」有 {n:,} 份有效多选作答，常见选项为{most}。以有效作答人数为分母。"
        note = f"共 {n:,} 人有效作答 · 一人可选多项"
        if len(counts) > 10:
            note += " · 展示选择最多的 10 项"
        rows = [{"变量": column, "选项": label, "选中人数": count, "有效作答": n} for label, count in counts.items()]
        return text, bar_chart(f"{column} · 多选构成", counts.head(10), note, "选中人数"), rows

    most = "、".join(f"{str(label)[:70]} {count:,} 条（{count/n:.1%}）" for label, count in counts.head(4).items())
    more = "，列出频数最高的 4 类" if len(counts) > 4 else ""
    text = f"「{column}」为{variable_type}，{n:,} 条有效记录，{len(counts)} 类{more}。{most}。"
    displayed = counts.head(12)
    note = f"共 {n:,} 条有效记录"
    if len(counts) > len(displayed):
        note += f" · 展示频数最高的 {len(displayed)} 类"
    if kind == "calendar":
        if len(counts) <= 12:
            displayed = calendar_order(counts)
        text += "百分比以已收录记录为分母。研究发生率需另核对各时段的观测或暴露量。"
        note += " · 按已收录记录计数"
    rows = [{"变量": column, "类型": variable_type, "有效记录": n, "类别数": len(counts),
             "最多类别": str(counts.index[0]), "最多类别占比": float(counts.iloc[0] / n)}]
    return text, bar_chart(f"{column} · 类别构成", displayed, note, "记录数"), rows


def distribution_chart(column, values):
    note = f"依据全部 {len(values):,} 条有效记录。"
    low, high = float(values.min()), float(values.max())
    if low == high:
        return bar_chart(f"{column} · 固定值", pd.Series({f"{low:.4g}": len(values)}), note, "记录数")
    scale = max(abs(low), abs(high))
    bins = min(24, max(5, int(np.sqrt(len(values)))))
    frequencies, edges = np.histogram(values.to_numpy()/scale, bins=bins)
    return ChartData(f"{column} · 直方图", "histogram", note, column, "记录数",
                     tuple(edges*scale), tuple(frequencies))


def numeric_fact_text(row):
    n, zero = row["有效记录"], row["零值数"]
    low, high = row["最小值"], row["最大值"]
    text = (f"「{row['变量']}」有效 {n:,} 条，中位数 {row['中位数']:.4g}，中间一半位于 "
            f"{row['Q1']:.4g} 至 {row['Q3']:.4g}，均值 {row['均值']:.4g}，范围 {low:.4g} 至 {high:.4g}。")
    if zero:
        text += f"零值 {zero:,} 条（占有效记录 {zero/n:.1%}）。"
    if low == high:
        text += "有效值相同。"
    return text


def group_fact_text(group, outcome, groups):
    low, high = groups[0], groups[-1]
    return (f"按「{group}」比较「{outcome}」，在至少 5 条成对有效记录的 {len(groups)} 个类别中，"
            f"{str(low[0])[:70]}的中位数为 {low[2]:.4g}（{low[1]:,} 条），"
            f"{str(high[0])[:70]}为 {high[2]:.4g}（{high[1]:,} 条）。"
            "组间样本量与观测条件应在正式比较前核对。")


def association_fact_text(x, y, n, rho):
    return f"「{x}」和「{y}」有 {n:,} 条成对有效记录，Spearman 秩相关为 {rho:.3f}。"


def missing_groups(frame, book):
    groups = defaultdict(list)
    count = len(frame)
    for column in frame:
        unavailable = frame[column].isna().to_numpy()
        excluded = int(unavailable.sum())
        if excluded and excluded / count >= .10:
            source = book[column].get("generation", {}).get("source") or column
            mask = blake2b(np.packbits(unavailable).tobytes(), digest_size=12).digest()
            groups[(source, excluded, mask)].append(column)
    return sorted(groups.items(), key=lambda item: item[0][1], reverse=True)


def select_evidence(facts):
    sections = ({"quality", "missing"}, {"numeric"}, {"category", "calendar"},
                {"multiple"}, {"association", "groups"})
    retained = set()
    for kinds in sections:
        retained.update(fact["id"] for fact in [item for item in facts if item["kind"] in kinds][:5])
    for fact in facts:
        if len(retained) >= 36:
            break
        retained.add(fact["id"])
    return [fact for fact in facts if fact["id"] in retained]


def calendar_category(column, info):
    names = (column, info.get("label", ""), info.get("original", ""))
    return any(is_calendar_label(name) for name in names)


def calendar_code_pairs(columns, book):
    names = {unicodedata.normalize("NFKC", name).strip().casefold(): name for name in columns}
    pairs = {}
    for name, column in names.items():
        if calendar_category(column, book[column]):
            base = CODE_SUFFIX.sub("", name)
            label = names.get(base) or names.get(base + "标签") or names.get(base + "名称")
            if label and label != column:
                pairs[column] = label
    return pairs


def duplicate_positions(frame):
    """List the first record and subsequent matches by 1-based data grid position."""
    positions = np.flatnonzero(frame.duplicated(keep=False).to_numpy())
    if not len(positions):
        return []
    rows = frame.iloc[positions]
    if len(rows.columns) == 1 and pd.api.types.is_object_dtype(rows.iloc[:, 0]):
        values = rows.iloc[:, 0]
        null_keys = {}
        # A single object column distinguishes missing sentinels in pandas duplicated().
        keys = values.map(lambda value: null_keys.setdefault(type(value), object()) if pd.isna(value) else value)
        groups = values.groupby(keys, sort=False, dropna=False).indices
    else:
        groups = rows.groupby(list(rows.columns), dropna=False, sort=False, observed=True).indices
    return sorted(tuple(int(positions[index]) + 1 for index in members)
                  for members in groups.values() if len(members) > 1)


def explore(frame, codebook=None):
    book = codebook if codebook and all(c in codebook for c in frame) else infer_dictionary(frame, codebook)
    numeric, categories, facts = {}, {}, []
    numeric_rows, category_rows, multiple_rows = [], [], []
    charts = {"quality": [], "distribution": [], "relationships": []}
    category_charts = []

    def add(kind, fields, text, priority, *, metrics=None, chart=None):
        fact = {"id": f"E{len(facts) + 1:03d}", "kind": kind, "fields": list(fields),
                "text": text, "priority": priority, "method": EXPLORATION_METHODS[kind],
                "variable_types": {column: "时间类别" if calendar_category(column, book[column])
                                   else TYPE_LABELS[book[column]["variable_type"]] for column in fields}}
        if metrics is not None:
            fact["metrics"] = metrics
        if chart is not None:
            fact["chart"] = chart
        facts.append(fact)

    count = len(frame)
    missing_by_column = frame.isna().sum()
    missing = int(missing_by_column.sum())
    duplicate_groups = duplicate_positions(frame)
    duplicates = sum(len(group) - 1 for group in duplicate_groups)
    summary = f"{count:,} 条记录 · {len(frame.columns)} 个变量 · {missing:,} 个缺失单元格 · {duplicates:,} 条完全重复记录"
    if missing:
        add("quality", (), f"有 {int(missing_by_column.gt(0).sum()):,} 列出现缺失。可结合原始记录核对跳题、未填写或整理规则。", 65)
    if duplicates:
        add("quality", (), f"有 {duplicates:,} 条完全重复记录，分成 {len(duplicate_groups):,} 组。"
            "可在「数据质量」查看首行与重复行的行号。现有记录默认保留，如需调整可返回编辑数据集。", 67)

    code_pairs = calendar_code_pairs(frame.columns, book)
    for code, label in code_pairs.items():
        pairs = frame[[code, label]].dropna()
        if pairs.empty:
            continue
        code_counts = pairs.groupby(label, observed=True)[code].nunique()
        label_counts = pairs.groupby(code, observed=True)[label].nunique()
        mismatched_labels = int(code_counts.gt(1).sum())
        mismatched_codes = int(label_counts.gt(1).sum())
        if mismatched_labels or mismatched_codes:
            add("quality", (label, code),
                f"「{label}」和「{code}」有 {len(pairs):,} 条成对有效记录。"
                f"其中 {mismatched_labels} 个原始类别对应多个编码，{mismatched_codes} 个编码对应多个原始类别。"
                "下列分组统计采用原始标签。使用编码前应核对来源和转换规则。", 99)

    for column in frame:
        info = book[column]
        series = frame[column]
        is_calendar = calendar_category(column, info)
        if is_calendar or eligible(series, info, "category"):
            labels = labeled_series(series, info)
            counts = labels.value_counts()
            n = int(counts.sum())
            if not n:
                continue
            categories[column] = labels
            kind = "calendar" if is_calendar else "category"
            variable_type = "时间类别" if is_calendar else TYPE_LABELS[info["variable_type"]]
            text, chart, rows = frequency_fact(column, counts, n, kind, variable_type)
            category_rows.extend(rows)
            if column in code_pairs:
                continue
            parent = info.get("generation", {}).get("source")
            if parent in book and book[parent].get("answer_kind") == "多选":
                del categories[column]
                continue
            priority = 72 if is_calendar else 38 + 20 * float(counts.iloc[0] / n)
            add(kind, (column,), text, priority, chart=chart,
                metrics={"有效记录": n, "频数": list(counts.items())})
            category_charts.append((priority, chart))
        elif eligible(series, info, "numeric"):
            values = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            n = len(values)
            if not n:
                continue
            numeric[column] = values
            q1, median, q3 = values.quantile([.25, .5, .75])
            minimum, maximum = values.min(), values.max()
            mean, zero = values.mean(), int(values.eq(0).sum())
            row = {"变量": column, "有效记录": n, "中位数": median, "Q1": q1, "Q3": q3,
                   "均值": mean, "最小值": minimum, "最大值": maximum, "零值数": zero}
            numeric_rows.append(row)
            priority = 35 + 38 * zero / n
            if n >= 12 and maximum > minimum and abs(mean - median) > max(q3 - q1, 1e-10):
                priority += 22
            if source_fields(column, book):
                priority -= 18
            add("numeric", (column,), numeric_fact_text(row), priority, metrics=row,
                chart=distribution_chart(column, values))
        elif info.get("answer_kind") == "多选":
            selections = multiselect_labels(series, info["separator"])
            n = int(selections.map(bool).sum())
            if not n:
                continue
            counts = selections.explode().dropna().value_counts()
            text, chart, rows = frequency_fact(column, counts, n, "multiple", "")
            multiple_rows.extend(rows)
            add("multiple", (column,), text, 60, chart=chart,
                metrics={"有效记录": n, "频数": list(counts.items())})
            category_charts.append((60, chart))

    grouped_missing = missing_groups(frame, book)
    missing_labels, rates = [], []
    for (source, excluded, _), columns in grouped_missing:
        if len(columns) > 1:
            name = f"{source} · {len(columns)} 列"
            text = f"「{source}」相关的 {len(columns)} 列在同一批 {excluded:,} 条记录中缺失（{excluded/count:.1%}）。"
        else:
            name = columns[0]
            text = f"「{name}」缺失 {excluded:,} 条（{excluded/count:.1%}）。"
        add("missing", tuple(columns[:8]), text, 66 + 15 * excluded / count)
        missing_labels.append(name)
        rates.append(100*excluded/count)
    if rates:
        chart_note = "每列以全部记录为分母 · 同来源且缺失记录相同的列合并展示"
        if len(rates) > 8:
            chart_note += " · 展示缺失率最高的 8 项"
        chart_note += (f"。此次检查到 {missing:,} 个缺失单元格，确认无误后可继续分析，"
                       "如需修正，请点击右下角「返回编辑数据集」。")
        charts["quality"].append(bar_chart("高缺失字段", pd.Series(rates[:8], index=missing_labels[:8]),
                                         chart_note, "缺失比例（%）"))

    priorities = {fact["fields"][0]: fact["priority"] for fact in facts if fact["kind"] == "numeric"}
    charts["distribution"] = [fact["chart"] for fact in sorted(facts, key=lambda fact: -fact["priority"])
                              if fact["kind"] == "numeric"]
    charts["distribution"].extend(chart for _, chart in sorted(category_charts, key=lambda item:item[0], reverse=True))
    measures = sorted((c for c, values in numeric.items() if len(values) >= 12 and values.nunique() > 1),
                      key=priorities.get, reverse=True)[:8]
    sources = {c: relation_sources(c, book) for c in measures}
    relations = []
    for x, y in combinations(measures, 2):
        if sources[x] & sources[y]:
            continue
        paired = pd.concat([numeric[x], numeric[y]], axis=1).dropna()
        if len(paired) < 12 or min(paired.nunique()) < 2:
            continue
        rho = paired[x].corr(paired[y], method="spearman")
        if np.isfinite(rho) and abs(rho) >= .20:
            relations.append((abs(rho), x, y, rho, len(paired)))
    for _, x, y, rho, n in sorted(relations, reverse=True)[:6]:
        paired = pd.concat([numeric[x], numeric[y]], axis=1).dropna()
        visible = paired.sample(1200, random_state=42) if len(paired) > 1200 else paired
        note = f"成对有效记录 {n:,} 条 · Spearman ρ = {rho:.3f}"
        if len(visible) < n:
            note += " · 图中抽样展示 1,200 个点"
        chart = ChartData(f"{x} × {y}", "scatter", note, x, y, tuple(visible[x]), tuple(visible[y]))
        add("association", (x, y), association_fact_text(x, y, n, rho), 61 + abs(rho) * 22,
            metrics={"有效记录": n, "秩相关": rho}, chart=chart)
        charts["relationships"].append(chart)

    groups = [c for c, values in categories.items() if c not in code_pairs and 2 <= values.nunique() <= 12][:8]
    comparisons = []
    for group in groups:
        for outcome in measures[:5]:
            paired = pd.concat([categories[group], numeric[outcome]], axis=1).dropna()
            counts = paired.groupby(group, observed=True)[outcome].agg(["size", "median"])
            usable = counts[counts["size"] >= 5].sort_values("median")
            if len(usable) < 2:
                continue
            low, high = usable.iloc[0], usable.iloc[-1]
            difference = high["median"] - low["median"]
            if difference <= 0:
                continue
            spread = float(paired[outcome].quantile(.9) - paired[outcome].quantile(.1))
            if spread <= 0:
                continue
            comparisons.append((min(20., 15 * difference / spread), group, outcome, usable))
    for score, group, outcome, usable in sorted(comparisons, key=lambda item:item[0], reverse=True)[:6]:
        rows = [(name, int(n), float(median)) for name, (n, median) in usable.iterrows()]
        labels = [f"{name}（{n:,} 条）" for name, n, _ in rows]
        by_group = pd.Series([median for _, _, median in rows], index=labels)
        chart = bar_chart(f"{outcome} · 按{group}分组", by_group,
                          "展示至少有 5 条成对有效记录的组", "组内中位数")
        add("groups", (group, outcome), group_fact_text(group, outcome, rows), 54 + score,
            metrics={"组别": rows}, chart=chart)
        charts["relationships"].append(chart)

    facts.sort(key=lambda fact: fact["priority"], reverse=True)
    evidence = select_evidence(facts)
    for index, fact in enumerate(evidence, 1):
        fact["id"] = f"E{index:03d}"
    note = "这些是当前数据的描述性观察。正式推断前需核对样本来源、独立性和研究设计，此处未进行显著性筛选。"
    return {"summary": summary, "counts": (count, len(frame.columns), missing, duplicates),
            "duplicate_groups": duplicate_groups,
            "evidence": evidence, "note": note, "charts": charts,
            "questions": [fact["text"] for fact in evidence[:3]] or [note],
            "numeric": pd.DataFrame(numeric_rows), "categorical": pd.DataFrame(category_rows),
            "multiple": pd.DataFrame(multiple_rows)}


class ExplorationDirection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=2, max_length=130)
    evidence_ids: list[str] = Field(min_length=1, description="按相关性排列的 1 至 4 个本次统计依据编号。")
    rationale: str = Field(default="", max_length=240, description="用简体中文说明依据为何值得继续研究。")
    next_step: str = Field(min_length=2, max_length=170)
    check: str = Field(min_length=2, max_length=170)


class ExplorationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    kind: Literal["calculation", "method"]
    concern: str = Field(min_length=2, max_length=240)
    rationale: str = Field(min_length=2, max_length=420)
    check: str = Field(min_length=2, max_length=240)


class ExplorationReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: list[str] = Field(description="优先关注的本次观察编号，最多 6 个。")
    issues: list[ExplorationIssue] = Field(default_factory=list, description="需要复核的具体问题，按证据编号指出。")


class ResearchDirections(BaseModel):
    model_config = ConfigDict(extra="forbid")
    directions: list[ExplorationDirection] = Field(description="最多 4 个不同的研究方向。")


def normalize_evidence_ids(ids):
    normalized = []
    for value in ids:
        value = unicodedata.normalize("NFKC", value).strip().upper()
        match = re.fullmatch(r"E([0-9]{1,3})", value)
        normalized.append(f"E{int(match[1]):03d}" if match else value)
    return list(dict.fromkeys(normalized))


def model_exploration(summary, config, checks=None):
    evidence = {item["id"]: item for item in summary["evidence"]
                if (check := (checks or {}).get(item["id"])) is None or check.differs}
    if not evidence:
        return ExplorationReview(findings=[])
    checked_evidence = []
    for item in evidence.values():
        entry = {key: item[key] for key in ("id", "kind", "fields", "text", "method", "variable_types",
                                            "review_status", "review_note") if key in item}
        check = (checks or {}).get(item["id"])
        if check is not None:
            entry["independent_check"] = {"method": check.method, "result": check.replacement["text"],
                                          "agreement": "differs" if check.differs else "matches",
                                          "differences": check.differences}
        checked_evidence.append(entry)
    payload = {"overview": summary["summary"], "evidence": checked_evidence}
    prompt = (
        "你在复核数据集的初步探索。先逐项检查给出的统计口径、变量适用性、分母、缺失/零值处理、"
        "成对样本选择及聚合逻辑，并对照本机提供的独立复算。不要默认原统计正确。"
        "用 issues 指出具体疑点、判断依据和查验方法，只针对给出的编号。"
        "有复算差异或具体计算疑点用 calculation；需要判断样本、编码或统计口径的问题用 method。"
        "说明是已发现的差异还是有待核对的假设，不根据汇总猜测逐条数据或代写数值。"
        "如果没有发现具体问题，issues 可以留空。用户已核对的条目见 review_status。"
        "问题、理由和核对方式均用简体中文。只引用 evidence 提供的编号。当前只复核依据。"
    )
    for attempt in range(2):
        try:
            reply = structured_call(config, prompt, payload, ExplorationReview)
        except (ValidationError, JSONDecodeError):
            prompt += "\n请按规定字段重新提交复核意见。"
            continue
        findings = [key for key in normalize_evidence_ids(reply.findings) if key in evidence]
        issues = []
        for issue in reply.issues:
            key, = normalize_evidence_ids([issue.evidence_id])
            if key in evidence and all(re.search(r"[\u3400-\u9fff]", text)
                                       for text in (issue.concern, issue.rationale, issue.check)):
                issues.append(issue.model_copy(update={"evidence_id": key}))
        if len(issues) == len(reply.issues) or attempt:
            return ExplorationReview(findings=findings[:6], issues=issues[:8])
        prompt += "\n上次部分编号或说明未通过校验，请使用有效编号和简体中文。"
    raise ValueError("模型未返回有效的复核意见。")


def model_research_directions(facts, config):
    evidence = {item["id"]: item for item in facts}
    if not evidence:
        return []
    payload = {"evidence": [{key: item[key] for key in ("id", "kind", "fields", "text", "method",
                                                        "review_status", "review_note") if key in item}
                            for item in facts]}
    prompt = (
        "仅基于结论栏提供的认可依据，提出最多四个具体且不同的研究问题。每个问题引用一到四个相关依据编号。"
        "用简体中文说明为什么值得研究、下一步如何核验，以及至少一项需核对的条件。"
        "用户添加的依据作为研究线索。只用提供的事实和字段，不凭空补充数字或结论。"
        "月和星期是类别，记录占比不代表发生率。描述统计不支持直接声称显著或因果。"
    )
    fallback = None
    retry_note = ""
    for _ in range(2):
        try:
            review = structured_call(config, prompt + retry_note, payload, ResearchDirections)
        except (ValidationError, JSONDecodeError):
            retry_note = "\n上次回复的格式未通过检查。请按规定的字段与格式重新提交简体中文建议。"
            continue
        except (APIError, RequestException):
            if fallback is None:
                raise
            break

        directions = []
        needs_repair = False
        for direction in review.directions:
            ids = normalize_evidence_ids(direction.evidence_ids)
            prose = (direction.question, direction.next_step, direction.check)
            if direction.rationale:
                prose += (direction.rationale,)
            if not all(key in evidence for key in ids) or not all(re.search(r"[\u3400-\u9fff]", item) for item in prose):
                needs_repair = True
                continue
            directions.append(direction.model_copy(update={"evidence_ids": ids[:4]}))

        if directions:
            checked = directions[:4]
            if not needs_repair:
                return checked
            if fallback is None or len(checked) > len(fallback):
                fallback = checked
        retry_note = "\n上次回复缺少建议，或有编号或语言不符合要求。请核对并用简体中文重新提交。"

    if fallback is not None:
        return fallback
    raise ValueError("模型回复经过重新核对后仍未生成可用的中文建议。可以继续查看本机统计。")



def local_research_directions(facts):
    """Derive questions from the accepted observations and their statistical roles."""
    results, used_groups = [], set()
    ranked = sorted(facts, key=lambda item: (item["kind"] != "custom", -item.get("priority", 0)))
    for fact in ranked:
        kind, fields = fact["kind"], fact["fields"]
        group = {"calendar": "category", "multiple": "category", "missing": "quality"}.get(kind, kind)
        if group in used_groups:
            continue
        if kind == "groups":
            category, outcome = fields
            question = f"按「{category}」分组时，「{outcome}」各组分布有什么差异？"
            next_step = "并列比较各组样本量、中位数与四分位距，查看差异是否集中在个别组。"
            check = "核对各组样本是否独立，以及小组样本量是否足够。"
        elif kind == "association":
            left, right = fields
            question = f"「{left}」与「{right}」的关联在不同取值范围内是否一致？"
            next_step = "查看成对散点和秩相关，检查极端值及分层后关联是否变化。"
            check = "核对成对有效记录与已知混杂因素。"
        elif kind == "numeric":
            name = fields[0]
            zero = bool(fact.get("metrics", {}).get("零值数"))
            question = f"「{name}」的零值比例和非零值分布分别是什么样？" if zero else f"「{name}」的典型范围和尾部取值是什么样？"
            next_step = "分开报告零值比例和非零分布。" if zero else "查看直方图和箱线图，报告中位数与四分位距。"
            check = "核对单位、极端值和零值的记录规则。"
        elif kind in {"category", "calendar", "multiple"}:
            question = f"「{fields[0]}」的记录构成集中在哪些类别或选项？"
            next_step = "并列查看类别的频数、占比与有效记录数。"
            check = "核对分类口径、纳入范围和占比的分母。"
        elif kind == "custom":
            question = "如何用当前数据核验「" + fact["text"][:76].rstrip("。？！") + "」？"
            next_step = "明确观察涉及的变量，计算相关汇总或交叉对照。"
            check = "核对自定义依据的来源和适用范围。"
        else:
            question = (f"「{'、'.join(fields)}」的记录口径是否影响可比较性？"
                        if fields else "记录完整性是否会影响样本构成和后续比较？")
            next_step = "核对数据质量提示涉及的记录数量与原因，比较各处理口径。"
            check = "核对原始记录和纳入规则。"
        results.append(ExplorationDirection(question=question[:130], evidence_ids=[fact["id"]],
                                            rationale=fact["text"][:240], next_step=next_step, check=check))
        used_groups.add(group)
        if len(results) == 4:
            break
    return results
