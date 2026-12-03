"""Independently recompute supported statistics against the analysis data snapshot."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import fsum, isclose

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .exploration import ExplorationIssue, association_fact_text, frequency_fact, group_fact_text, numeric_fact_text
from .survey import answer_parts, labeled_series


@dataclass(frozen=True)
class ExplorationCheck:
    replacement: dict
    method: str
    differences: tuple[str, ...]

    @property
    def differs(self):
        return bool(self.differences)


@dataclass(frozen=True)
class ExplorationCase:
    fact: dict
    check: ExplorationCheck | None = None
    issue: ExplorationIssue | None = None
    decision: str = ""
    edited_rationale: str = ""

    @property
    def title(self):
        return self.decision or ("复算有差异" if self.check and self.check.differs else "待核对")

    @property
    def result_status(self):
        if self.check is None:
            return "未复算"
        return "结果相异" if self.check.differs else "结果相同"

    def can_resolve(self, decision):
        return (
            self.decision not in (decision, "撤下此依据")
            and decision in ("保留本机结果", "采用复算结果", "撤下此依据")
            and (decision != "采用复算结果" or self.check is not None)
        )


def finite_array(series):
    return series.to_numpy(dtype=float, na_value=np.nan)


def quantile(sorted_values, fraction):
    index = (len(sorted_values) - 1) * fraction
    low = int(index)
    weight = index - low
    if not weight:
        return float(sorted_values[low])
    return fsum((float(sorted_values[low]) * (1 - weight), float(sorted_values[low + 1]) * weight))


def numbers_match(left, right):
    return isclose(left, right, rel_tol=1e-12, abs_tol=1e-14)


def numeric_differences(original, recomputed):
    return tuple(f"{key}：原结果 {original[key]:.17g}，复算 {value:.17g}" for key, value in recomputed.items()
                 if key != "变量" and not numbers_match(original[key], value))


def recount_frequencies(fact, series, info):
    column = series.name
    kind = fact["kind"]
    original = fact["metrics"]
    counts = Counter()
    n = 0
    if kind == "multiple":
        for value in series:
            options = {option for option, _ in answer_parts(value, info["separator"])}
            if options:
                counts.update(options)
                n += 1
        method = "逐份拆分实际作答，按选项去重计数，并重新统计至少选中一项的有效作答份数。"
    else:
        labels = labeled_series(series, info).dropna()
        counts.update(labels)
        if isinstance(labels.dtype, pd.CategoricalDtype):
            for label in labels.cat.categories:
                counts.setdefault(label, 0)
        n = len(labels)
        method = "逐条累计非空类别标签，重新统计各类频数，并以非空记录数计算占比。"
    if not n:
        return None

    prior = dict(original["频数"])
    rank = {label: index for index, label in enumerate(prior)}
    order = sorted(counts, key=lambda label: (-counts[label], rank.get(label, len(rank)), str(label)))
    recounted = pd.Series({label: counts[label] for label in order})
    variable_type = fact["variable_types"][column]
    text, chart, _ = frequency_fact(column, recounted, n, kind, variable_type)
    differences = list(numeric_differences(original, {"有效记录": n}))
    for label in dict.fromkeys([*prior, *order]):
        if prior.get(label, 0) != counts[label]:
            differences.append(f"「{str(label)[:70]}」原结果 {prior.get(label, 0):,} 条，复算 {counts[label]:,} 条。")
            if len(differences) == 12:
                break
    metrics = {"有效记录": n, "频数": list(recounted.items())}
    replacement = dict(fact, metrics=metrics, text=text, chart=chart)
    return ExplorationCheck(replacement, method, tuple(differences))


def verify_exploration(summary, frame, book):
    checks = {}
    for fact in summary["evidence"]:
        original = fact.get("metrics")
        if original is None:
            continue
        chart = fact["chart"]
        fields = fact["fields"]
        match fact["kind"]:
            case "category" | "calendar" | "multiple":
                name = fields[0]
                check = recount_frequencies(fact, frame[name], book[name])
                if check is not None:
                    checks[fact["id"]] = check
                continue
            case "numeric":
                name = fields[0]
                array = finite_array(frame[name])
                values = np.sort(array[np.isfinite(array)])
                n = len(values)
                if not n:
                    continue
                scale = max(abs(float(values[0])), abs(float(values[-1])))
                mean = fsum(float(x) / scale for x in values) / n * scale if scale else 0.0
                metrics = {"变量": name, "有效记录": n, "中位数": quantile(values, .5),
                           "Q1": quantile(values, .25), "Q3": quantile(values, .75), "均值": mean,
                           "最小值": float(values[0]), "最大值": float(values[-1]),
                           "零值数": int(np.count_nonzero(values == 0))}
                differences = numeric_differences(original, metrics)
                text = numeric_fact_text(metrics)
                method = "原列逐项筛除非有限值，排序后独立插值，按比例缩放后求和计算均值，并重新计数。"
            case "association":
                x, y = fields
                left, right = finite_array(frame[x]), finite_array(frame[y])
                valid = np.isfinite(left) & np.isfinite(right)
                n = int(valid.sum())
                ranks = [rankdata(column[valid]) for column in (left, right)]
                centered = [values - (n + 1) / 2 for values in ranks]
                norm = np.linalg.norm(centered[0]) * np.linalg.norm(centered[1])
                if not norm:
                    continue
                rho = float(np.clip(np.dot(*centered) / norm, -1, 1))
                metrics = {"有效记录": n, "秩相关": rho}
                differences = numeric_differences(original, metrics)
                text = association_fact_text(x, y, n, rho)
                positions = np.flatnonzero(valid)
                note = f"成对有效记录 {n:,} 条 · Spearman ρ = {rho:.3f}"
                if n > 1200:
                    positions = np.random.default_rng(42).choice(positions, 1200, replace=False)
                    note += " · 图中抽样展示 1,200 个点"
                chart = replace(chart, note=note, x=tuple(left[positions]), y=tuple(right[positions]))
                method = "从原列重建成对样本，分别计算平均并列秩，再计算中心化秩的相关系数。"
            case "groups":
                group, outcome = fields
                labels = labeled_series(frame[group], book[group])
                values = finite_array(frame[outcome])
                grouped = defaultdict(list)
                valid = labels.notna().to_numpy() & np.isfinite(values)
                for label, value in zip(labels.to_numpy()[valid], values[valid]):
                    grouped[label].append(value)
                rows = [(label, len(values), quantile(sorted(values), .5))
                        for label, values in grouped.items() if len(values) >= 5]
                if len(rows) < 2:
                    continue
                ordering = {label: index for index, (label, _, _) in enumerate(original["组别"])}
                rows.sort(key=lambda row: (row[2], ordering.get(row[0], len(ordering))))
                metrics = {"组别": rows}
                prior = {label: (n, median) for label, n, median in original["组别"]}
                differences = []
                for label, n, median in rows:
                    if label not in prior:
                        differences.append(f"「{label}」复算有 {n:,} 条有效记录，中位数 {median:.17g}。")
                    elif n != prior[label][0] or not numbers_match(median, prior[label][1]):
                        old_n, old_median = prior[label]
                        differences.append(f"「{label}」原结果 {old_n:,} 条、中位数 {old_median:.17g}；"
                                           f"复算 {n:,} 条、中位数 {median:.17g}。")
                current_labels = {label for label, _, _ in rows}
                differences.extend(f"「{label}」复算后未达到展示条件。" for label in prior if label not in current_labels)
                text = group_fact_text(group, outcome, rows)
                chart = replace(chart, x=tuple(f"{label}（{n:,} 条）" for label, n, _ in rows),
                                y=tuple(median for _, _, median in rows))
                method = "逐条汇总组别和数值都有效的记录，对有效记录数达标的组独立排序并计算中位数。"
            case _:
                continue
        checks[fact["id"]] = ExplorationCheck(dict(fact, metrics=metrics, text=text, chart=chart), method,
                                               tuple(differences))
    return checks


def revise_evidence(summary, fact, replacement):
    identifier = fact["id"]
    evidence = [replacement if entry["id"] == identifier else entry for entry in summary["evidence"]]
    evidence = [entry for entry in evidence if entry is not None]
    old_chart = fact.get("chart")
    new_chart = replacement.get("chart") if replacement else None
    charts = {section: [new_chart if chart is old_chart else chart for chart in charts
                       if chart is not old_chart or new_chart is not None]
              for section, charts in summary["charts"].items()}
    revised = dict(summary, evidence=evidence, charts=charts,
                   questions=[entry["text"] for entry in evidence[:3]] or [summary["note"]])
    if fact["kind"] == "numeric":
        numeric = summary["numeric"].copy()
        selected = numeric["变量"] == fact["fields"][0]
        if replacement is None:
            numeric = numeric.loc[~selected]
        else:
            for metric, value in replacement["metrics"].items():
                numeric.loc[selected, metric] = value
        revised["numeric"] = numeric
    if fact["kind"] in {"category", "calendar", "multiple"}:
        key = "multiple" if fact["kind"] == "multiple" else "categorical"
        rows = summary[key]
        column = fact["fields"][0]
        selected = rows["变量"] == column
        revised[key] = rows.loc[~selected]
        if replacement is not None:
            metrics = replacement["metrics"]
            _, _, updated = frequency_fact(column, pd.Series(dict(metrics["频数"])), metrics["有效记录"],
                                           fact["kind"], fact["variable_types"][column])
            start = int(np.flatnonzero(selected.to_numpy())[0])
            end = start + int(selected.sum())
            revised[key] = pd.concat([rows.iloc[:start], pd.DataFrame(updated), rows.iloc[end:]], ignore_index=True)
    return revised
