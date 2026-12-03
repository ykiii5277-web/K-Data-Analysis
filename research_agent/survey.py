"""Local parsing and encoding of questionnaire answers exported as text."""
import json
import re
import unicodedata

import pandas as pd

MULTI_SEPARATOR = r"[;；|┋]"
SUPPLEMENT = re.compile(r"〖([^〖〗]*)〗", re.S)
SKIPPED = {"(跳过)", "（跳过）"}
SCALES = (
    ("非常不同意", ("不太同意", "不同意"), ("一般", "中立"), ("比较同意", "同意"), "非常同意"),
    ("非常不满意", ("不太满意", "不满意"), ("一般", "中立"), ("比较满意", "满意"), "非常满意"),
    ("从不", "偶尔", "有时", "经常", "总是"),
    (("完全不符合", "非常不符合"), "不太符合", ("一般", "中立"), ("较符合", "比较符合"), "非常符合"),
    ("低", "中", "高"),
)
ORDINAL_RANGE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(岁|小时|分钟|年|月|元)?"
    r"(?:\s*[-—~至到]\s*(\d+(?:\.\d+)?)\s*(岁|小时|分钟|年|月|元)?"
    r"|\s*(及以下|以下|及以上|以上))?"
)


def answer_parts(value, separator=None):
    """Return (option, optional write-in), splitting only outside write-ins."""
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text in SKIPPED:
        return []
    if not separator:
        tokens = [text]
    else:
        splitter = re.compile(separator)
        tokens, start, offset = [], 0, 0
        segments = re.split(r"(〖[^〖〗]*〗)", text, flags=re.S)
        for i, segment in enumerate(segments):
            if i % 2 == 0:
                for match in splitter.finditer(segment):
                    tokens.append(text[start:offset + match.start()])
                    start = offset + match.end()
            offset += len(segment)
        tokens.append(text[start:])
    parts = []
    for token in tokens:
        token = token.strip()
        match = SUPPLEMENT.search(token)
        if match and match.end() == len(token) and token[:match.start()].strip():
            parts.append((token[:match.start()].strip(), match[1].strip() or None))
        elif token:
            parts.append((token, None))
    return parts


def multiselect_labels(series, separator):
    return series.map(lambda value: list(dict.fromkeys(label for label, _ in answer_parts(value, separator))))


def single_answers(series):
    answers = series.map(answer_parts)
    return answers.map(lambda parts: parts[0][0] if parts else None), answers.map(lambda parts: parts[0][1] if parts else None)


def ordinal_codes(labels):
    """Encode recognized scales or unambiguous numeric ranges in order."""
    labels = list(labels)
    if not labels:
        return None
    for scale in SCALES:
        codes = {label: i for i, group in enumerate(scale, 1)
                 for label in ((group,) if isinstance(group, str) else group)}
        if all(label in codes for label in labels) and len({codes[label] for label in labels}) == len(labels):
            return {label: codes[label] for label in sorted(labels, key=codes.get)}
    bounds = []
    units = set()
    for label in labels:
        match = ORDINAL_RANGE.fullmatch(unicodedata.normalize("NFKC", label))
        if not match:
            return None
        first, unit, last, last_unit, qualifier = match.groups()
        units.update(u for u in (unit, last_unit) if u)
        first = float(first)
        low = -float("inf") if qualifier in {"以下", "及以下"} else first
        high = float("inf") if qualifier in {"以上", "及以上"} else float(last) if last else first
        if high < low:
            return None
        bounds.append((low, high, label))
    if len(units) != 1 or not any(low != high for low, high, _ in bounds):
        return None
    bounds.sort()
    if any(previous[1] > current[0] or previous[:2] == current[:2] for previous, current in zip(bounds, bounds[1:])):
        return None
    return {label: i for i, (_, _, label) in enumerate(bounds, 1)}


def batch_fields(frame, book, references):
    """Build an auditable batch from the user's current preprocessing proposal."""
    fields, review = [], []
    used = {*frame.columns, *references.values()}
    for column, ref in references.items():
        series, info = frame[column], book[column]
        if not pd.api.types.is_string_dtype(series) or info.get("survey_encoding"):
            continue
        kind, level = info["answer_kind"], info["level"]
        if kind == "多选":
            separator = info["separator"]
            options = {option for row in multiselect_labels(series, separator) for option in row}
            names = {f"{ref}__{option}" for option in options}
            if not options or names.issubset(used):
                continue
            if names & used or len(options) > 50:
                review.append(column)
                continue
            used.update(names)
            fields.append({"column":column,"ref":ref,"type":"multiple","labels":sorted(options),"separator":separator})
            continue
        if kind != "单选" or level not in {"定类", "二分类", "定序"}:
            continue
        answers, notes = single_answers(series)
        labels = sorted(answers.dropna().unique())
        if not labels:
            continue
        # A numeric string alone does not supply the missing answer labels.
        if all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", label) for label in labels):
            continue
        codes = ordinal_codes(labels) if level == "定序" else {label: i for i, label in enumerate(labels, 1)}
        supplement = f"{ref}__补充说明" if notes.notna().any() else None
        if codes is None or (supplement and supplement in used):
            review.append(column)
            continue
        if supplement:
            used.add(supplement)
        fields.append({"column":column,"ref":ref,"type":info["variable_type"],"labels":list(codes),
                       "codes":codes,"supplement":supplement})
    return fields, review


def batch_actions(fields, advice=None, model=""):
    from .preprocessing import CleaningAction

    actions=[]
    for field in fields:
        ref,key=field["ref"],field["type"]
        decision=(advice or {}).get(ref)
        reason=(f"{model}：{decision['reason']}。 " if decision else "")
        if key=="multiple":
            actions.append(CleaningAction("multiselect",ref,field["separator"],reason+"每项生成 0/1 列，跳题保留缺失"))
        else:
            codes=field["codes"]
            if decision and decision["order"]:
                codes={label:i for i,label in enumerate(decision["order"],1)}
            value=json.dumps({"codes":codes,"supplement":field["supplement"]},ensure_ascii=False)
            actions.append(CleaningAction("survey_encode",ref,value,reason+"编码与原选项的对照见变量表"))
    return actions


def preview_answers(series, info, limit=10):
    """Show options and their frequencies, counting each multi-select respondent once."""
    key=info["variable_type"]
    if key=="multiple":
        counts=multiselect_labels(series,info["separator"]).explode().dropna().value_counts(sort=False)
        return [(str(label),"",int(count)) for label,count in counts.items()],False
    if key in {"nominal","ordinal","binary"}:
        values,_=single_answers(series)
        counts=values.value_counts(sort=False)
        if labels:=info.get("value_labels"):
            # Stored numeric codes can be floats when the column also contains missing values.
            def code_key(code):
                return re.sub(r"(?<=\d)\.0+$","",str(code)) if pd.api.types.is_numeric_dtype(series) else str(code)
            normalized={code_key(k):int(v) for k,v in counts.items()}
            rows=[(label,code,normalized.pop(code_key(code),0)) for code,label in labels.items()]
            return rows+[(label,"",count) for label,count in normalized.items()],False
        order=ordinal_codes(counts.index) if key=="ordinal" else None
        return [(str(value),"",int(counts[value])) for value in (order or counts.index)],False
    values=series.dropna()
    if not pd.api.types.is_numeric_dtype(series):
        values=values[values.astype(str).str.strip().ne("")]
    return [(str(value),"","") for value in values.iloc[:limit]], len(values)>limit


def labeled_series(series, info):
    if not info.get("survey_encoding"):
        return series
    labels = info["value_labels"]
    if pd.api.types.is_numeric_dtype(series):
        return series.map(lambda value: labels.get(str(value), labels.get(f"{value:g}", str(value))) if pd.notna(value) else None)
    return series.astype("string").map(lambda value: labels.get(value, value), na_action="ignore")


def labeled_frame(frame, book, *, nominal_only=False):
    updates = {col: labeled_series(frame[col], info) for col, info in book.items()
               if col in frame and info.get("survey_encoding") and (not nominal_only or info.get("level") in {"定类", "二分类"})}
    return frame.assign(**updates) if updates else frame
