"""Reviewable cleaning actions; never execute model-generated expressions."""
from dataclasses import dataclass, field, asdict
from decimal import Decimal, InvalidOperation
import json
import re

import numpy as np
import pandas as pd

from .data import numeric_columns, validate_frame
from .preprocessing_context import needs_naming_context, verified_names


@dataclass
class CleaningAction:
    action: str
    column: str = ""
    value: str = ""
    reason: str = ""
    selected: bool = True
    trace: dict | None = None

    def to_dict(self):
        data=asdict(self)
        if self.trace is None:
            data.pop("trace")
        return data


def short_name(name):
    from .variable_info import concise_name
    return concise_name(name)


def parse_duration(series):
    def parse(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            return float(s)
        if re.fullmatch(r"\d{1,3}:\d{2}(?::\d{2})?", s):
            parts = [float(x) for x in s.split(":")]
            if any(v >= 60 for v in parts[1:]):
                return np.nan
            return sum(v * 60**i for i, v in enumerate(reversed(parts)))
        if not re.fullmatch(r"(?:\d+(?:\.\d+)?\s*(?:小时|时|分钟|分|秒钟|秒|h|min|s)\s*)+", s, re.I):
            return np.nan
        pairs = re.findall(r"(\d+(?:\.\d+)?)\s*(小时|时|分钟|分|秒钟|秒|h|min|s)", s, re.I)
        return sum(float(n) * (3600 if u.lower() in ("小时", "时", "h") else 60 if u.lower() in ("分钟", "分", "min") else 1) for n, u in pairs)
    return series.map(parse).astype(float)


def numeric_text(series):
    text = series.astype("string").str.strip().str.replace(r"(?<=\d),(?=\d{3}(?:\D|$))", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype(float)


def parse_cell_value(series, info, text, codes):
    token = text.strip()
    if not token:
        return None
    if info.get("survey_encoding"):
        labels = info.get("value_labels", {})
        matches = [code for code, label in labels.items() if code == token] if codes else [
            code for code, label in labels.items() if label == text
        ]
        if len(matches) != 1:
            raise ValueError("请填写该变量已有的选项或有效编码。")
        token = text = matches[0]
    if pd.api.types.is_bool_dtype(series):
        values = {"true": True, "false": False, "1": True, "0": False, "是": True, "否": False}
        if token.lower() not in values:
            raise ValueError("二值变量请输入 True、False、1、0、是或否。")
        return values[token.lower()]
    if pd.api.types.is_datetime64_any_dtype(series):
        try:
            value = pd.Series([pd.Timestamp(token)], dtype=series.dtype).iat[0]
            if pd.isna(value):
                raise ValueError
            return value
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("请输入有效日期，例如 2026-01-15 或 2026-01-15 09:30。") from exc
    if pd.api.types.is_numeric_dtype(series):
        try:
            number = Decimal(token)
            if not number.is_finite():
                raise ValueError
            if pd.api.types.is_integer_dtype(series) and number == number.to_integral_value():
                bounds = np.iinfo(getattr(series.dtype, "numpy_dtype", series.dtype))
                if not bounds.min <= number <= bounds.max:
                    raise ValueError
                return int(number)
            if pd.api.types.is_integer_dtype(series) and info.get("level") != "连续":
                raise ValueError("整数编码不能填写小数。")
            if np.isfinite(value := float(number)):
                return value
        except (InvalidOperation, OverflowError):
            pass
        raise ValueError("请输入该变量允许的有限数值。")
    return text


def contextual_name_actions(df, dictionary):
    verified = verified_names(df)
    actions = []
    for column, info in dictionary.items():
        if not needs_naming_context(column, info):
            continue
        if column in verified:
            name, reason = verified[column]
            actions.extend([CleaningAction("rename", column, name, reason),
                            CleaningAction("variable_type", column, "nominal", reason)])
        else:
            actions.append(CleaningAction("review_name", column, "", "字段名是简写或编号，现有数据不足以确定其实际含义。"))
    return actions


def suggest_cleaning(df, codebook=None):
    from .variable_info import infer_dictionary
    dictionary=infer_dictionary(df, codebook)
    actions = contextual_name_actions(df, dictionary)
    restricted = {action.column for action in actions}
    existing = set(df.columns)
    proposed = set()
    for c in df.columns:
        if c in restricted:
            continue
        info=dictionary[c]
        target = short_name(c)
        if "年龄" in c and df[c].dropna().astype(str).str.contains(r"\d+\s*[-~～至]\s*\d+", regex=True).mean() > .5:
            target = "年龄段"
        if target != c:
            root, i = target, 2
            while target in (existing-{c}) | proposed:
                target, i = f"{root}_{i}", i+1
            actions.append(CleaningAction("rename", c, target, "移除题号与问句措辞，原题干保存在变量字典"))
            proposed.add(target)
        if c in numeric_columns(df):
            continue
        valid = df[c].dropna()
        if valid.empty:
            continue
        if info["level"]=="日期时间" and not pd.api.types.is_datetime64_any_dtype(df[c]):
            actions.append(CleaningAction("datetime",c,"","明确年月日格式，可逐值验证后转日期时间"))
        if valid.map(lambda v: isinstance(v, str) and v != v.strip()).any():
            actions.append(CleaningAction("trim", c, "", "移除文本首尾空格"))
        if info["answer_kind"]=="开放题":
            continue
        is_duration = any(token in c for token in ["用时", "所用时间", "耗时", "时长"])
        if is_duration and parse_duration(valid).notna().mean() >= .9:
            actions.append(CleaningAction("duration", c, "秒", "秒/分/时、mm:ss 或 hh:mm:ss 统一为秒；无法解析则不应用"))
        elif not re.search(r"ID|编号|序号|电话|手机|邮编|证件", c, re.I):
            numeric = numeric_text(valid)
            leading_zeros = valid.astype(str).str.match(r"^0\d+$").any()
            if numeric.notna().all() and not leading_zeros:
                actions.append(CleaningAction("numeric", c, "", "整列非空值均为明确数字文本，可无损转为数值"))
        if info["answer_kind"]=="多选":
            actions.append(CleaningAction("multiselect", c, info["separator"], "多选题可拆为 0/1 指示列；未答保留缺失，原列保留供你勾选", False))
    if df.duplicated().any():
        actions.append(CleaningAction("deduplicate", "", "", "删除完全重复行需你核实，默认不选中", False))
    return actions


def apply_actions(df, actions, codebook=None, return_mapping=False, *, recycled=()):
    from .variable_info import infer_dictionary,LEVELS
    from .survey import MULTI_SEPARATOR
    from .transformations import EXTRA_ACTIONS,WHOLE_ACTIONS,apply_extra,multiselect_parts
    actions = [CleaningAction(**raw) if isinstance(raw, dict) else raw for raw in actions]
    stable_rows = return_mapping or any(a.action == "edit_cell" for a in actions)
    result = df.reset_index(drop=True) if stable_rows else df.copy(deep=True)
    book = infer_dictionary(df,codebook)
    for c, info in book.items():
        option=info.get("value_labels",{}).get("1")
        if info.get("generation") or info.get("unit")!="0/1" or not option or not c.endswith(f"__{option}"):
            continue
        parent=c.removesuffix(f"__{option}")
        if book.get(parent,{}).get("answer_kind")=="多选":
            info["generation"]={"source":parent,"detail":f"选项“{option}”的指示列。1=选中，0=未选中，整题跳过保留缺失。",
                                "reason":"从已保存的多选编码恢复来源关系。"}
    log, renames, retain, ordering, generated_steps = [], {}, None, None, []
    # Conversions always refer to the original names. Renaming is an atomic final step.
    for a in actions:
        details = None
        if not a.selected:
            continue
        if a.action == "order_columns":
            ordering = a
            continue
        if a.action not in {"deduplicate",*WHOLE_ACTIONS} and a.column not in result:
            raise ValueError(f"字段不存在：{a.column}")
        c = a.column
        if a.action=="retain":
            retain=a
            continue
        if a.trace is not None:
            before=set(result.columns)
            unit=book.get(c,{}).get("unit","")
            dtype=("boolean" if c in result and pd.api.types.is_bool_dtype(result[c]) else
                   "double" if c in result and pd.api.types.is_float_dtype(result[c]) else
                   "numeric" if c in result and pd.api.types.is_numeric_dtype(result[c]) else "text")
        if a.action == "edit_cell":
            config = json.loads(a.value)
            row = config["row"] - 1
            if row not in result.index:
                raise ValueError(f"单元格修改引用的数据行 {row + 1} 已被前序步骤移除。请先调整处理步骤。")
            series = result[c].copy()
            old = series.at[row]
            value = parse_cell_value(series, book[c], config["input"], config["codes"])
            if pd.api.types.is_integer_dtype(series) and (value is None or isinstance(value, float)):
                series = series.convert_dtypes() if value is None else series.astype(float)
            if pd.api.types.is_bool_dtype(series) and value is None:
                series = series.astype("boolean")
            if isinstance(series.dtype, pd.CategoricalDtype) and value is not None and value not in series.cat.categories:
                series = series.cat.add_categories([value])
            series.at[row] = value
            result[c] = series
            details = f"输入表第 {row + 1} 行，{old if not pd.isna(old) else '缺失'} → {value if value is not None else '缺失'}"
        elif a.action in EXTRA_ACTIONS:
            result,book=apply_extra(result,book,a)
        elif a.action == "rename":
            if not a.value.strip():
                raise ValueError("新变量名不能为空。")
            if c in renames:
                raise ValueError(f"{c} 同时选择了两个命名建议，请保留其中一个。")
            renames[c] = a.value.strip()
            if book[c].pop("name_pending", False):
                book[c]["name_confirmed"] = True
        elif a.action == "review_name":
            book[c].update(level="文本", answer_kind="待确认", level_manual=True,
                           answer_kind_manual=True, name_pending=True)
        elif a.action in ("numeric", "duration"):
            converted = parse_duration(result[c]) if a.action == "duration" else numeric_text(result[c])
            if a.action=="duration" and book[c].get("unit") in {"分钟","小时"}:
                bare=converted.notna() & result[c].astype("string").str.strip().str.fullmatch(r"\d+(?:\.\d+)?",na=False)
                converted.loc[bare] *= {"分钟":60,"小时":3600}[book[c]["unit"]]
            failures = result[c].notna() & converted.isna()
            if failures.any():
                raise ValueError(f"{c} 有 {int(failures.sum())} 个值无法解析，本批修改未应用；请先重编码或标记缺失。")
            result[c] = converted
            if a.action == "duration":
                book[c]["unit"] = "秒"
                book[c]["level"]="连续";book[c]["answer_kind"]="单值"
            elif not book[c].get("level_manual") and book[c]["level"]!="标识":
                from .variable_info import infer_variable
                updated=infer_variable(result[c],c)
                book[c]["level"]=updated["level"];book[c]["answer_kind"]=updated["answer_kind"]
        elif a.action == "trim":
            result[c] = result[c].map(lambda v: v.strip() if isinstance(v, str) else v)
        elif a.action == "missing":
            values = [x.strip() for x in a.value.split("|")]
            mask = result[c].astype(str).str.strip().isin(values)
            if c in numeric_columns(result):
                for v in values:
                    try:
                        number = float(v)
                        if np.isfinite(number):
                            mask = mask | result[c].eq(number)
                    except ValueError:
                        pass
            result[c] = result[c].mask(mask)
        elif a.action == "recode":
            mapping = json.loads(a.value)
            if not isinstance(mapping, dict):
                raise ValueError("重编码需填写 JSON 对照表，如 {\"男\":1,\"女\":2}。")
            if any(isinstance(v,(dict,list)) for v in mapping.values()):raise ValueError("重编码的新值必须为单个数字、文本或缺失，不能嵌套列表/对象。")
            def recode(v):
                if pd.isna(v):
                    return v
                key = str(v)
                if key not in mapping and isinstance(v, (float, np.floating)) and np.isfinite(v) and v.is_integer():
                    key = str(int(v))
                return mapping.get(key, v)
            result[c] = result[c].map(recode)
        elif a.action == "standardize":
            if c not in numeric_columns(result) or not np.isfinite(result[c].std()) or result[c].std() <= 0:
                raise ValueError(f"{c} 不是可标准化的数值列。")
            result[c] = (result[c]-result[c].mean())/result[c].std(ddof=1)
            book[c]["unit"] = "z分数"
        elif a.action == "reverse":
            lo, hi = map(float, a.value.split(","))
            if lo >= hi or c not in numeric_columns(result) or not result[c].dropna().between(lo, hi).all():
                raise ValueError("反向计分需要正确的量表上下界，且观测值均在范围内。")
            result[c] = lo+hi-result[c]
        elif a.action == "multiselect":
            parts,levels = multiselect_parts(result[c],a.value or MULTI_SEPARATOR)
            if len(levels) > 50:
                raise ValueError("多选项超过 50 个，请检查分隔符。")
            answered = parts.map(bool)
            indicators = {}
            for level in levels:
                name = f"{c}__{level}"
                if name in result:
                    raise ValueError(f"拆分列重名：{name}")
                indicators[name] = parts.map(lambda options: int(level in options)).where(answered)
                book[name] = {"original": book[c]["original"], "unit": "0/1", "level": "二分类","answer_kind":"单选","answer_kind_manual":True,
                              "value_labels":{"0":"未选择","1":level},
                              "generation":{"source":c,"detail":f"针对选项“{level}”生成指示列。1=选中，0=未选中，整题跳过保留缺失。","reason":a.reason}}
            if indicators:
                result = pd.concat([result,pd.DataFrame(indicators,index=result.index)],axis=1)
            book[c]["answer_kind"]="多选"
            book[c]["encoding_reason"]=a.reason
        elif a.action == "deduplicate":
            columns=json.loads(a.value) if a.value else [c for c in result if c not in recycled] if recycled else None
            if columns==[]:raise ValueError("当前没有可用于查重的变量。")
            result = result.drop_duplicates(subset=columns)
            if not stable_rows:
                result = result.reset_index(drop=True)
            if columns is not None:details=json.dumps(columns,ensure_ascii=False)
        elif a.action == "level":
            if a.value not in LEVELS:raise ValueError("测量类型不受支持。")
            book[c]["level"] = a.value
            book[c]["level_manual"] = True
        else:
            raise ValueError(f"不支持的预处理操作：{a.action}")
        if a.action in {"recode","reverse","standardize","minmax","log","sqrt","winsorize","replace_text","lower","category_encode","numeric","boolean","datetime","text"} and book[c].pop("survey_encoding", False):
            if a.action!="category_encode":
                book[c]["value_labels"]={}
        if a.trace is not None:
            sources=json.loads(a.value)["columns"] if a.action in WHOLE_ACTIONS else [a.trace.get("source",c)]
            outputs=[a.trace["target"]] if a.trace.get("target") else [name for name in result if name not in before]
            if outputs:
                labels=None
                if a.action=="category_encode":
                    labels={value:int(code) for code,value in book[outputs[0]]["value_labels"].items()}
                if a.action=="onehot":
                    labels={name:name[len(c)+2:] for name in outputs}
                generated_steps.append((len(log),a,sources,outputs,unit,dtype,labels))
        record=a.to_dict()
        if details is not None:
            if a.action == "edit_cell":
                record["reason"] = details
            else:
                record["value"] = details
        log.append(record)
    # Newly split indicators follow the renamed parent, without touching existing fields.
    for c in result.columns:
        if c not in df.columns and c not in renames:
            for old,new in list(renames.items()):
                if old in df.columns and c.startswith(old+"__"):
                    renames[c]=new+c[len(old):]
                    break
    final_names = [renames.get(c, c) for c in result.columns]
    if len(final_names) != len(set(final_names)):
        raise ValueError("修改后出现重名，整批未应用，请调整变量名。")
    field_sources={renames.get(c,c):c for c in result.columns}
    result = result.rename(columns=renames)
    book = {renames.get(c, c): v for c, v in book.items()}
    children = {}
    for c, info in book.items():
        if generated := info.get("generation"):
            generated = {**generated,"source":renames.get(generated["source"],generated["source"])}
            info["generation"]=generated
            parent=generated["source"]
            if parent in book and parent!=c:
                children.setdefault(parent,[]).append(c)
    if children:
        nested={child for siblings in children.values() for child in siblings}
        order={}
        def add(column):
            if column in order:return
            order[column]=None
            for child in children.get(column,[]):add(child)
        for column in result:
            if column not in nested:add(column)
        for column in result:add(column)
        result=result.loc[:,list(order)]
    if ordering:
        preferred = list(dict.fromkeys(renames.get(name, name) for name in json.loads(ordering.value)))
        preferred = [name for name in preferred if name in result]
        owners = {name: name for name in preferred}
        groups = {name: [name] for name in preferred}
        for name in result:
            parent = book[name].get("generation", {}).get("source")
            if name not in owners and parent in owners:
                owner = owners[parent]
                groups[owner].append(name)
                owners[name] = owner
        columns = (name for owner in preferred for name in groups[owner])
        order = [next(columns) if name in owners else name for name in result]
        result = result.loc[:, order]
        book = {name: book[name] for name in order}
        log.append(ordering.to_dict())
    if retain:
        result,book=apply_extra(result,book,retain)
        log.append(retain.to_dict())
    book=infer_dictionary(result,book)
    if generated_steps:
        from .processing_code import step_code
        for index,action,sources,outputs,unit,dtype,labels in generated_steps:
            shown_sources=[renames.get(name,name) for name in sources]
            shown_outputs=[renames.get(name,name) for name in outputs]
            if action.action=="onehot":
                labels={renames.get(name,name):value for name,value in labels.items()}
            code=step_code(action.action,shown_sources,shown_outputs,action.value,unit=unit,dtype=dtype,labels=labels)
            record={"outputs":shown_outputs,"sources":shown_sources,"code":code,"operation":action.action,"reason":action.reason}
            log[index]["trace"]={**action.trace,**record}
            for name in shown_outputs:
                if name in book:
                    book[name]["processing_code"]=record
    for c,info in book.items():
        if info["answer_kind"]=="多选" and info["level"] not in {"定类","文本"}:
            raise ValueError(f"{c} 是多选题，不能把选项组合标为连续、定序或二分类；请先拆成独立 0/1 列。")
    result=validate_frame(result)
    if return_mapping:return result,book,log,{c:field_sources[c] for c in result}
    return result, book, log
