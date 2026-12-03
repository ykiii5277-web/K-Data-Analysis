"""Explicit, reviewable data operations. No expression eval or generated code."""
import copy
import json
import re
import numpy as np
import pandas as pd
from .data import numeric_columns
from .survey import MULTI_SEPARATOR, labeled_series, multiselect_labels, ordinal_codes, single_answers

OPERATIONS = {
 "标题处理":[("批量简化题干","short_name","自动概括标题，保留完整题干"),("批量命名模板","rename","如 调查_{name}"),("替换标题文字","rename_replace",'{"旧":"游戏","新":"游玩"}')],
 "数据标签":[("变量标签","label","填写变量解释"),("值标签（不改原值）","value_labels",'{"1":"男","2":"女"}')],
 "数据编码":[("按对照表重编码","recode",'{"男":1,"女":2}'),("自动分类编码","category_encode","按排序后的单选类别从 1 编码；对照表写入字典"),("单选哑变量","onehot","单选类别拆为 0/1 列"),("多选拆分","multiselect","默认识别 ┋、;、；、|；也可填写分隔表达式")],
 "生成变量":[("复制为新变量","copy","填写新变量名；多列可用 {name}_副本，保留原列"),("多列求和","derive_sum","填写新变量名；任一题缺失则结果缺失"),("多列均值","derive_mean","填写新变量名；任一题缺失则结果缺失"),("两列差值","derive_difference","填写新变量名；按列表顺序第一列减第二列"),("两列比值","derive_ratio","填写新变量名；分母为零会拒绝"),("有效作答数","derive_count","填写新变量名"),("Z 标准化","standardize","不需要参数"),("0–1 归一化","minmax","不需要参数"),("自然对数","log","仅正数，不自动加常数"),("平方根","sqrt","仅非负数"),("反向计分","reverse","如 1,5")],
 "无效样本":[("低用时标记","flag_duration","填写最低秒数，如 60；仅标记，不删除"),("直线作答标记","flag_straight","至少三列数值题项；填写新标记名"),("高缺失样本标记","flag_row_missing","填写缺失比例阈值，如 0.5"),("按数值范围保留行","filter_range","如 18,65；明确筛选，不自动删异常")],
 "异常值与缺失":[("特殊缺失编码","missing","未答|999"),("缺失标记列","flag_missing","不需要参数"),("均值填补","fill_mean","需你明确选择，写入处理日志"),("中位数填补","fill_median","需你明确选择，写入处理日志"),("众数填补","fill_mode","需你明确选择，写入处理日志"),("固定值填补","fill_value","填数字或文本"),("IQR 异常标记","flag_iqr","仅标记，不删除"),("分位数缩尾","winsorize","如 0.01,0.99，不改变行数")],
 "数据清洗":[("去首尾空格","trim","不需要参数"),("文字替换","replace_text",'{"未填写":"未答"}'),("英文小写","lower","不需要参数"),("转换数值","numeric","整列必须可解析；编号请保留原编码"),("时长转秒","duration","如 488秒 → 488"),("转为文本","text","保留缺失"),("转日期时间","datetime","可留空自动解析，或填写 %Y-%m-%d"),("删除完全重复行","deduplicate","确认后去重，原始数据保留")],
 "数据探索":[("字段与缺失检查","quality","展示字段类型、缺失、单多选判断与不同取值"),("多选题概况","multi_summary","按受访者统计选项，不按组合当单选")],
}
ACTION_LABELS={key:label for entries in OPERATIONS.values() for label,key,_ in entries}
ACTION_LABELS["survey_encode"]="问卷选项编码"
ACTION_LABELS["variable_type"]="变量类型"
ACTION_LABELS["review_name"]="待确认命名"
ACTION_LABELS["order_columns"]="调整变量顺序"
ACTION_LABELS["edit_cell"]="编辑单元格"
WHOLE_ACTIONS={"retain","derive_sum","derive_mean","derive_difference","derive_ratio","derive_count","flag_straight","flag_row_missing"}
EXTRA_ACTIONS={"copy","label","value_labels","answer_kind","variable_type","category_encode","survey_encode","onehot","minmax","log","sqrt","flag_duration","flag_missing","fill_mean","fill_median","fill_mode","fill_value","flag_iqr","winsorize","replace_text","lower","text","datetime","boolean","filter_range",*WHOLE_ACTIONS}

TABLE_OPERATIONS={"quality", "multi_summary", "deduplicate"}
NUMERIC_INPUTS={"derive_sum", "derive_mean", "derive_difference", "derive_ratio", "flag_straight", "standardize",
                "minmax", "log", "sqrt", "reverse", "fill_mean", "fill_median", "flag_iqr", "winsorize", "filter_range"}


def date_values(series, parameter):
    if pd.api.types.is_datetime64_any_dtype(series) and not parameter:
        return series
    values=series.astype("string").str.strip()
    if pd.api.types.is_numeric_dtype(series):
        values=values.str.replace(r"\.0+$","",regex=True)
        if not parameter:
            return pd.to_datetime(values.where(values.str.fullmatch(r"\d{8}")),format="%Y%m%d",errors="coerce")
    return pd.to_datetime(values, format=parameter or "mixed", errors="coerce")


def multiselect_parts(series, separator):
    parts=multiselect_labels(series,separator)
    options=sorted({part for row in parts for part in row})
    return parts,options


def column_matches_operation(kind, series, info, parameter="", *, denominator=False):
    """Check the part of an operation's input requirements that one column can satisfy."""
    from .preprocessing import numeric_text, parse_duration
    from .variable_info import storage_type, variable_type

    if kind in TABLE_OPERATIONS:
        return False
    if kind in NUMERIC_INPUTS:
        if storage_type(series)!="numeric":
            return False
        valid = series.dropna().astype(float)
        if valid.empty or not np.isfinite(valid).all():
            return False
        key=variable_type(info)
        if key=="ordinal" and kind not in {"derive_sum","derive_mean","reverse","flag_straight","fill_median"}:
            return False
        if key=="binary" and (kind not in {"derive_sum","derive_mean","derive_difference","flag_straight"} or not valid.isin([0,1]).all()):
            return False
        if key not in {"numeric","duration","ordinal","binary"}:
            return False
        if kind=="standardize":
            spread=valid.std()
            return bool(np.isfinite(spread) and spread>0)
        if kind=="minmax":
            return bool(valid.max()>valid.min())
        if kind in {"log", "sqrt"}:
            return bool(valid.gt(0).all() if kind=="log" else valid.ge(0).all())
        if kind=="derive_ratio" and denominator:
            return not bool(valid.eq(0).any())
        if kind in {"fill_mean", "fill_median"}:
            level=info.get("level")
            if level in {"定类", "二分类", "标识"}:
                return False
            if level=="定序":
                fill=valid.mean() if kind=="fill_mean" else valid.median()
                return bool(valid.eq(fill).any())
        if kind=="reverse" and parameter:
            try:
                lower, upper = map(float, parameter.split(","))
            except ValueError:
                return True  # Parameter format is validated when the operation is applied.
            if lower<upper:
                return bool(valid.between(lower,upper).all())
        return True

    if kind in {"trim", "lower", "replace_text"}:
        return storage_type(series)=="text"
    if kind in {"category_encode", "onehot"}:
        if variable_type(info) not in {"nominal","ordinal","binary"}:
            return False
        labels=series.dropna().astype(str).unique()
        return 1<=len(labels)<=100 and (kind=="onehot" or variable_type(info)!="ordinal" or
                                       pd.api.types.is_numeric_dtype(series) or ordinal_codes(labels) is not None)
    if kind=="multiselect":
        structure=info.get("answer_kind")
        if structure=="开放题" or storage_type(series)!="text":
            return False
        if not parameter and structure not in {"多选", "待确认"}:
            return False
        try:
            parts,options=multiselect_parts(series,parameter or info.get("separator") or MULTI_SEPARATOR)
        except re.error:
            return structure in {"多选", "待确认"}
        return 1<=len(options)<=50 and (structure=="多选" or bool(parts.str.len().gt(1).any()))
    if kind=="fill_mode":
        return len(series.dropna().mode())==1
    if kind in {"numeric", "datetime", "duration", "flag_duration"}:
        valid=series.dropna()
        if valid.empty:
            return False
        if kind=="datetime":
            if storage_type(series) not in {"datetime", "text"} and not parameter:
                return False
            try:
                return bool(date_values(valid, parameter).notna().all())
            except (ValueError, TypeError):
                return False
        values=numeric_text(valid) if kind=="numeric" else parse_duration(valid)
        return bool(np.isfinite(values).all())
    return True

def require(condition,message):
    if not condition:raise ValueError(message)

def numeric(series):
    require(pd.api.types.is_numeric_dtype(series),"此操作需要数值列，请先确认类型转换。")
    require(np.isfinite(series.dropna().astype(float)).all(),"包含非有限值，请先明确其处理规则。")
    return series.astype(float)

def new_column(frame,book,name,values,source,level="连续",kind="单值"):
    require(name and name not in frame,f"新变量为空或已存在：{name}")
    frame[name]=values
    book[name]={"original":source,"label":name,"unit":"0/1" if level=="二分类" else "","level":level,"answer_kind":kind}
    if kind=="单选":book[name]["answer_kind_manual"]=True

def apply_extra(frame,book,action):
    c,v,kind=action.column,action.value,action.action
    if kind=="retain":
        columns=json.loads(v); require(isinstance(columns,list) and columns and all(x in frame for x in columns),"至少保留一个存在的变量。")
        return frame.loc[:,columns].copy(),{x:book[x] for x in columns}
    if kind in WHOLE_ACTIONS:
        config=json.loads(v); columns=config["columns"]
        require(columns and all(x in frame for x in columns),"生成变量引用的字段不存在："+"、".join(str(x) for x in columns if x not in frame))
        name=config["name"]; data=frame[columns]
        if kind=="derive_count":values=data.notna().sum(axis=1)
        elif kind=="flag_row_missing":
            threshold=float(config.get("threshold",.5));require(0<=threshold<=1,"缺失比例须在 0–1。")
            values=(data.isna().mean(axis=1)>=threshold).astype(int)
        else:
            for col in columns:numeric(data[col])
            if kind=="derive_sum":values=data.sum(axis=1,min_count=len(columns))
            elif kind=="derive_mean":values=data.mean(axis=1).where(data.notna().all(axis=1))
            elif kind=="derive_difference":require(len(columns)==2,"差值需要恰好两列。");values=data.iloc[:,0]-data.iloc[:,1]
            elif kind=="derive_ratio":require(len(columns)==2 and not data.iloc[:,1].eq(0).any(),"比值需要恰好两列且分母非零。");values=data.iloc[:,0]/data.iloc[:,1]
            else:
                require(len(columns)>=3,"直线作答标记需至少三列。");values=data.nunique(axis=1).le(1).where(data.notna().all(axis=1)).astype("Float64")
        flag=kind.startswith("flag_")
        new_column(frame,book,name,values,"、".join(columns),"二分类" if flag else "连续","单选" if flag else "单值")
        if not flag:
            units=[book[c].get("unit","") for c in columns]
            if kind=="derive_count":book[name]["unit"]="项"
            elif kind=="derive_ratio":book[name]["unit"]="比值" if len(set(units))==1 else "比值（单位待核实）"
            elif len(set(units))==1:book[name]["unit"]=units[0]
            elif any(units):book[name]["unit"]="混合单位（请核实）"
        return frame,book
    series=frame[c]
    if kind=="copy":
        require(v==v.strip(),"新变量名不能以空格开头或结尾。")
        new_column(frame,book,v,series.copy(deep=True),book[c]["original"],book[c]["level"],book[c]["answer_kind"])
        book[v]=copy.deepcopy(book[c]);book[v].update(label=v,copied_from=c)
        book[v].pop("generation",None)
        book[v].pop("processing_code",None)
    elif kind=="label":book[c]["label"]=v
    elif kind=="value_labels":
        mapping=json.loads(v);require(isinstance(mapping,dict),"值标签需填写 JSON 对照表。");book[c]["value_labels"]={str(k):str(x) for k,x in mapping.items()}
    elif kind=="variable_type":
        from .variable_info import VARIABLE_TYPES, infer_variable
        require(v in VARIABLE_TYPES,"变量类型不受支持。")
        _,level,answer_kind,_=VARIABLE_TYPES[v]
        if v not in {"multiple","text","review"}:
            detected_text_multi=not pd.api.types.is_numeric_dtype(series) and infer_variable(series,book[c]["original"])["answer_kind"]=="多选"
            require(book[c]["answer_kind"]!="多选" and not detected_text_multi,
                    f"“{c}”存在多选答案，请保留多选或先拆成 0/1 列。")
        if v in {"numeric","duration"}:
            require(not (book[c]["level"] in {"定类","定序","二分类"} and book[c]["value_labels"]),
                    f"“{c}”是选项编码。请保留分类，或另建有实际意义的数值指标。")
            require(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series),f"“{c}”需要可计算的数值。")
        if v=="datetime":
            require(pd.api.types.is_datetime64_any_dtype(series),f"“{c}”需要可解析的日期时间。")
        if v=="binary":
            labels,_=single_answers(series)
            require(labels.nunique()<=2,f"“{c}”有超过两个有效选项，请选择定类或先重编码。")
        if v=="ordinal" and book[c]["level"] in {"定类","二分类"} and book[c].get("survey_encoding"):
            frame[c]=labeled_series(series,book[c])
            book[c].update(survey_encoding=False,value_labels={})
        book[c].update(level=level,answer_kind=answer_kind,level_manual=True,answer_kind_manual=True)
    elif kind=="answer_kind":
        from .variable_info import ANSWER_KINDS,infer_variable
        require(v in ANSWER_KINDS,"答案结构不受支持。")
        require(not(v=="单选" and infer_variable(series,c)["answer_kind"]=="多选"),"该列含明确多选证据，不能将组合强行标成单选；请先拆分或核实数据。")
        book[c]["answer_kind"]=v;book[c]["answer_kind_manual"]=True
    elif kind=="survey_encode":
        require(book[c]["answer_kind"]=="单选" and book[c]["level"] in {"定类","定序","二分类"},
                f"{c} 的题型已改变，请移除其问卷编码步骤后重新生成。")
        config=json.loads(v)
        codes=config["codes"]
        answers,notes=single_answers(series)
        encoded=answers.map(codes)
        require(not (answers.notna() & encoded.isna()).any(), f"{c} 出现新选项，请重新生成问卷编码。")
        supplement=config.get("supplement")
        if notes.notna().any():
            require(bool(supplement),f"{c} 新增了补充填写，请重新生成问卷编码。")
        if supplement:
            new_column(frame,book,supplement,notes.astype("string"),book[c]["original"],"文本","开放题")
            book[supplement].update(level_manual=True, answer_kind_manual=True,
                                    generation={"source":c,"detail":"从单选答案中提取填写在选项后的补充文字。","reason":action.reason})
        frame[c]=encoded
        book[c].update(survey_encoding=True,encoding_reason=action.reason,value_labels={str(code):label for label,code in codes.items()})
    elif kind in {"category_encode","onehot"}:
        from .variable_info import infer_variable
        require(book[c].get("answer_kind")!="多选" and infer_variable(series,c)["answer_kind"]!="多选","该字段是多选题，请使用多选拆分，不能把组合编码成单选。")
        require(book[c].get("answer_kind")!="开放题","开放题请先按研究规则归类或重编码，再生成单选编码。")
        levels=sorted(series.dropna().astype(str).unique());require(1<=len(levels)<=100,"单选编码最多 100 个类别。")
        if kind=="category_encode":
            ordinal=book[c]["level"]=="定序"
            mapping=ordinal_codes(levels) if ordinal and not pd.api.types.is_numeric_dtype(series) else {
                value:i+1 for i,value in enumerate(sorted(levels,key=float) if ordinal else levels)}
            require(mapping is not None,"定序选项顺序需要先核实，请使用明确的对照表重编码。")
            frame[c]=series.map(lambda value:np.nan if pd.isna(value) else mapping[str(value)])
            book[c].update(level=book[c]["level"] if ordinal or len(levels)==2 else "定类",
                           answer_kind="单选",value_labels={str(code):value for value,code in mapping.items()})
        else:
            for level in levels:new_column(frame,book,f"{c}__{level}",series.map(lambda x:np.nan if pd.isna(x) else int(str(x)==level)),book[c]["original"],"二分类","单选")
    elif kind in {"minmax","log","sqrt","winsorize","flag_iqr","filter_range","fill_mean","fill_median"}:
        values=numeric(series);valid=values.dropna();require(len(valid)>0,"没有有效数值。")
        if kind=="minmax":require(valid.max()>valid.min(),"常数不能归一化。");frame[c]=(values-valid.min())/(valid.max()-valid.min());book[c]["unit"]="0–1"
        elif kind=="log":require(valid.gt(0).all(),"对数要求全部有效值大于零。");frame[c]=np.log(values);book[c]["unit"]="对数值"
        elif kind=="sqrt":require(valid.ge(0).all(),"平方根要求有效值非负。");frame[c]=np.sqrt(values);book[c]["unit"]="√("+book[c].get("unit","原值")+")"
        elif kind=="winsorize":
            lo,hi=map(float,v.split(","));require(0<=lo<hi<=1,"缩尾分位数须满足 0≤下限<上限≤1。");frame[c]=values.clip(valid.quantile(lo),valid.quantile(hi))
        elif kind=="filter_range":
            lo,hi=map(float,v.split(","));require(np.isfinite([lo,hi]).all() and lo<=hi,"范围无效。");frame=frame.loc[values.between(lo,hi)].copy()
        elif kind=="flag_iqr":
            q1,q3=valid.quantile([.25,.75]);iqr=q3-q1
            new_column(frame,book,c+"_异常标记",((values<q1-1.5*iqr)|(values>q3+1.5*iqr)).astype(float).where(values.notna()),book[c]["original"],"二分类","单选")
        else:
            require(book[c]["level"] not in {"定类","二分类","标识"},"类别、二分类或标识列请用众数或明确的固定值填补，不能直接使用均值/中位数。")
            fill=valid.mean() if kind=="fill_mean" else valid.median()
            if book[c]["level"]=="定序":require(fill in set(valid),"该填补值不是原有定序取值，请选择众数或明确的固定值。")
            frame[c]=values.fillna(fill)
    elif kind=="flag_duration":
        from .preprocessing import parse_duration
        values=parse_duration(series);require(not(series.notna()&values.isna()).any(),"存在无法解析的时长，先核实再标记。")
        threshold=float(v);require(np.isfinite(threshold) and threshold>=0,"最低秒数须非负且有限。")
        new_column(frame,book,c+"_低用时",values.lt(threshold).astype(float).where(values.notna()),book[c]["original"],"二分类","单选")
    elif kind=="flag_missing":new_column(frame,book,c+"_缺失标记",series.isna().astype(int),book[c]["original"],"二分类","单选")
    elif kind=="fill_mode":
        mode=series.dropna().mode();require(len(mode)>0,"整列缺失，无法使用众数。");require(len(mode)==1,"存在多个并列众数，请明确指定填充值。");frame[c]=series.fillna(mode.iloc[0])
    elif kind=="fill_value":
        try:fill=json.loads(v)
        except json.JSONDecodeError:fill=v
        require(not isinstance(fill,(list,dict)) and fill is not None,"固定填充值必须是数字或文本。")
        frame[c]=series.fillna(fill)
    elif kind=="replace_text":
        mapping=json.loads(v);require(isinstance(mapping,dict),"文字替换需 JSON 对照表。")
        for old,new in mapping.items():frame[c]=frame[c].map(lambda x:str(x).replace(str(old),str(new)) if pd.notna(x) else x)
    elif kind=="lower":frame[c]=series.map(lambda x:x.lower() if isinstance(x,str) else x)
    elif kind=="text":frame[c]=series.astype("string")
    elif kind=="boolean":
        values={"true":True,"false":False,"1":True,"0":False,"1.0":True,"0.0":False,"是":True,"否":False,"真":True,"假":False}
        converted=series.astype("string").str.strip().str.lower().map(values)
        require(not (series.notna() & converted.isna()).any(),"布尔值转换仅支持真/假、是/否、True/False 和 1/0。")
        frame[c]=converted.astype("boolean")
        book[c].update(level="二分类",answer_kind="单选",unit="")
    elif kind=="datetime":
        values=date_values(series,v)
        require(not(series.notna()&values.isna()).any(),"存在无法解析的日期，本批未应用。");frame[c]=values
        book[c]["level"]="日期时间";book[c]["answer_kind"]="单值"
    else:raise ValueError(f"不支持的批量操作：{kind}")
    return frame,book
