"""Local variable semantics. No observations are sent to an API by this module."""
import json
import re
import unicodedata
import numpy as np
import pandas as pd
from .data import numeric_columns
from .survey import MULTI_SEPARATOR, SKIPPED, SUPPLEMENT, multiselect_labels, ordinal_codes

LEVELS = ["连续", "定类", "定序", "二分类", "标识", "文本", "日期时间"]
ANSWER_KINDS = ["单值", "单选", "多选", "开放题", "待确认"]
STORAGE_LABELS = {"numeric":"数值", "duration":"数值（秒）", "text":"文本", "datetime":"日期时间", "boolean":"布尔值"}
VARIABLE_TYPES = {
    "numeric": ("数值", "连续", "单值", "可以计算平均值或差值的测量值、金额、次数等。"),
    "duration": ("时长（秒）", "连续", "单值", "统一换算成秒的时长，例如 488秒、2分30秒。"),
    "nominal": ("定类", "定类", "单选", "选项仅用于区分类别，例如地区、职业或分组。"),
    "ordinal": ("定序", "定序", "单选", "选项有先后次序，例如年龄档、满意度。"),
    "binary": ("二分类", "二分类", "单选", "最多两个状态，例如有/无或选中/未选中。"),
    "multiple": ("多选", "定类", "多选", "每行可以选择多个选项。可拆为独立的 0/1 列。"),
    "text": ("文本", "文本", "开放题", "保留原文，例如开放回答、备注。"),
    "datetime": ("日期时间", "日期时间", "单值", "日期或时间戳，可用于按时间排列。"),
    "identifier": ("标识", "标识", "单值", "用来识别或配对样本，例如答卷序号、受试者 ID。"),
    "review": ("待确定", "文本", "待确认", "证据不足，确认含义后可用于统计。"),
}
TYPE_LABELS = {key: spec[0] for key, spec in VARIABLE_TYPES.items()}
OPEN_QUESTION = re.compile(r"备注|建议说明|开放[式类]?题|自由填写|填空题|留言|详细描述|简要说明|说明原因|请描述|请叙述|请谈谈|有何建议|什么建议|如何看待|open.?ended",re.I)
CALENDAR_NAME = re.compile(r"(?:月(?:份|分)|星期(?:几)?|周几|month|weekday|dayofweek|day_of_week|\bdow|_dow)"
                           r"(?:[ _\-]*(?:名称|标签|编码|序号|代码|code|number|label|num|id|index))?$", re.I)


def is_calendar_label(name):
    return bool(CALENDAR_NAME.search(unicodedata.normalize("NFKC", str(name)).strip()))


def calendar_order(counts):
    month = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    weekday = "mon tue wed thu fri sat sun".split()
    labels = [str(value).strip().casefold() for value in counts.index]
    for periods in (month, weekday):
        if all(label[:3] in periods for label in labels):
            order = sorted(range(len(labels)), key=lambda i: periods.index(labels[i][:3]))
            return counts.iloc[order]
    if all(re.fullmatch(r"\d+(?:\.0+)?(?:月)?", label) for label in labels):
        return counts.iloc[sorted(range(len(labels)), key=lambda i: float(labels[i].removesuffix("月")))]
    return counts


def storage_type(series, unit=""):
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "duration" if unit=="秒" else "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def variable_type(info):
    """The single user-facing type, including metadata saved before this version."""
    level, kind = info.get("level"), info.get("answer_kind")
    if level not in LEVELS and info.get("variable_type") in VARIABLE_TYPES:
        return info["variable_type"]
    if kind in {"多选", "开放题", "待确认"}:
        return {"多选": "multiple", "开放题": "text", "待确认": "review"}[kind]
    if level=="连续" and info.get("unit")=="秒":
        return "duration"
    return next((key for key, (_, measurement, _, _) in VARIABLE_TYPES.items()
                 if measurement==level and key not in {"duration", "multiple", "review"}), "review")

def concise_name(name):
    text=re.sub(r"^\s*(?:第)?\d+[、.．:：)）\s]+","",str(name)).strip()
    rules=[(r"^(?:您|你)?(?:目前|当前)?的?性别(?:是|为|$)","性别"),(r"^(?:您|你)?(?:目前|当前)?的?年龄(?:段|是|为|$)","年龄段" if "年龄段" in text else "年龄"),
        (r"^(?:您|你)?(?:目前|当前)?的?身份(?:是|为|$)","身份"),(r"可支配收入","月可支配收入"),(r"生活费","月生活费"),(r"生源地","生源地"),
        (r"所用时间|答题用时|填写用时","所用时间"),(r"设备.*玩游戏|使用.*设备.*游戏","游戏设备"),
        (r"接触.*游戏.*年限|游戏接触年限","游戏接触年限"),(r"每周.*游戏.*时间|周.*游戏.*时长","周游戏时长"),
        (r"获取.*游戏.*信息.*渠道","游戏信息渠道"),(r"游玩模式","游玩模式偏好"),(r"场景.*玩游戏","游戏场景"),
        (r"游戏类型.*常玩|常玩.*游戏类型|类型中.*常玩","游戏类型偏好"),
        (r"持续.*游玩.*原因|持续.*游玩.*动机","持续游玩动机"),(r"放弃.*游戏.*原因","弃游原因"),
        (r"游戏本身以外.*内容|游戏.*衍生.*关注","游戏衍生关注"),
        (r"一年.*游戏.*花费|一年.*游戏.*支出","年度游戏支出"),(r"付费项目","游戏付费项目"),
        (r"游戏.*消费.*考虑|游戏.*消费.*因素","消费决策因素"),(r"未来.*最可能|未来.*期待","未来游戏期待"),
        (r"最喜爱.*游戏|最喜欢.*一款游戏","最喜爱游戏"),(r"期待.*新游|期待.*新.*游戏","新游期待"),
        (r"游戏.*生活.*影响","游戏生活影响"),(r"探索.*故事.*世界|叙事.*世界观","叙事探索偏好"),
        (r"社交.*游戏|游戏.*社交","游戏社交动机"),(r"服务.*满意","服务满意度")]
    for pattern,target in rules:
        if re.search(pattern,text):return target
    text=re.sub(r"^(?:请选择|请选出|请根据).*?(?:态度|观点|陈述)[：:、\-—]*","",text)
    text=re.sub(r"[（(][^）)]*(?:单选|多选|限选|必填|可选)[^）)]*[）)]","",text)
    text=re.sub(r"^(?:您|你|我)(?:目前|当前)?的?","",text)
    text=re.sub(r"(?:以下|下列|以下哪种|哪种|哪些|哪几种|何种|大约|主要|最主要)","",text)
    text=re.sub(r"(?:是|为)(?:什么)?[？?。]*$","",text).strip(" ？?。:：，,")
    if len(text)>18:
        # Unknown constructs remain distinct; the complete item is kept in the codebook.
        text=text[:16]+"题项"
    return text or str(name)

def infer_variable(series,name):
    valid=series.dropna()
    text=valid.astype(str).str.strip()
    answered=~text.isin(SKIPPED | {""})
    valid,text=valid[answered],text[answered]
    n=len(valid); unique=int(valid.nunique())
    explicit=bool(re.search(r"多选|可选多项|可多选|选择所有",name))
    separator=MULTI_SEPARATOR
    if explicit and not text.str.contains(separator,regex=True).any() and text.str.contains(r"[,，、]",regex=True).any():separator=r"[,，、]"
    tokens=multiselect_labels(text,separator)
    counts=tokens.map(len); multiple=int((counts>1).sum())
    token_flat=[item for row in tokens for item in row]
    repeated=len(token_flat)>len(set(token_flat))
    free_text=bool(OPEN_QUESTION.search(name))
    multi=explicit or (multiple>0 and (repeated or text.str.replace(SUPPLEMENT,"",regex=True).str.contains("┋",regex=False).any()) and not free_text)
    evidence=f"非空 {n}；不同取值 {unique}；检测到多段分隔 {multiple} 行；分隔后最多 {int(counts.max()) if n else 0} 段"
    identifier=bool(re.search(r"(?:^id$|^代码$|编号|序号|样本ID|受试者ID|手机号|联系电话|电话号码|^手机$|^电话$|邮编|证件)",name,re.I))
    is_numeric=pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    numeric_text=pd.to_numeric(text,errors="coerce")
    numeric_fraction=float(numeric_text.notna().mean()) if n else 0.
    leading_zero=bool(n and text.str.match(r"^0\d+$").any())
    numeric_like=is_numeric or (n>0 and numeric_fraction==1. and not leading_zero)
    date_like=False
    if not is_numeric and n and text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?$").all():
        date_like=bool(pd.to_datetime(text,format="mixed",errors="coerce").notna().all())
    indicator=is_numeric and "__" in name and n>0 and set(valid.unique())<={0,1}
    interval=bool(n and text.str.match(r"^\s*\d+(?:\.\d+)?\s*(?:[-~～至]\s*\d|.*(?:以下|以上))").mean()>.5)
    labels=text.str.replace(r"〖[^〖〗]*〗$","",regex=True).str.strip()
    observed_labels=labels.unique()
    label_count=len(observed_labels)
    unit=""
    if is_calendar_label(name) and not (multi or free_text or date_like or pd.api.types.is_datetime64_any_dtype(series)):
        level,kind="定类","单选"
        evidence += "；月份或星期标签用于分组，数字编码不表示度量"
    elif indicator:level,kind="二分类","单选"
    elif identifier:level,kind="标识","单值"
    elif multi:level,kind="定类","多选"
    elif free_text:level,kind="文本","开放题"
    elif pd.api.types.is_bool_dtype(series):level,kind="二分类","单选"
    elif pd.api.types.is_datetime64_any_dtype(series) or date_like:level,kind="日期时间","单值"
    elif multiple>0 and not free_text:level,kind="文本","待确认"
    elif numeric_like:
        numeric_values=valid if is_numeric else numeric_text
        binary=n>=6 and set(numeric_values.unique())<={0,1}
        ordinal=bool(re.search(r"评分|量表|程度|满意|同意|频率|^我|请选择.*(?:态度|观点)",name)) and unique<=10
        nominal=bool(re.search(r"性别|身份|生源地|渠道|游玩模式|游戏类型|游戏场景|哪种设备|游戏设备|来源|^组$|分组|组别|批次|类别|^类型$|职业|地区",name)) and unique<=40 and numeric_values.between(0,100).all()
        level="二分类" if binary or (nominal and unique==2) else "定序" if ordinal else "定类" if nominal else "连续";kind="单选" if binary or ordinal or nominal else "单值"
        ambiguous=(level=="连续" and n>=12 and 3<=unique<=8 and not re.search(r"值|数量|次数|分数|成绩|金额|总分|收入|年龄|时长|时间|用时|计量|计数|\b(?:count|amount|score|total)\b",name,re.I)
                   and numeric_values.min() in {0,1} and numeric_values.between(0,10).all() and numeric_values.mod(1).eq(0).all())
        if ambiguous:level,kind="文本","待确认"
    elif interval or (0<label_count<=20 and ordinal_codes(observed_labels)):level,kind="定序","单选"
    elif 1<=label_count<=max(10,min(40,n//2)) and not free_text:level,kind="二分类" if label_count==2 else "定类","单选"
    else:level,kind="文本","单值"
    if kind not in {"多选","开放题"} and any(word in name for word in ("所用时间","用时","时长","耗时")) and n:
        from .preprocessing import parse_duration
        if parse_duration(valid).notna().mean()>=.9 and not interval:
            level,kind="连续","单值"
            unit=("小时" if "小时" in name else "分钟" if "分钟" in name else "秒" if "秒" in name else "") if is_numeric else "秒"
    max_answers=int(counts.max()) if n else 0
    response_multiple=multiple
    if kind not in {"多选","待确认"}:
        max_answers=1 if n and text.str.len().gt(0).any() else 0
        response_multiple=0
        if multiple:evidence+=f"；按{kind}整体解释，文本分隔片段不作多选"
    return {"original":name,"dtype":str(series.dtype),"level":level,"answer_kind":kind,"unit":unit,
        "separator":separator,"max_answers":max_answers,"multiple_rows":response_multiple,
        "unique_count":unique,"numeric_parseable_fraction":numeric_fraction,"leading_zero_codes":leading_zero,"evidence":evidence,"label":name,"value_labels":{}}

def infer_dictionary(df,previous=None):
    book={}
    for c in df:
        old=(previous or {}).get(c,{})
        info=infer_variable(df[c],c)
        if info["answer_kind"] not in {"多选","开放题"} and OPEN_QUESTION.search(old.get("original") or "") and not old.get("answer_kind_manual"):
            original_info=infer_variable(df[c],old["original"])
            if original_info["answer_kind"]=="开放题":info=original_info
        for key in ("original","label","value_labels","unit"):
            if old.get(key):info[key]=old[key]
        inferred_open=info["answer_kind"]=="开放题" and not old.get("answer_kind_manual")
        if old.get("level") in LEVELS and (not inferred_open or old.get("level_manual")):info["level"]=old["level"]
        if old.get("answer_kind") in ANSWER_KINDS:
            if old["answer_kind"] in {"多选","开放题"} or old.get("answer_kind_manual") or info["answer_kind"] not in {"多选","开放题"}:info["answer_kind"]=old["answer_kind"]
        if info["answer_kind"]=="开放题":
            info["max_answers"]=int(df[c].notna().any());info["multiple_rows"]=0
        for key in ("level_manual","answer_kind_manual","survey_encoding","generation","encoding_reason","processing_code",
                    "name_pending","name_confirmed"):
            if key in old:info[key]=old[key]
        info["variable_type"]=variable_type(info)
        book[c]=info
    return book

def dictionary_frame(df,book=None):
    book=infer_dictionary(df,book)
    return pd.DataFrame([{"变量":c,"原始题干":v["original"],"变量类型":TYPE_LABELS[v["variable_type"]],
        "单位":v.get("unit",""),"每行最多选项":v["max_answers"],"不同取值":v["unique_count"],
        "变量标签":v.get("label",""),"值标签":json.dumps(v.get("value_labels",{}),ensure_ascii=False),"判断依据":v["evidence"]} for c,v in book.items()])

def multiselect_summary(df,book=None):
    rows=[]
    for c,v in infer_dictionary(df,book).items():
        if v["answer_kind"]!="多选":continue
        answers=multiselect_labels(df[c],v["separator"])
        answers=answers[answers.map(bool)]
        counts=answers.explode().value_counts()
        for option,count in counts.items():rows.append({"变量":c,"选项":option,"受访者数":int(count),"有效答题人数":len(answers),"个案百分比":count/max(len(answers),1)*100})
    return pd.DataFrame(rows)

def validate_answer_usage(plan,book):
    used=[plan.outcome,plan.group,plan.batch,*plan.predictors,*plan.covariates,*plan.variables]
    multi=[c for c in dict.fromkeys(used) if c and book.get(c,{}).get("answer_kind")=="多选"]
    if multi:
        raise ValueError("这些字段是多选题，不能把选项组合当作单选类别："+"、".join(multi)+"。请先在整理页拆分为 0/1 列，再选择多选题统计或相应分析。")
