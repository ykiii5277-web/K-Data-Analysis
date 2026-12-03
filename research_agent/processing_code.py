"""Render recorded preprocessing steps as Python and R."""
import json
import math


STEP_NOTES = {
    "copy": ("按原行顺序复制来源列的所有值，保留空值和原有值类型。",),
    "derive_sum": ("按行对输入列求和。所有输入都非空时才给出合计，任一项缺失则该行结果记为缺失。",),
    "derive_mean": ("按行对输入列求算术平均值。所有输入都非空时才给出均值，任一项缺失则该行结果记为缺失。",),
    "derive_difference": ("按照输入顺序，用第一列减去第二列。任一项缺失时，差值也缺失。",),
    "derive_ratio": ("按照输入顺序，用第一列除以第二列。要求分母无零值，任一项缺失时，比值也缺失。",),
    "derive_count": ("逐行判断所选字段哪些有值，再将非空字段的个数相加。整行均未作答时结果为 0。",),
    "flag_straight": ("对每行统计所选题项的不同取值数。全部作答且值相同记为 1，出现不同值记为 0，有未答项则结果缺失。",),
    "flag_row_missing": ("对每行用缺失字段数除以所选字段数。该比例达到或超过指定阈值记为 1，其余记为 0。",),
    "standardize": ("用非缺失值计算均值和样本标准差，标准差的分母为有效样本数减 1。",
                    "逐项减去均值后除以样本标准差。要求标准差大于 0，原来缺失的位置继续保留缺失。"),
    "minmax": ("用非缺失值确定最小值和最大值，要求两者不同。",
               "每个值先减去最小值，再除以极差。最小值映射为 0，最大值映射为 1，缺失位置保持不变。"),
    "log": ("对每个有效值求以 e 为底的自然对数。输入须大于 0，缺失位置继续缺失。",),
    "sqrt": ("对每个有效值求非负平方根。输入须大于或等于 0，缺失位置继续缺失。",),
    "reverse": ("使用代码中的量表下界与上界。每个得分用两端点的和减去原得分，使低分和高分的方向互换，保留缺失。",),
    "winsorize": ("按代码中的分位概率，从非缺失值计算两个缩尾界限。",
                  "低于下限的值改为下限，高于上限的值改为上限。界内值、缺失和行数保持原样。"),
    "flag_iqr": ("从非缺失值计算第 25 和第 75 百分位数。两者之差是四分位距。",
                 "低于下四分位数减 1.5 倍四分位距或高于上四分位数加 1.5 倍四分位距记为 1，其余有效值记为 0，缺失仍缺失。"),
    "flag_missing": ("逐行判断来源列是否缺失。缺失记为 1，有记录记为 0。",),
    "fill_mean": ("先从有效记录计算算术平均值，再用该均值填补缺失位置。保留已观测的值。",),
    "fill_median": ("先从有效记录计算中位数，再用该中位数填补缺失位置。保留已观测的值。",),
    "fill_mode": ("从有效记录找出唯一的众数，再填入缺失位置。原流程在全列缺失或众数并列时要求另选规则。",),
    "fill_value": ("读取代码中的固定填充值，只填入当前缺失的记录。保留已观测的值。",),
    "label": ("复制来源列的值，在变量字典或列属性中写入用于说明含义的变量标签。",),
    "value_labels": ("复制来源列的值，记录原取值与显示文字的对照表，用于解释编码含义。",),
    "duration": ("复制来源列后调用K来数分解析器，将带时间单位的值统一为秒。已知单位为分钟或小时时，纯数字按该单位换算。",
                 "保留原本缺失。遇到非空且无法解析的值时，解析器会报错，需先核实或明确标记缺失。"),
    "flag_duration": ("调用K来数分解析器取得以秒计的时长。有效时长低于阈值记为 1，达到或超过阈值记为 0，原空值保持缺失。",),
    "datetime": ("复制来源列后调用K来数分解析器。指定格式时按该格式读取，其余情形沿用K来数分默认解析规则。",
                 "保留原本缺失。非空值无法解析时提示核查，以免把未能识别的日期当成缺失。"),
    "multiselect": ("按处理参数指定的分隔规则将一份作答拆成选项，为每个出现的选项生成一列。",
                    "有作答的记录中，选中该选项记为 1，未选中记为 0。整题未作答时，各选项列均保持缺失。"),
    "onehot": ("使用当前步骤记录的类别，为每个类别生成一列。",
               "逐行比较原类别与该列代表的类别。相同记为 1，其余已回答的类别记为 0，未作答的记录保持缺失。"),
    "category_encode": ("按当前步骤保存的类别与编码对照表查找每项的编号，缺失保持缺失。编码的统计含义以变量类型为准。",),
    "recode": ("按对照表逐条查找并替换取值。缺失及未列入对照表的值保持原样，整数形态的浮点值也可匹配对应的整数键。",),
    "replace_text": ("按给定顺序执行文字替换。按字面匹配每一处待替换内容，并保留缺失。",),
    "missing": ("将输入与给定的特殊缺失标记匹配。数值列也比较标记对应的数值。匹配项设为缺失，其余值保留。",),
    "trim": ("移除字符串两端的空白字符，保留中间的空格以及已有缺失。",),
    "lower": ("将文本中的大写字符转换为小写，保留原有空值。",),
    "numeric": ("去除两端空白和可识别的千位分隔逗号后转换为数值。",
                "原流程已检查非空记录可被解析。复用代码到新数据前，也要核对数值格式。"),
    "text": ("把有效值转换为字符串。保留原来缺失的记录，以便继续识别空值。",),
}


LEGACY_HEADER = "# df: the table immediately before this step\n"
LEGACY_R_SETUP = "# Set reticulate to the Python environment with the ResearchAgent project available.\n"
R_SETUP = "# 将 reticulate 指向已安装K来数分项目及依赖的 Python 环境。\n"


def explain_code(snippet, kind, columns, outputs):
    notes = STEP_NOTES.get(kind)
    if notes is None:
        return snippet
    header = [f"# 1. 输入是执行当前步骤前的数据表 df。读取的变量依次为 {', '.join(map(repr,columns))}。",
              f"# 2. {notes[0]}",
              *[f"#    {line}" for line in notes[1:]],
              f"# 3. 按原行顺序将结果写入 {', '.join(map(repr,outputs))}。保留来源变量。"]
    return "\n".join([*header, "", snippet])


def displayed_code(record, language):
    snippet = record.get("code",{}).get(language)
    if snippet and snippet.startswith(LEGACY_HEADER):
        snippet = snippet.removeprefix(LEGACY_HEADER).replace(LEGACY_R_SETUP,R_SETUP,1)
        return explain_code(snippet,record.get("operation"),record.get("sources",[]),record.get("outputs",[]))
    return snippet


def _r(value):
    if value is None:
        return "NA"
    if isinstance(value,bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value,(int,float)):
        if isinstance(value,float) and not math.isfinite(value):
            return "NaN" if math.isnan(value) else "Inf" if value>0 else "-Inf"
        return repr(value)
    if isinstance(value,dict):
        return f"setNames(list({', '.join(map(_r,value.values()))}), {_r(list(value))})"
    if isinstance(value,(list,tuple)):
        return f"c({', '.join(map(_r,value))})"
    return json.dumps(value,ensure_ascii=False)


def step_code(kind, columns, outputs, parameter, *, unit="", dtype="text", labels=None):
    """Use the names shown in the editor, on the data immediately before this step."""
    x=columns[0]
    out=outputs[0]
    source=f"df[{x!r}]"
    target=f"df[{out!r}]"
    rsource=f"df[[{_r(x)}]]"
    rtarget=f"df[[{_r(out)}]]"
    python=f"x = {source}\n"
    r=f"x <- {rsource}\n"
    if kind=="copy":
        python=f"{target} = {source}.copy()"
        r=f"{rtarget} <- {rsource}"
    elif kind in {"derive_sum","derive_mean","derive_difference","derive_ratio","derive_count","flag_straight","flag_row_missing"}:
        config=json.loads(parameter)
        threshold=config.get("threshold",.5)
        py_formula={
            "derive_sum":f"x.sum(axis=1, min_count={len(columns)})",
            "derive_mean":"x.mean(axis=1).where(x.notna().all(axis=1))",
            "derive_difference":"x.iloc[:, 0] - x.iloc[:, 1]",
            "derive_ratio":"x.iloc[:, 0] / x.iloc[:, 1]",
            "derive_count":"x.notna().sum(axis=1)",
            "flag_straight":'x.nunique(axis=1).le(1).where(x.notna().all(axis=1)).astype("Float64")',
            "flag_row_missing":f"(x.isna().mean(axis=1) >= {threshold!r}).astype(int)",
        }
        r_formula={
            "derive_sum":"rowSums(x)", "derive_mean":"rowMeans(x)",
            "derive_difference":"x[[1]] - x[[2]]", "derive_ratio":"x[[1]] / x[[2]]",
            "derive_count":"rowSums(!is.na(x))",
            "flag_straight":"apply(x, 1, function(a) if (anyNA(a)) NA_integer_ else as.integer(length(unique(a)) <= 1L))",
            "flag_row_missing":f"as.integer(rowMeans(is.na(x)) >= {_r(threshold)})",
        }
        python=f"x = df[{columns!r}]\n{target} = {py_formula[kind]}"
        r=f"x <- df[{_r(columns)}]\n{rtarget} <- {r_formula[kind]}"
    elif kind in {"standardize","minmax","log","sqrt","reverse","winsorize","flag_iqr","flag_missing","fill_mean","fill_median","fill_mode","fill_value"}:
        options = {}
        if kind in {"reverse","winsorize"}:
            low,high=map(float,parameter.split(","))
            options={"reverse":(f"{low!r} + {high!r} - x",f"{_r(low)} + {_r(high)} - x"),
                     "winsorize":(f"x.clip(x.quantile({low!r}), x.quantile({high!r}))",
                                  f"pmax(quantile(x, {_r(low)}, na.rm = TRUE), pmin(x, quantile(x, {_r(high)}, na.rm = TRUE)))")}
        if kind=="fill_value":
            try:value=json.loads(parameter)
            except json.JSONDecodeError:value=parameter
            options["fill_value"]=(f"x.fillna({value!r})",f"replace(x, is.na(x), {_r(value)})")
        options.update({
            "standardize":("(x - x.mean()) / x.std(ddof=1)","(x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)"),
            "minmax":("(x - x.min()) / (x.max() - x.min())","(x - min(x, na.rm = TRUE)) / diff(range(x, na.rm = TRUE))"),
            "log":("np.log(x)","log(x)"), "sqrt":("np.sqrt(x)","sqrt(x)"),
            "flag_iqr":("((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).astype(float).where(x.notna())",
                        "as.integer(x < q[1] - 1.5 * diff(q) | x > q[2] + 1.5 * diff(q))"),
            "flag_missing":("x.isna().astype(int)","as.integer(is.na(x))"),
            "fill_mean":("x.fillna(x.mean())","replace(as.numeric(x), is.na(x), mean(x, na.rm = TRUE))"),
            "fill_median":("x.fillna(x.median())","replace(as.numeric(x), is.na(x), median(x, na.rm = TRUE))"),
        })
        if kind in {"log","sqrt"}:
            python="import numpy as np\n"+python
        if kind=="flag_iqr":
            python+="q1, q3 = x.quantile([0.25, 0.75])\n"
            r+="q <- quantile(x, c(.25, .75), na.rm = TRUE, type = 7)\n"
        if kind=="fill_mode":
            r+="observed <- unique(x[!is.na(x)])\nmode_value <- observed[which.max(tabulate(match(x, observed)))]\n"
            options[kind]=("x.fillna(x.mode().iloc[0])","replace(x, is.na(x), mode_value)")
        formula,rformula=options[kind]
        python+=f"{target} = {formula}"
        r+=f"{rtarget} <- {rformula}"
    elif kind in {"label","value_labels"}:
        value=parameter if kind=="label" else json.loads(parameter)
        name="label" if kind=="label" else "value_labels"
        value=str(value) if kind=="label" else {str(k):str(v) for k,v in value.items()}
        python=f"{target} = {source}.copy()\ncodebook = globals().get('codebook', {{}})\ncodebook.setdefault({out!r}, {{}})[{name!r}] = {value!r}"
        r=f"{rtarget} <- {rsource}\nattr({rtarget}, {_r(name)}) <- {_r(value)}"
    elif kind in {"duration","flag_duration","datetime","multiselect"}:
        # These parsers are shared with the application to retain its exact format and missing-value rules.
        # R can reproduce them through reticulate, with the same Python environment.
        direct=kind in {"flag_duration","multiselect"}
        actions=[{"action":kind,"column":x,"value":parameter}] if direct else [
            {"action":"copy","column":x,"value":out},{"action":kind,"column":out,"value":parameter}]
        python=("from research_agent.preprocessing import apply_actions\n"
                "book = globals().get('codebook') or {}\n")
        r=(R_SETUP+
           "library(reticulate)\nengine <- import('research_agent.preprocessing')\n"
           "pd <- import('pandas')\n"
           "book <- if (exists('codebook')) codebook else list()\n")
        if kind=="duration" and unit:
            python+=f"book.setdefault({x!r}, {{}})['unit'] = {unit!r}\n"
            r+=f"book[[{_r(x)}]][['unit']] <- {_r(unit)}\n"
        python+=f"steps = {actions!r}\ndf, codebook, _ = apply_actions(df, steps, book)"
        r+=(f"steps <- list({', '.join(map(_r,actions))})\n"
           "result <- engine$apply_actions(pd$DataFrame(df), steps, book)\n"
           "df <- result[[1]]\ncodebook <- result[[2]]")
    elif kind in {"onehot","category_encode"}:
        mapping=labels or {}
        def rlabel(value):
            return float(value) if dtype in {"numeric","double"} else value=="True" if dtype=="boolean" else value
        cast={"numeric":"as.numeric(x)","double":"as.numeric(x)","boolean":"as.logical(x)"}.get(dtype,"as.character(x)")
        if kind=="onehot":
            for target_name,value in mapping.items():
                python+=f"df[{target_name!r}] = x.map(lambda v: int(str(v) == {value!r}) if pd.notna(v) else float('nan'))\n"
                r+=f"df[[{_r(target_name)}]] <- as.integer({cast} == {_r(rlabel(value))})\n"
            python="import pandas as pd\n"+python
        else:
            python+=f"codes = {mapping!r}\n{target} = x.astype('string').map(codes)"
            r+=f"{rtarget} <- {_r(list(mapping.values()))}[match({cast}, {_r([rlabel(value) for value in mapping])})]"
    elif kind in {"recode","replace_text","missing","trim","lower","numeric","text"}:
        if kind=="recode":
            mapping=json.loads(parameter)
            python+=f"""mapping = {mapping!r}
def recode(value):
    if pd.isna(value):
        return value
    key = str(value)
    if key not in mapping and isinstance(value, (float, np.floating)) and np.isfinite(value) and value.is_integer():
        key = str(int(value))
    return mapping.get(key, value)
{target} = x.map(recode)"""
            python="import numpy as np\nimport pandas as pd\n"+python
            r+=f"codes <- {_r(mapping)}\nkey <- as.character(x)\n"
            if dtype=="double":
                r+="""integral <- !is.na(x) & is.finite(x) & x == trunc(x)
if (any(integral)) {
  alternate <- paste0(key, ".0")
  use <- integral & alternate %in% names(codes)
  key[use] <- alternate[use]
}
"""
            elif dtype=="boolean":
                r+='key <- ifelse(x, "True", "False")\n'
            r+=f"""out <- lapply(seq_along(x), function(i) if (key[i] %in% names(codes)) codes[[key[i]]] else x[i])
types <- unique(vapply(out[!vapply(out, is.na, logical(1))], typeof, ""))
if (length(types) <= 1L || all(types %in% c("integer", "double"))) {{
  out <- unlist(lapply(out, function(value) if (is.na(value)) NA else value), use.names = FALSE)
}}
{rtarget} <- out"""
        elif kind=="replace_text":
            mapping=json.loads(parameter)
            python+="import pandas as pd\n"
            r+="x <- as.character(x)\n"
            for old,new in mapping.items():
                python+=f"x = x.map(lambda v: str(v).replace({str(old)!r}, {str(new)!r}) if pd.notna(v) else v)\n"
                r+=f"x <- gsub({_r(str(old))}, {_r(str(new))}, x, fixed = TRUE)\n"
            python+=f"{target} = x"
            r+=f"{rtarget} <- x"
        elif kind=="missing":
            markers=[v.strip() for v in parameter.split("|")]
            python+=f"""import pandas as pd
markers = {markers!r}
mask = x.astype(str).str.strip().isin(markers)
if pd.api.types.is_numeric_dtype(x):
    mask = mask | x.isin(pd.to_numeric(pd.Series(markers), errors="coerce").dropna())
{target} = x.mask(mask)"""
            r+=f"""markers <- {_r(markers)}
mask <- trimws(as.character(x)) %in% markers
if (is.numeric(x)) mask <- mask | x %in% na.omit(suppressWarnings(as.numeric(markers)))
{rtarget} <- replace(x, mask, NA)"""
        else:
            formulas={
                "trim":("x.map(lambda v: v.strip() if isinstance(v, str) else v)","if (is.character(x)) trimws(x) else x"),
                "lower":("x.map(lambda v: v.lower() if isinstance(v, str) else v)","if (is.character(x)) tolower(x) else x"),
                "numeric":("pd.to_numeric(x.astype('string').str.strip().str.replace(r'(?<=\\d),(?=\\d{3}(?:\\D|$))', '', regex=True), errors='coerce').astype(float)",
                           'as.numeric(gsub("(?<=\\\\d),(?=\\\\d{3}(?:\\\\D|$))", "", trimws(as.character(x)), perl = TRUE))'),
                "text":("x.astype('string')","as.character(x)"),
            }
            formula,rformula=formulas[kind]
            if kind=="numeric":
                python="import pandas as pd\n"+python
            python+=f"{target} = {formula}"
            r+=f"{rtarget} <- {rformula}"
    else:
        raise ValueError(f"暂无法显示 {kind} 的处理代码。")
    return {"python":explain_code(python.rstrip(),kind,columns,outputs),
            "r":explain_code(r.rstrip(),kind,columns,outputs)}
