"""Generate single-file scripts for the step preview and the lesson pane."""
import base64
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
from pprint import pformat
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog import method_path
from .export import ANALYSIS_SOURCE_MODULES


def packages(kind):
    if kind == "frequency":
        return ["pandas", "matplotlib"]
    names = ["numpy", "pandas", "scipy", "statsmodels", "pydantic", "matplotlib", "seaborn"]
    if kind.startswith("ml_") or kind in {"pca", "factor_analysis", "efa", "harman", "ridge", "lasso",
            "pls", "kmeans", "hierarchical", "dbscan", "mds", "viz_roc", "latent_lpa", "latent_lca"}:
        names.append("scikit-learn")
    extra = {"viz_wordcloud": "wordcloud", "ml_xgboost": "xgboost", "ml_lightgbm": "lightgbm",
             "ml_catboost": "catboost"}.get(kind)
    if extra:
        names.append(extra)
    return names


@lru_cache(maxsize=1)
def embedded_helpers():
    # Source-only archive so copied scripts can use the same numerical routines offline.
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr("step_stats/__init__.py", "")
        for name in ANALYSIS_SOURCE_MODULES:
            source = Path(__file__).with_name(name + ".py").read_bytes()
            archive.writestr(f"step_stats/{name}.py", source)
    return "\n".join(wrap(base64.b64encode(stream.getvalue()).decode("ascii"), 100))


READ_INPUT = '''
# CSV 使用 UTF-8 编码；精确复现时使用「导出复现输入」生成的 JSON 保留原列类型。
if input_file.suffix.lower() == ".csv":
    data = pd.read_csv(input_file, encoding="utf-8-sig")
else:
    snapshot = json.loads(input_file.read_text(encoding="utf-8-sig"))
    data = pd.DataFrame(snapshot["data"], columns=snapshot["columns"])
    for column, dtype in snapshot["dtypes"].items():
        data[column] = pd.to_datetime(data[column]) if dtype.startswith("datetime") else data[column].astype(dtype)
output = input_file.parent / "python_results"
output.mkdir(exist_ok=True)
'''


def frequency_scripts(plan, filename, header):
    fields = plan.variables or [plan.outcome]
    include = plan.options.get("include_missing", True)
    sort_labels = plan.options.get("frequency_order") == "label"
    require = plan.options.get("missing_rows") == "require"
    python = header + f"""
from pathlib import Path
from types import SimpleNamespace
import json
import pandas as pd
import matplotlib.pyplot as plt

input_file = Path({json.dumps(filename)})
fields = {fields!r}
extra_views = {plan.detail_figures!r}
include_missing = {include}
sort_labels = {sort_labels}
{READ_INPUT}
if {require} and data[fields].replace([float("inf"), -float("inf")], float("nan")).isna().any().any():
    raise ValueError("所选字段存在缺失或非有限值。")
if not {plan.duplicates_acknowledged} and data.duplicated().any():
    raise ValueError("请先核实完全重复行。")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
result = SimpleNamespace(n_used=len(data), tables={{}})
for index, field in enumerate(fields, 1):
    # 每列独立计算；总百分比用全部记录，有效百分比用本列非缺失记录。
    counts = data[field].value_counts(dropna=not include_missing)
    if sort_labels:
        counts = counts.iloc[sorted(range(len(counts)), key=lambda i: str(counts.index[i]))]
    if len(counts) > 200:
        raise ValueError(f"{{field}} 超过 200 个类别，请先分组。")
    table = counts.rename("频数").rename_axis("取值").reset_index()
    table["总百分比"] = table["频数"] / len(data) * 100
    table["有效百分比"] = (table["频数"] / max(1, data[field].count()) * 100).where(table["取值"].notna())
    table["取值"] = table["取值"].astype("string").fillna("（缺失）")
    result.tables[field] = table
    print(field, table.to_string(index=False), sep="\\n")
    table.to_csv(output / f"table_{{index:02d}}.csv", index=False, encoding="utf-8-sig")
    if len(table):
        plot = table.head(25).iloc[::-1].plot.barh(x="取值", y="频数", title=field, legend=False)
        plot.figure.tight_layout()
        plot.figure.savefig(output / f"frequency_{{index:02d}}.png", dpi=180)
        plt.close(plot.figure)
        if f"coverage_{{index}}" in extra_views and len(table) >= 3:
            ranked = table["频数"].sort_values(ascending=False)
            fig, ax = plt.subplots()
            ax.step(range(1, len(ranked)+1), ranked.cumsum()/ranked.sum()*100, where="mid")
            ax.set(xlabel="高频类别数", ylabel="占表内记录（%）", title=field)
            fig.savefig(output / f"coverage_{{index}}.png", dpi=180)
            plt.close(fig)
"""
    r = header.split("# Python 环境")[0] + f"""
# CSV 只需 R 自带的包；读取 JSON 时先执行 install.packages("jsonlite")。
input_file <- {json.dumps(filename)}
fields <- c({", ".join(json.dumps(name, ensure_ascii=False) for name in fields)})
extra_views <- c({", ".join(json.dumps(key) for key in plan.detail_figures)})
if (grepl("\\\\.csv$", input_file, ignore.case=TRUE)) {{
  data <- read.csv(input_file, check.names=FALSE, fileEncoding="UTF-8-BOM", colClasses="character", na.strings="")
}} else {{
  raw <- jsonlite::fromJSON(input_file, simplifyVector=FALSE)
  data <- as.data.frame(lapply(seq_along(raw$columns), function(i)
    vapply(raw$data, function(row) if (is.null(row[[i]])) NA_character_ else as.character(row[[i]]), "")),
    optional=TRUE, stringsAsFactors=FALSE)
  names(data) <- unlist(raw$columns)
}}
if ({str(require).upper()} && anyNA(data[fields])) stop("所选字段存在缺失。")
if (!{str(plan.duplicates_acknowledged).upper()} && anyDuplicated(data)) stop("请先核实完全重复行。")
output <- file.path(dirname(input_file), "r_results")
dir.create(output, showWarnings=FALSE)
tables <- list()
for (i in seq_along(fields)) {{
  x <- data[[fields[i]]]
  # 保留首次出现顺序用于相同频数的类别，缺失值单独计数。
  labels <- unique(x)
  if (!{str(include).upper()}) labels <- labels[!is.na(labels)]
  if (length(labels) > 200) stop("取值超过 200 类，请先分组。")
  n <- tabulate(match(x, labels), nbins=length(labels))
  tab <- data.frame(取值=ifelse(is.na(labels), "（缺失）", labels), 频数=n,
    总百分比=100*n/length(x), 有效百分比=ifelse(is.na(labels), NA_real_, 100*n/sum(!is.na(x))))
  idx <- if ({str(sort_labels).upper()}) order(ifelse(is.na(labels),"nan",labels),method="radix") else order(-n)
  tab <- tab[idx,,drop=FALSE]
  tables[[fields[i]]] <- tab
  print(tab)
  write.csv(tab, file.path(output, sprintf("table_%02d.csv",i)), row.names=FALSE, fileEncoding="UTF-8")
  if (nrow(tab)) {{
    shown <- head(tab, 25)
    png(file.path(output,sprintf("frequency_%02d.png",i)),width=1100,height=750)
    par(mar=c(5,9,4,2))
    barplot(rev(shown$频数), names.arg=rev(shown$取值), horiz=TRUE, las=1, main=fields[i], xlab="频数")
    dev.off()
    if (paste0("coverage_",i) %in% extra_views && nrow(tab) >= 3) {{
      ranked <- sort(tab$频数, decreasing=TRUE)
      png(file.path(output,sprintf("coverage_%d.png",i)),width=1100,height=750)
      plot(seq_along(ranked), cumsum(ranked)/sum(ranked)*100, type="s",
           xlab="高频类别数", ylab="占表内记录（%）", main=fields[i])
      dev.off()
    }}
  }}
}}
"""
    return python, r


def step_execution_code(plan, filename="input_snapshot.json", introduction=""):
    header = f"# -*- coding: utf-8 -*-\n# {method_path(plan.kind)}\n" + introduction
    header += "# Python 环境：python -m pip install " + " ".join(packages(plan.kind)) + "\n"
    if plan.kind == "frequency":
        return frequency_scripts(plan, filename, header)
    settings = plan.model_dump(exclude_defaults=True)
    python = header + f"""
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from zipfile import ZipFile
import base64
import json
import sys
import pandas as pd

# 第一步：修改数据路径。参数保留本次实际选择，未填写项沿用随脚本提供的版本默认值。
input_file = Path({json.dumps(filename)})
parameters = {pformat(settings, sort_dicts=False)}
{READ_INPUT}
# 第二步：核验参数，按本步骤的样本筛选、模型与参数计算。
def calculate():
    from step_stats.analysis import run_analysis
    from step_stats.models import AnalysisPlan
    from step_stats.charts import create_charts
    from step_stats.export import dump_json, result_payload
    plan = AnalysisPlan.model_validate(parameters)
    result = run_analysis(data, plan)
    # 第三步：查看指标，保存完整数表和图形。每项统计使用与窗口相同的计算函数。
    print(result.method, result.metrics, result.warnings)
    dump_json(output / "results.json", result_payload(result))
    pd.DataFrame({{"表名": list(result.tables)}}).to_csv(output / "tables.csv", index=False, encoding="utf-8-sig")
    for i, (title, table) in enumerate(result.tables.items(), 1):
        print(title, table.head(10), sep="\\n")
        table.to_csv(output / f"table_{{i:02d}}.csv", index=False, encoding="utf-8-sig")
    create_charts(data, plan, result, output / "charts")
    return result

# 以下是随脚本携带的统计函数源码（ZIP 文本编码），支持离线运行。
# 如需阅读实现，可将解码后的 stats.zip 另存并解压，用文本编辑器打开其中的 .py 文件。
source_zip = """
    python += "'''\n" + embedded_helpers() + "\n'''\n" + """
with TemporaryDirectory() as folder:
    with ZipFile(BytesIO(base64.b64decode(source_zip))) as archive:
        archive.extractall(folder)
    sys.path.insert(0, folder)
    try:
        result = calculate()
    finally:
        sys.path.remove(folder)
        for module in list(sys.modules):
            if module == "step_stats" or module.startswith("step_stats."):
                sys.modules.pop(module)
"""
    # Running Python in a child process keeps RStudio's active session and Python
    # environment independent. Parameters and data path stay editable in one file.
    bridge = python.replace("input_file = Path(" + json.dumps(filename) + ")",
                            'import os\ninput_file = Path(os.environ["K_ANALYSIS_INPUT"])')
    delimiter = "---"
    while ")" + delimiter + '"' in bridge:
        delimiter += "-"
    r = header + f"""
# 需要 R 4.0 或以上；此方法通过 R 自带的 system2 调用 Python 复算。
# 修改此处路径，也可把 python 改为已经安装上述库的解释器绝对路径。
input_file <- {json.dumps(filename)}
python <- "python"
input_file <- normalizePath(input_file, winslash="/", mustWork=TRUE)
Sys.setenv(K_ANALYSIS_INPUT=input_file, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
code <- r"{delimiter}({bridge}){delimiter}"
script <- tempfile(fileext=".py")
writeLines(enc2utf8(code), script, useBytes=TRUE)
status <- system2(python, shQuote(script))
unlink(script)
if (status != 0) stop("计算失败，请检查上方的库、输入路径与参数。")
# 读取刚刚计算的各张表，保留原始中文列名。
folder <- file.path(dirname(input_file), "python_results")
titles <- read.csv(file.path(folder,"tables.csv"), fileEncoding="UTF-8-BOM")[[1]]
tables <- lapply(seq_along(titles), function(i)
  read.csv(file.path(folder,sprintf("table_%02d.csv",i)), check.names=FALSE, fileEncoding="UTF-8-BOM"))
names(tables) <- titles
print(lapply(tables, head))
"""
    return python, r
