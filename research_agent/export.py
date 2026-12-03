import base64
from datetime import date, datetime, timezone
import hashlib
import html
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import uuid
import zipfile

import numpy as np
import pandas as pd

from .charts import create_charts
from .models import AnalysisPlan

ANALYSIS_SOURCE_MODULES = (
    "analysis", "models", "catalog", "analysis_options", "analysis_types", "data",
    "survey", "variable_info", "suite", "advanced", "charts", "visuals", "export",
    "special_catalog", "special_options", "special_runtime", "special_evidence", "special_models",
    "special_design", "special_quality", "result_figures",
)

ROOT = Path(__file__).resolve().parents[1]


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (datetime, date, pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def dump_json(path, payload):
    path.write_text(json.dumps(clean_json(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def snapshot_payload(df):
    # Python JSON uses round-trip float representations, unlike pandas' limited JSON precision.
    payload = {"columns": list(df.columns), "dtypes": {c: str(df[c].dtype) for c in df},
               "data": df.to_numpy(dtype=object).tolist()}
    categories = {
        c: {"values": df[c].cat.categories.tolist(), "ordered": df[c].cat.ordered}
        for c in df if isinstance(df[c].dtype, pd.CategoricalDtype)
    }
    if categories:
        payload["categories"] = categories
    return payload


def save_snapshot(df, path):
    dump_json(path, snapshot_payload(df))


def frame_from_snapshot(obj):
    names, records = obj["columns"], obj["data"]
    if any(len(row) != len(names) for row in records):
        raise ValueError("数据快照的字段与记录宽度不一致。")
    columns = zip(*records) if records else ((),) * len(names)
    categorical = obj.get("categories", {})
    restored = {}
    for name, values in zip(names, columns, strict=True):
        dtype = obj["dtypes"].get(name)
        if name in categorical:
            spec = categorical[name]
            dtype = pd.CategoricalDtype(categories=spec["values"], ordered=spec["ordered"])
        # Build each series directly. Inferring floats first rounds integer IDs in nullable columns.
        restored[name] = pd.Series(values, dtype=dtype)
    return pd.DataFrame(restored, index=pd.RangeIndex(len(records)))


def load_snapshot(path):
    return frame_from_snapshot(json.loads(Path(path).read_text(encoding="utf-8")))

def fmt(value):
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return "未估计"
    return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)


def interpretation(result, plan):
    text = [f"采用{result.method}。输入 {result.n_input} 行，使用 {result.n_used} 行，排除 {result.n_dropped} 行。"]
    p = result.metrics.get("p")
    if p is not None and np.isfinite(p):
        if p < plan.alpha:
            text.append(f"在本次预设 α={plan.alpha:g} 下，总体/主检验 p={p:.6g}，提示数据与相应零假设不一致。")
        else:
            text.append(f"主检验 p={p:.6g}，在 α={plan.alpha:g} 下证据不足以拒绝相应零假设；这不等于证明没有差异或关联。")
    if "均值差" in result.metrics and "差值CI下限" in result.metrics:
        text.append(f"均值差为 {fmt(result.metrics['均值差'])}，{(1-plan.alpha)*100:g}% CI [{fmt(result.metrics.get('差值CI下限'))}, {fmt(result.metrics.get('差值CI上限'))}]。方向见分析记录。")
    if "相关系数" in result.metrics:
        text.append(f"相关系数为 {fmt(result.metrics['相关系数'])}，{(1-plan.alpha)*100:g}% CI [{fmt(result.metrics.get('CI下限'))}, {fmt(result.metrics.get('CI上限'))}]。")
    if "R²" in result.metrics and "调整R²" in result.metrics:
        text.append(f"模型 R²={fmt(result.metrics['R²'])}，调整 R²={fmt(result.metrics['调整R²'])}；各系数及 HC3 区间见结果表。")
    text.append("请结合效应量、置信区间、研究设计和实际意义判断结果。")
    return text


def spreadsheet_safe(df):
    def escape(v):
        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + v
        return v
    safe = df.map(escape)
    safe.columns = [escape(str(c)) for c in df.columns]
    return safe


def _markdown_table(table):
    def cell(x):
        return fmt(x).replace("|", "\\|").replace("\n", " ")
    rows = ["| " + " | ".join(map(cell, table.columns)) + " |",
            "| " + " | ".join(["---"]*len(table.columns)) + " |"]
    rows.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False, name=None))
    return "\n".join(rows)


def render_conclusion_review(report, title="模型解读"):
    e = html.escape
    heading = f"<h2>{e(title)} · {e(report['model'])}</h2>"
    if "error" in report:
        return f"{heading}<p>本机结果已保存。模型解读未完成。{e(report['error'])}</p>"
    evidence = {fact["id"]: fact["text"] for fact in report["context"]["evidence"]}
    review = report["review"]
    parts = [heading]
    for check in review["checks"]:
        parts.append(f"<p><b>建议表述</b> {e(check['conclusion']).replace(chr(10), '<br>')}")
        if limitation := check.get("limitation"):
            parts.append(f"<br><b>适用范围</b> {e(limitation).replace(chr(10), '<br>')}")
        parts.append("</p><h4>统计依据</h4><ul>")
        parts.extend(f"<li>{e(evidence[key])}</li>" for key in dict.fromkeys(check["evidence_ids"]))
        parts.append("</ul>")
    if suggestions := review.get("follow_up"):
        parts.append("<h4>待核对</h4><ul>")
        parts.extend(f"<li>{e(item)}</li>" for item in suggestions)
        parts.append("</ul>")
    return "".join(parts)


def build_report(directory, result, plan, source_name, pngs, model_review=None):
    from .analysis_options import option_captions

    report_title = "科研数据分析报告"
    summaries = interpretation(result, plan)
    notes = [f"研究说明：{plan.research_notes}"] if plan.research_notes else []
    settings = option_captions(plan)
    if settings:
        notes.append("高级参数 · " + "；".join(settings))
    md = [f"# {report_title}", "", f"数据来源：{source_name}", f"研究问题：{plan.question}",
          *notes, f"设计：{plan.design}；单位：{plan.unit}；α={plan.alpha:g}；随机种子={plan.seed}",
          "", "## 方法与结果", *summaries, "", "## 数值结果"]
    e = html.escape
    body = [f"<h1>{report_title}</h1>", f"<p>数据来源：{e(source_name)}</p>",
            f"<p>研究问题：{e(plan.question)}</p>", *[f"<p>{e(note)}</p>" for note in notes],
            f"<p>设计：{e(plan.design)} · 单位：{e(plan.unit)} · α={plan.alpha:g} · 随机种子={plan.seed}</p>",
            "<h2>方法与结果</h2>", *[f"<p>{e(s)}</p>" for s in summaries]]
    if result.metrics:
        metrics = pd.DataFrame([{"指标": k, "数值": fmt(v)} for k, v in result.metrics.items()])
        md.append(_markdown_table(metrics))
        body.append(metrics.to_html(index=False, escape=True))
    for name, table in result.tables.items():
        md.extend(["", f"## {name}", _markdown_table(table)])
        body.extend([f"<h2>{e(name)}</h2>", table.to_html(index=False, escape=True, float_format=lambda x: fmt(x))])
    for heading, items in [("诊断", [f"{k}：{fmt(v)}" for k, v in result.diagnostics.items()]),
                           ("限制与需核实事项", result.warnings), ("处理步骤与分析记录", result.notes)]:
        md.extend(["", f"## {heading}", *[f"- {item}" for item in items]])
        body.extend([f"<h2>{e(heading)}</h2><ul>", *[f"<li>{e(item)}</li>" for item in items], "</ul>"])
    for path in pngs:
        rel = path.relative_to(directory).as_posix()
        md.extend(["", f"![{path.stem}]({rel})"])
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        body.append(f'<figure><img alt="{e(path.stem)}" src="data:image/png;base64,{encoded}"></figure>')
    body.append("<p>数值由本机 Python 分析函数计算。</p>")
    if model_review:
        summary = render_conclusion_review(model_review)
        body.append(summary)
        md.extend(["", summary])
    style = "body{font:16px/1.7 'Microsoft YaHei',sans-serif;max-width:1050px;margin:48px auto;padding:0 24px;color:#172b43}h1,h2{color:#156b60}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow:auto}td,th{padding:8px;border-bottom:1px solid #dce4eb;text-align:left}img{max-width:100%}figure{margin:30px 0}@media print{body{margin:0}figure,table{break-inside:avoid}}"
    (directory/"report.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{report_title}</title><style>{style}</style><body>{"".join(body)}</body></html>', encoding="utf-8")
    (directory/"report.md").write_text("\n\n".join(md), encoding="utf-8")


REPRODUCE = '''"""Run: python reproduce.py. Does not call any model API."""
from pathlib import Path
import json
from research_agent.models import AnalysisPlan
from research_agent.analysis import run_analysis
from research_agent.export import load_snapshot, dump_json, result_payload
from research_agent.charts import create_charts
from research_agent.study_report import duplicate_sensitivity

root = Path(__file__).resolve().parent
plan = AnalysisPlan.model_validate_json((root / "plan.json").read_text(encoding="utf-8"))
data = load_snapshot(root / "input_snapshot.json")
result = run_analysis(data, plan)
provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
duplicate_sensitivity(data, plan, result, provenance.get("duplicate_row_positions", []))
directory = root / "reproduced"
directory.mkdir(exist_ok=True)
dump_json(directory / "results.json", result_payload(result))
create_charts(data, plan, result, directory / "charts")
print("Reproduced results saved to:", directory)
'''


def result_payload(result):
    return {"method": result.method, "n_input": result.n_input, "n_used": result.n_used,
            "n_dropped": result.n_dropped, "metrics": result.metrics, "diagnostics": result.diagnostics,
            "warnings": result.warnings, "notes": result.notes,
            "tables": {k: v.to_dict(orient="records") for k, v in result.tables.items()}}


def save_run(df, plan: AnalysisPlan, result, source_name, output_root=None, provenance=None,
             raw_df=None, codebook=None, cleaning_actions=None, *, study_frame=None):
    output_root = Path(output_root or os.getenv("RESEARCH_AGENT_OUTPUT_DIR", ROOT/"outputs"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = output_root/run_id
    directory.mkdir(parents=True, exist_ok=False)
    try:
        dump_json(directory/"plan.json", plan.model_dump())
        dump_json(directory/"results.json", result_payload(result))
        dump_json(directory/"provenance.json", provenance or {"planner": "manual"})
        save_snapshot(df, directory/"input_snapshot.json")
        if raw_df is not None:
            save_snapshot(raw_df, directory/"original_snapshot.json")
        dump_json(directory/"variable_dictionary.json", codebook or {})
        dump_json(directory/"cleaning_log.json", {"policy": "complete_case", "required_fields_only": True,
            "rows_input": result.n_input, "rows_used": result.n_used, "rows_dropped": result.n_dropped,
            "outlier_deletion": False, "duplicate_deletion": any(a.get("action") == "deduplicate" for a in (cleaning_actions or [])),
            "preprocessing_actions": cleaning_actions or [], "notes": result.notes})
        charts = create_charts(df, plan, result, directory/"charts")
        pngs = [p for p in charts if p.suffix == ".png"]
        if study_frame is not None:
            from .study_report import write_study_report
            write_study_report(directory, [(df, plan, result, ((provenance or {}).get("steps") or [{}])[0].get("source", "本机分析"))],
                               provenance or {}, study_frame, codebook or {}, cleaning_actions,
                               source_name, {1: pngs}, (provenance or {}).get("final_model_review"))
        else:
            build_report(directory, result, plan, source_name, pngs, (provenance or {}).get("final_model_review"))
        with pd.ExcelWriter(directory/"results.xlsx", engine="openpyxl") as writer:
            for i, (name, table) in enumerate(result.tables.items()):
                spreadsheet_safe(table).to_excel(writer, sheet_name=name[:31], index=False)
                spreadsheet_safe(table).to_csv(directory/f"table_{i+1}.csv", index=False, encoding="utf-8-sig")
            spreadsheet_safe(pd.DataFrame([{"指标": k, "数值": fmt(v)} for k, v in result.metrics.items()])).to_excel(writer, sheet_name="检验结果", index=False)
        source_dir = directory/"research_agent"
        source_dir.mkdir()
        report_modules = ("__init__", "preprocessing", "transformations", "processing_code", "manual_parameters", "study_report")
        for module in (*ANALYSIS_SOURCE_MODULES, *report_modules):
            name = f"{module}.py"
            shutil.copy2(ROOT/"research_agent"/name, source_dir/name)
        (directory/"reproduce.py").write_text(REPRODUCE, encoding="utf-8")
        packages = ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "seaborn", "openpyxl", "pydantic", "scikit-learn", "wordcloud", "xgboost", "lightgbm", "catboost"]
        versions = {name: version(name) for name in packages}
        (directory/"requirements.txt").write_text("\n".join(f"{k}=={v}" for k, v in versions.items())+"\n", encoding="utf-8")
        (directory/"README.txt").write_text("本包包含原始表格的完整本地快照，请按数据权限保管。\n复现：安装 Python 3.11+，执行 python -m pip install -r requirements.txt，再执行 python reproduce.py。\nreport.html 可独立打开、打印为 PDF；SVG 图表可编辑。结果表中以公式符号开头的文本已加前置单引号。\n时间戳为 UTC。所有缺失/非有限值在快照中以 null 表示，计算中均按缺失处理。\n", encoding="utf-8")
        files = sorted(p for p in directory.rglob("*") if p.is_file())
        hashes = {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        dump_json(directory/"manifest.json", {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_name": source_name, "python": platform.python_version(), "platform": platform.platform(),
            "seed": plan.seed, "software": versions, "files_sha256": hashes})
        archive = directory/"analysis_bundle.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path != archive:
                    z.write(path, path.relative_to(directory).as_posix())
        return directory
    except Exception:
        # A failed export never appears as a completed run in the history panel.
        (directory/"FAILED.txt").write_text("导出未完成。可重新运行分析。", encoding="utf-8")
        raise


def save_study(completed, source_name, output_root, provenance, raw_df, codebook, cleaning_actions, *, analysis_frame=None):
    """Publish one report and one history entry for an ordered set of analyses."""
    from .study_report import duplicate_sensitivity, write_study_report
    frame = completed[0][0] if analysis_frame is None else analysis_frame
    dropped = np.flatnonzero(frame.duplicated()).tolist()
    provenance = {**provenance, "duplicate_row_positions": dropped}
    for data, plan, result, _ in completed:
        duplicate_sensitivity(data, plan, result, dropped)
    if len(completed) == 1:
        data, plan, result, _ = completed[0]
        return save_run(data, plan, result, source_name, output_root, provenance,
                        raw_df, codebook, cleaning_actions, study_frame=frame)

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = Path(output_root) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    steps, charts = [], {}
    try:
        for index, (data, plan, result, source) in enumerate(completed, 1):
            step = save_run(data, plan, result, source_name, directory / "steps",
                            {"step": index, "source": source, "duplicate_row_positions": dropped},
                            None, codebook, cleaning_actions)
            steps.append({"method": result.method, "n_used": result.n_used, "source": source,
                          "path": step.relative_to(directory).as_posix()})
            charts[index] = sorted((step / "charts").glob("*.png"))
        save_snapshot(raw_df, directory/"original_snapshot.json")
        dump_json(directory/"plan.json", {"question": completed[0][1].question,
                                           "steps": [plan.model_dump() for _, plan, _, _ in completed]})
        dump_json(directory/"results.json",
                  {"method": "多步骤数据分析", "n_input": completed[0][2].n_input, "steps": steps})
        dump_json(directory/"provenance.json", provenance)
        write_study_report(directory, completed, provenance, frame, codebook, cleaning_actions, source_name, charts,
                           provenance.get("final_model_review"))
        shutil.copy2(directory / steps[0]["path"] / "requirements.txt", directory/"requirements.txt")
        (directory/"reproduce.py").write_text(
            "import json, subprocess, sys\nfrom pathlib import Path\n"
            "root = Path(__file__).resolve().parent\n"
            "for step in json.loads((root / 'results.json').read_text(encoding='utf-8'))['steps']:\n"
            "    folder = root / step['path']\n"
            "    subprocess.run([sys.executable, str(folder / 'reproduce.py')], cwd=folder, check=True)\n",
            encoding="utf-8")
        (directory/"README.txt").write_text(
            "打开 report.md 或 report.html 查看完整报告。steps 内含各项结果表和单步复现文件。\n"
            "安装 requirements.txt 后执行 python reproduce.py 可复现整套分析。\n", encoding="utf-8")
        files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "analysis_bundle.zip")
        hashes = {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        dump_json(directory/"manifest.json", {"run_id": run_id, "created_utc": now.isoformat(),
            "source_name": source_name, "seed": completed[0][1].seed, "files_sha256": hashes})
        with zipfile.ZipFile(directory/"analysis_bundle.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in [*files, directory/"manifest.json"]:
                bundle.write(path, path.relative_to(directory).as_posix())
        return directory
    except Exception:
        (directory/"FAILED.txt").write_text("导出未完成。可重新运行分析。", encoding="utf-8")
        raise


def list_runs(output_root=None, limit=30):
    output_root = Path(output_root or os.getenv("RESEARCH_AGENT_OUTPUT_DIR", ROOT/"outputs"))
    runs = []
    if output_root.exists():
        for path in sorted(output_root.glob("*/manifest.json"), reverse=True):
            if (path.parent/"analysis_bundle.zip").exists() and not (path.parent/"FAILED.txt").exists():
                try:
                    runs.append({"path": path.parent, **json.loads(path.read_text(encoding="utf-8"))})
                except (OSError, json.JSONDecodeError):
                    continue
    return runs[:limit]
