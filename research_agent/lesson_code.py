"""Export a portable example with the exact statistics source, input and parameters."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .catalog import METHODS, method_path
from .export import ANALYSIS_SOURCE_MODULES, dump_json, save_snapshot
from .variable_info import dictionary_frame


def lesson_scripts(lesson, plan, fields, settings):
    summary = "\n".join(f"# {line}" for text in (method_path(plan.kind), lesson.scenario, lesson.observation,
                                                 *fields, *settings, lesson.reading) for line in text.splitlines())
    from .analysis_code import step_execution_code
    return step_execution_code(plan, "case_input.json", summary + "\n")


def lesson_source_location(kind):
    from .advanced import EXTENDED
    from .suite import SUITE
    from .special_catalog import SPECIAL
    if kind in SPECIAL:
        return "special_runtime.py", "run_special"

    if kind.startswith("viz_"):
        return "visuals.py", "suite_charts"
    if kind in EXTENDED:
        return "advanced.py", "run_extended"
    if kind not in SUITE:
        return "analysis.py", "run_analysis"
    if kind in {"kmeans", "hierarchical", "dbscan"}:
        return "suite.py", "clustering"
    if kind in {"kaplan_meier", "cox"}:
        return "suite.py", "survival"
    if kind in {"ridge", "lasso", "pls", "curve", "quantile", "robust", "heteroscedasticity", "iv2sls", "multinomial",
                "ordinal", "probit", "poisson", "negative_binomial", "mediation", "moderation", "partial_corr",
                "two_way_anova", "three_way_anova", "ancova"}:
        return "suite.py", "ordinal_regression" if kind == "ordinal" else "regression"
    return "suite.py", {
        "机器学习": "run_suite" if kind == "apriori" else "machine_learning",
        "综合评价": "evaluation",
        "计量经济研究": "time_series" if kind in {
            "adf", "arima", "acf_pacf", "kpss", "ljung_box", "seasonal", "sarima", "granger", "cointegration"
        } else "run_suite",
    }.get(METHODS[kind].category, "run_suite")


def export_lesson_bundle(target, lesson, plan, data, sources):
    target = Path(target)
    with TemporaryDirectory(prefix=".method-lesson-", dir=target.parent) as temporary:
        folder = Path(temporary)
        save_snapshot(data, folder / "case_input.json")
        dump_json(folder / "plan.json", plan.model_dump())
        lesson.frame.to_csv(folder / "case_data.csv", index=False, encoding="utf-8-sig")
        dictionary_frame(lesson.frame, lesson.book).to_csv(folder / "variable_dictionary.csv", index=False,
                                                          encoding="utf-8-sig")
        implementation, entry = lesson_source_location(plan.kind)
        guide = (
            f"{lesson.title}\n{lesson.scenario}\n{lesson.observation}\n\n{lesson.reading}\n\n"
            "案例数据由程序模拟，每行含义以变量表为准。case_input.json 是本次运行使用的精确输入。\n"
            "输入文件为 case_input.json，也可修改脚本开头的路径指向同结构 CSV。按脚本开头的清单安装依赖。\n"
            "Python：在 PyCharm 或 VS Code 打开目录，运行 run_example.py。\n"
            "R：在 RStudio 使用此目录为工作目录，按脚本说明设置运行环境，然后运行 run_example.R。\n"
            f"计算源码随包提供。可从 method_core/{implementation} 的 {entry} 函数阅读，按方法标识 {plan.kind} 查找对应分支。\n"
            "可直接编辑脚本中的变量与参数，plan.json 保存导出时的配置。换数据时应重新确认列名、类型和统计前提。\n"
        )
        staged = folder / "example.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for name in ("case_input.json", "case_data.csv", "variable_dictionary.csv", "plan.json"):
                archive.write(folder / name, name)
            for name, source in zip(("run_example.py", "run_example.R"), sources):
                archive.writestr(name, source)
            archive.writestr("使用说明.txt", guide)
            archive.writestr("method_core/__init__.py", '"""可独立运行的统计计算源码。"""\n')
            package = Path(__file__).resolve().parent
            for module in ANALYSIS_SOURCE_MODULES:
                name = f"{module}.py"
                archive.write(package / name, f"method_core/{name}")
        staged.replace(target)
