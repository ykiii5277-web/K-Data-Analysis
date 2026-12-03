from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
import numpy as np
import scipy.stats as stats
import seaborn as sns


def setup_style(plan):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"] if f in fonts), "DejaVu Sans")
    sns.set_theme(style="ticks", context="paper", font=chosen, font_scale=1.15)
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42,
                        "axes.spines.top": plan.chart_style == "paper", "axes.spines.right": plan.chart_style == "paper",
                        "axes.grid": plan.chart_style in {"grid", "paper"}, "axes.axisbelow": True,
                        "axes.grid.axis": "both" if plan.chart_style == "grid" else "y",
                        "grid.alpha": .26, "grid.linewidth": .6, "figure.dpi": 120,
                        "lines.linewidth": 1.1 if plan.chart_style == "paper" else 1.5})
    if plan.chart_color:
        sns.set_palette(sns.light_palette(plan.chart_color, n_colors=10, reverse=True))


def chart_colormap(plan, default, *, diverging=False):
    if not plan.chart_color:
        return default
    if not diverging:
        return sns.light_palette(plan.chart_color, as_cmap=True)
    red, green, blue = to_rgb(plan.chart_color)
    opposite = (1 - red, 1 - green, 1 - blue)
    return matplotlib.colors.LinearSegmentedColormap.from_list(
        "analysis_diverging", [opposite, "#f5f5f5", plan.chart_color])


def create_charts(df, plan, result, directory: Path, *, formats=("png", "svg", "pdf")):
    with plt.rc_context():
        setup_style(plan)
        from .result_figures import result_figures
        paths = render_charts(df, plan, result, directory, formats)
        for name, fig in result_figures(plan, result):
            try:
                fig.tight_layout()
                for ext in formats:
                    path = directory / f"{name}.{ext}"
                    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
                    paths.append(path)
            finally:
                plt.close(fig)
        return paths


def render_charts(df, plan, result, directory, formats):
    color = plan.chart_color
    from .suite import SUITE
    if plan.kind in SUITE or (plan.kind=="descriptive" and plan.variables):
        from .visuals import suite_charts
        return suite_charts(df, plan, result, directory, formats)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    rng = np.random.default_rng(plan.seed)

    def save(fig, name):
        fig.tight_layout(pad=1.5)
        for ext in formats:
            path = directory / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
            paths.append(path)
        plt.close(fig)

    from .special_catalog import SPECIAL
    if plan.kind in SPECIAL:
        from .special_runtime import specialist_chart
        figure = specialist_chart(plan,result)
        if figure is not None:
            save(figure,plan.kind)
        return paths

    d = result.plot_data
    label = f"{plan.outcome} ({plan.unit})" if plan.unit and plan.unit != "未提供" else plan.outcome
    from .advanced import EXTENDED
    if plan.kind in EXTENDED:
        if plan.kind == "frequency":
            for i, (name, table) in enumerate(result.tables.items(), 1):
                shown = table.head(25).iloc[::-1]
                fig, ax = plt.subplots(figsize=(7, max(3.3, len(shown)*.35)))
                bars = ax.barh(range(len(shown)), shown["频数"], color=color or "#a18b69")
                ax.set_yticks(range(len(shown)), shown["取值"])
                ax.bar_label(bars, padding=3)
                suffix = f"（显示前 25 / {len(table)} 类）" if len(table) > 25 else ""
                ax.set(xlabel="记录数", title=f"{name.removeprefix('频数_')} · 频数分布{suffix}")
                ax.margins(x=.13)
                save(fig, f"frequency_{i:03}")
            return paths
        fig, ax = plt.subplots(figsize=(7, 4.8))
        if plan.kind in {"pca", "factor_analysis"}:
            table = result.tables["载荷矩阵"].set_index("变量")
            sns.heatmap(table, annot=True, fmt=".2f", cmap=chart_colormap(plan, "BrBG", diverging=True), center=0, ax=ax)
            ax.set_title(result.method)
        elif plan.kind == "crosstab":
            table = result.tables["交叉计数"].set_index(plan.group)
            sns.heatmap(table, annot=True, fmt="g", cmap=chart_colormap(plan, "YlOrBr"), ax=ax)
            ax.set_title("交叉频数")
        elif plan.kind == "logistic":
            table = result.tables["Logistic系数"].iloc[1:]
            y = np.arange(len(table))
            ax.errorbar(table["OR"], y, xerr=[table["OR"]-table["OR_CI下限"], table["OR_CI上限"]-table["OR"]], fmt="o", color=color or "#8a704e")
            ax.set_yticks(y, table["变量"])
            ax.axvline(1, color="#aaa")
            ax.set(xscale="log", xlabel="OR 与置信区间", title="Logistic 效应")
        elif plan.kind == "reliability":
            table = result.tables["题项分析"]
            ax.barh(table["题项"], table["校正题总相关"], color=color or "#a18b69")
            ax.set(xlabel="校正题总相关", title="量表题项诊断")
        elif plan.group:
            groups = list(d.groupby(plan.group, observed=True))
            ax.boxplot([group[plan.outcome] for _, group in groups], tick_labels=[str(key) for key, _ in groups])
            ax.set(xlabel=plan.group, ylabel=label, title=f"{plan.outcome} · 各组位置与离散程度")
        else:
            ax.hist(d[plan.outcome], bins="auto", color=color or "#b5a184", edgecolor="white")
            ax.set(xlabel=label, ylabel="记录数", title=f"有效记录分布 · n = {len(d):,}")
        save(fig, "analysis_overview")
        if plan.kind == "normality" and len(d) >= 3 and d[plan.outcome].nunique() > 1:
            fig, ax = plt.subplots(figsize=(5.8, 4.8))
            stats.probplot(d[plan.outcome].to_numpy(float), plot=ax)
            if color:
                ax.lines[0].set_color(color)
            ax.set(title=f"{label} · 正态 Q–Q 图 · n = {len(d):,}",
                   xlabel="正态理论分位数", ylabel="观测值")
            save(fig, "qq_plot")
        return paths
    if "回归系数" in result.tables:
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
        ax.scatter(d["拟合值"], d["残差"], color=color or "#177e89", alpha=.6, s=18)
        ax.axhline(0, color="#768396", linewidth=1)
        ax.set(xlabel="拟合值", ylabel="残差", title="残差与拟合值")
        save(fig, "residuals")
        fig, ax = plt.subplots(figsize=(5.2, 4.8))
        stats.probplot(d["残差"], dist="norm", plot=ax)
        if color:
            ax.lines[0].set_color(color)
        ax.set(title="残差正态 Q-Q 图", xlabel="理论分位数", ylabel="观测分位数")
        save(fig, "qq_plot")
        coefficients = result.tables["回归系数"].iloc[1:].dropna(subset=["CI下限", "CI上限"])
        if 0 < len(coefficients) <= 20:
            fig, ax = plt.subplots(figsize=(7, max(3.5, len(coefficients)*.4)))
            y = np.arange(len(coefficients))
            coef = coefficients["系数"].to_numpy()
            lo, hi = coefficients["CI下限"].to_numpy(), coefficients["CI上限"].to_numpy()
            ax.errorbar(coef, y, xerr=[coef-lo, hi-coef], fmt="o", color=color or "#156b60", capsize=3)
            ax.set_yticks(y, coefficients["变量"])
            ax.axvline(0, color="#9aa6b5", linewidth=1)
            ax.set(xlabel=f"回归系数及 {(1-plan.alpha)*100:g}% CI", title="模型效应估计")
            save(fig, "coefficients")
    elif plan.kind == "correlation":
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.scatter(d[plan.predictors[0]], d[plan.outcome], color=color or "#177e89", alpha=.65, s=24)
        ax.set(xlabel=plan.predictors[0], ylabel=label, title=f"{plan.correlation_method.title()} 相关 · n = {result.n_used}")
        save(fig, "scatter")
    else:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        if plan.group:
            # Use the already selected analysis population, including complete pairs.
            groups = list(d.groupby(plan.group, sort=True, observed=True))
            arrays = [v[plan.outcome].to_numpy() for _, v in groups]
            ax.boxplot(arrays, tick_labels=[str(k) for k, _ in groups], patch_artist=True,
                       showfliers=False, boxprops={"facecolor": "#d5ebe8" if not color else (*to_rgb(color), .25), "edgecolor": color or "#156b60"},
                       medianprops={"color": color or "#174f51"})
            for i, arr in enumerate(arrays):
                values = arr if len(arr) <= 1000 else rng.choice(arr, 1000, replace=False)
                ax.scatter(rng.normal(i+1, .055, len(values)), values, s=12, alpha=.4, color=color or "#177e89")
            if any(len(a) > 1000 for a in arrays):
                ax.text(0, 1.02, "散点每组最多展示随机 1,000 条；箱线使用全部有效数据", transform=ax.transAxes, fontsize=8)
            ax.set(xlabel=plan.group, ylabel=label, title="原始观测的组间分布")
            if len(groups) > 5:
                ax.tick_params(axis="x", labelrotation=35)
        else:
            ax.hist(d[plan.outcome], bins="auto", color=color or "#66a7a0", edgecolor="white")
            ax.set(xlabel=label, ylabel="记录数", title="指标分布")
        save(fig, "distribution")
        summary = result.tables["描述统计"]
        if "均值CI下限" in summary:
            fig, ax = plt.subplots(figsize=(6.4, 4.5))
            means = summary["均值"].to_numpy()
            ax.errorbar(np.arange(len(summary)), means,
                yerr=[means-summary["均值CI下限"], summary["均值CI上限"]-means],
                fmt="o", color=color or "#156b60", capsize=5)
            ax.set_xticks(np.arange(len(summary)), summary["分组"])
            ax.set(ylabel=label, title=f"原始均值及 {(1-plan.alpha)*100:g}% t 置信区间")
            save(fig, "mean_ci")
    return paths
