"""Visual comparisons drawn from the tables of the completed calculation."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def available_details(plan, result):
    choices = {}
    for i, (name, table) in enumerate(result.tables.items(), 1):
        if name.startswith("频数_") and "频数" in table and len(table) >= 3:
            choices[f"coverage_{i}"] = f"{name[3:]} · 高频类别累计覆盖的记录比例"
    if "测试混淆矩阵" in result.tables:
        choices["class_recall"] = "各真实类别的识别率（测试集召回率）"
    elif "测试集预测" in result.tables:
        choices["test_error"] = "留出测试集的预测误差与实际值"
    if plan.group and plan.outcome in result.plot_data and plan.group in result.plot_data:
        y = result.plot_data[plan.outcome]
        if y.dtype.kind in "iuf" and 2 <= result.plot_data[plan.group].nunique() <= 12:
            choices["group_ecdf"] = f"{plan.outcome} · 按{plan.group}比较完整的经验累积分布"
    return choices


def selected_details(plan, result):
    color = plan.chart_color or "#547b86"
    choices = available_details(plan, result)
    for key in dict.fromkeys(plan.detail_figures):
        if key not in choices:
            continue
        fig, ax = plt.subplots()
        if key.startswith("coverage_"):
            table = list(result.tables.values())[int(key.split("_")[1])-1]
            counts = table["频数"].sort_values(ascending=False)
            ax.step(np.arange(1, len(counts)+1), counts.cumsum()/counts.sum()*100, where="mid", color=color)
            ax.set(xlabel="按频数从高到低纳入的类别数", ylabel="占表内记录（%）", ylim=(0, 103))
        elif key == "class_recall":
            matrix = result.tables["测试混淆矩阵"].iloc[:,1:]
            total = matrix.sum(axis=1).to_numpy()
            ax.barh(matrix.columns.astype(str), np.diag(matrix)/np.where(total>0,total,np.nan)*100, color=color)
            ax.set(xlabel="本类别正确识别比例（%）", xlim=(0,100))
        elif key == "test_error":
            data = result.tables["测试集预测"]
            ax.scatter(data["实际"], data["预测"]-data["实际"], color=color, alpha=.65)
            ax.axhline(0, color="gray", ls="--")
            ax.set(xlabel="实际值", ylabel="预测值减去实际值")
        else:
            for label, group in result.plot_data.groupby(plan.group, observed=True):
                values = group[plan.outcome].dropna().sort_values()
                if len(values):
                    ax.step(values, np.arange(1,len(values)+1)/len(values), where="post", label=str(label))
            ax.legend(title=plan.group)
            ax.set(xlabel=plan.outcome, ylabel="组内累计比例")
        ax.set_title(choices[key])
        yield key, fig


def result_figures(plan, result):
    yield from selected_details(plan, result)
    tables = result.tables
    color = plan.chart_color or "#547b86"
    if "行百分比" in tables:
        composition = tables["行百分比"].set_index(plan.group)
        ax = composition.plot.barh(stacked=True, colormap="tab20", figsize=(8, max(4, len(composition)*.32)))
        ax.legend(title=plan.outcome, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.set(xlabel="占组内有效记录（%）", title="各组的类别构成", xlim=(0, 100))
        yield "composition", ax.figure
    if "簇中心（原量纲）" in tables:
        centers = tables["簇中心（原量纲）"].set_index("簇")
        scale = result.plot_data[centers.columns].std().replace(0, np.nan)
        relative = (centers - result.plot_data[centers.columns].mean()) / scale
        fig, ax = plt.subplots(figsize=(max(7, len(centers.columns)*.55), max(3.5, len(centers)*.3)))
        sns.heatmap(relative, center=0, cmap="BrBG", ax=ax, cbar_kws={"label":"距总体均值的标准差数"})
        ax.set_title("群体画像 · 各指标相对样本总体的位置")
        yield "cluster_profiles", fig
    if "多选响应" in tables:
        table = tables["多选响应"].sort_values("个案百分比")
        fig, ax = plt.subplots(figsize=(8, max(4, len(table)*.36)))
        ax.barh(table["选项"], table["个案百分比"], color=color)
        ax.set(xlabel="占有效作答者（%）", title="各选项的覆盖率（每人可多选）", xlim=(0,100))
        yield "response_share", fig
    if "独立测试集基线对照" in tables:
        scores = tables["独立测试集基线对照"]
        fig, ax = plt.subplots()
        metric = scores.columns[1]
        ax.scatter(scores[metric], scores["方法"], s=70, color=color)
        ax.set(xlabel=metric, title="相同测试样本上的基线与所选模型")
        yield "baseline", fig
    if "测试混淆矩阵" in tables:
        matrix = tables["测试混淆矩阵"].iloc[:, 1:].copy()
        matrix.index = matrix.columns
        fig, ax = plt.subplots(figsize=(max(6, len(matrix)*.4), max(4, len(matrix)*.4)))
        sns.heatmap(matrix, annot=len(matrix) <= 15, fmt="d", cmap=sns.light_palette(color, as_cmap=True), ax=ax)
        ax.set(title="留出测试集 · 分类错误集中在哪里", xlabel="预测类别", ylabel="实际类别")
        yield "confusion", fig
    elif "测试集预测" in tables:
        predictions = tables["测试集预测"]
        actual, predicted = predictions["实际"], predictions["预测"]
        bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
        fig, ax = plt.subplots()
        ax.scatter(actual, predicted, color=color, alpha=.6)
        ax.plot(bounds, bounds, "--", color="gray")
        ax.set(xlabel="实际值", ylabel="预测值", title=f"{plan.outcome} · 留出集预测与实际值")
        yield "prediction", fig
    if "解释方差" in tables:
        data = tables["解释方差"]
        fig, ax = plt.subplots()
        ax.bar(data["成分"], data["方差比例"]*100, label="单项贡献", color=color)
        ax.plot(data["成分"], data["累计比例"]*100, "o-", label="累计贡献", color="#555555")
        ax.set(xlabel="主成分", ylabel="解释方差（%）", title="保留的成分解释了多少变异")
        ax.legend()
        yield "variance", fig
    if "系数与区间" in tables:
        data = tables["系数与区间"].dropna(subset=["系数", "CI下限", "CI上限"])
        for start in range(0, len(data), 24):
            block = data.iloc[start:start+24]
            fig, ax = plt.subplots(figsize=(7, max(3.8, len(block)*.36)))
            pos = np.arange(len(block))
            ax.hlines(pos, block["CI下限"], block["CI上限"], color=color)
            ax.scatter(block["系数"], pos, color=color)
            ax.axvline(0, ls="--", color="gray")
            ax.set(yticks=pos, yticklabels=block["变量"], xlabel="系数（模型尺度）",
                   title=f"估计值与 {(1-plan.alpha)*100:g}% 置信区间")
            yield f"estimates_{start+1}", fig
    if "季节分解" in tables:
        data = tables["季节分解"]
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 7))
        for axis, key in zip(axes, ("观测", "趋势", "季节", "残差")):
            axis.plot(data["序号"], data[key], color=color)
            axis.set_ylabel(key)
        axes[-1].set_xlabel("观测顺序")
        fig.suptitle(f"{plan.outcome} · 时间序列分解")
        yield "decomposition", fig
    if "净值与回撤" in tables:
        series = tables["净值与回撤"]["回撤"] * 100
        fig, ax = plt.subplots()
        ax.fill_between(range(1, len(series)+1), series, 0, color=color, alpha=.65)
        ax.set(xlabel="观测周期", ylabel="距历史高点（%）", title="回撤的深度与持续时间")
        yield "drawdown", fig
    if plan.kind in {"descriptive", "classified_summary"} and plan.variables:
        data = result.plot_data
        for i, name in enumerate(plan.variables, 1):
            fig, ax = plt.subplots()
            if plan.group:
                groups = list(data.groupby(plan.group, observed=True))
                ax.boxplot([group[name].dropna() for _, group in groups], tick_labels=[str(key) for key, _ in groups])
                ax.tick_params(axis="x", labelrotation=35)
                ax.set(xlabel=plan.group, ylabel=name, title=f"{name} · 各组分布")
            else:
                ax.hist(data[name].dropna(), bins="auto", color=color, edgecolor="white")
                ax.set(xlabel=name, ylabel="记录数", title=f"{name} · 有效记录分布")
            yield f"distribution_{i:03}", fig
