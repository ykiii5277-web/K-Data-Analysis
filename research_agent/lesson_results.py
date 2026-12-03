"""Turn the values produced by a worked example into traceable explanations."""
from html import escape

import numpy as np
import pandas as pd

from .export import fmt


NULL_HYPOTHESES = {
    "crosstab": "两个类别字段独立", "medical_chi": "两个类别字段独立", "fisher": "两个类别字段独立",
    "correlation": "两变量的总体相关系数为零", "retest": "两次测量的总体相关系数为零",
    "partial_corr": "控制所选变量后相关系数为零",
    "anova": "各组总体均值相等", "independent_t": "两组总体均值差为零", "paired_t": "总体平均配对差为零",
    "nonparametric": "各组来自相同分布", "levene": "各组总体方差相等",
    "two_sample_ks": "两组来自相同分布", "permutation": "分组标签可交换且不存在组别效应",
    "one_sample": "总体均值等于设定参考值", "sign_test": "非零差值高于和低于参考值的概率相等",
    "one_wilcoxon": "与参考值的差值分布对称地集中在零附近", "wilcoxon": "配对差值分布对称地集中在零附近",
    "friedman": "同一对象的各条件没有系统性秩差异", "mcnemar": "两种方向的不一致发生率相等",
    "cochran_q": "同一对象在各条件的成功概率相同", "runs": "高低观测按随机次序出现",
    "heteroscedasticity": "模型残差方差恒定", "adf": "序列存在单位根",
    "kpss": "序列在所选水平或趋势规格下平稳", "cointegration": "两个序列不存在协整关系",
    "logistic": "所选解释变量整体没有改善模型",
    "qc_mood": "各组在合并中位数两侧的比例一致",
}


def number(value):
    if value is None or pd.isna(value) or not np.isfinite(value):
        return "未估计"
    absolute = abs(float(value))
    return f"{value:.3g}" if 0 < absolute < .01 else f"{value:,.4f}".rstrip("0").rstrip(".")


def percentage(value):
    return f"{value:.1%}"


def test_sentence(p, alpha, null):
    if p is None or not np.isfinite(p):
        return ""
    decision = "结果提供了反对这个假设的证据" if p < alpha else "结果不足以拒绝这个假设"
    return f"原假设为「{null}」。本次 p = {number(p)}，阈值 α = {number(alpha)}，{decision}。"


def metric_findings(plan, result):
    metrics = result.metrics
    kind = plan.kind
    findings = []
    if kind in NULL_HYPOTHESES:
        p = next((metrics[key] for key in ("p", "精确p", "LM p", "p（表格界限内）") if key in metrics), None)
        if kind == "kpss" and p in {.01, .1}:
            bound = "至少为 0.10" if p == .1 else "至多为 0.01"
            verdict = test_sentence(p, plan.alpha, NULL_HYPOTHESES[kind]) if .01 < plan.alpha < .1 else ""
            findings.append(f"KPSS 的 p 值{bound}，这是统计表的边界。{verdict.replace(f'本次 p = {number(p)}，', '')}")
        elif sentence := test_sentence(p, plan.alpha, NULL_HYPOTHESES[kind]):
            findings.append(sentence)
    if "均值差" in metrics:
        direction = next((note.split("。", 1)[0].replace("：", "为 ") for note in result.notes
                          if note.startswith(("差值方向：", "差值与 Hedges g 方向："))), "")
        findings.append(f"{direction + '。' if direction else ''}所得均值差为 {number(metrics['均值差'])}。")
        if "差值CI下限" in metrics:
            findings.append(f"均值差的 {(1-plan.alpha):.0%} 置信区间为 [{number(metrics['差值CI下限'])}, "
                            f"{number(metrics['差值CI上限'])}]。用这个区间判断差异可能达到的实际大小。")
        elif "一致性下限" in metrics:
            findings.append(f"单次配对差的估计一致性界限为 [{number(metrics['一致性下限'])}, {number(metrics['一致性上限'])}]。"
                            "换用另一台设备时，需将这段差值范围与可接受偏差比较。")
    if "参考值" in metrics:
        findings.append(f"本次以 {number(metrics['参考值'])} 为比较基准。"
                        + (f"样本均值为 {number(metrics['均值'])}。" if "均值" in metrics else
                           f"共有 {number(metrics.get('非零差数'))} 条非零差值参与方向判断。"))
    for key in ("相关系数", "偏相关"):
        if key in metrics:
            value = metrics[key]
            direction = "同向" if value > 0 else "反向" if value < 0 else "接近零"
            interval = (f"区间为 [{number(metrics['CI下限'])}, {number(metrics['CI上限'])}]。"
                        if "CI下限" in metrics and "CI上限" in metrics else "")
            findings.append(f"{plan.predictors[0]}与{plan.outcome}呈{direction}变化，{key}为 {number(value)}。{interval}")
    if "Cramér V" in metrics:
        findings.append(f"Cramér V = {number(metrics['Cramér V'])}，用来比较两个类别变量的关联强度。"
                        f"期望频数低于 5 的格子占 {percentage(metrics['期望频数<5比例'])}。")
    if "OR" in metrics:
        tab = result.tables["交叉计数"]
        names = tab.iloc[:,0].to_list()
        event = tab.columns[1]
        findings.append(f"按交叉表顺序，「{names[0]}」发生「{event}」的优势是「{names[1]}」的 "
                        f"{number(metrics['OR'])} 倍，区间为 [{number(metrics['OR CI下限'])}, {number(metrics['OR CI上限'])}]。"
                        "优势是发生与未发生概率之比。")
    if "Cronbach α" in metrics:
        findings.append(f"{metrics['题项数']} 道题合起来的 Cronbach α 为 {number(metrics['Cronbach α'])}。"
                        "可用「题项分析」定位与其他题较不同的题项。")
    for key, explanation in (
        ("Hedges g", "把均值差换成标准差单位，便于在量纲不同的分析间对照"),
        ("Cohen dz", "按配对差自身的标准差衡量平均差"),
        ("Cohen d", "按样本标准差衡量均值偏离参考值的程度"),
        ("Kendall W", "衡量各对象对条件的相对排序有多一致，越接近 1 越一致"),
        ("描述性η²（未调整）", "反映原始组别之间的变异占总变异的比例"),
        ("ε²（截断为非负）", "用来描述分组与秩差异的幅度"),
        ("秩二列相关（第一组较大为正）", "描述按结果排序时两组的相对位置，越远离零差异越明显"),
        ("AIC", "主要用于相同数据和结果口径下比较候选模型，值较小表示在拟合与复杂度的折中上更有利"),
    ):
        if key in metrics and np.isfinite(metrics[key]):
            findings.append(f"{key} 为 {number(metrics[key])}，{explanation}。")
    if "I²" in metrics:
        findings.append(f"I² 为 {percentage(metrics['I²'])}，异质性检验 p 为 {number(metrics['异质性 p'])}。"
                        "I² 概括各研究观测效应的差异中，与抽样误差以外变异相关的比例。")
    if "合并 p" in metrics:
        findings.append(f"合并 {result.n_used} 项输入研究得到 p = {number(metrics['合并 p'])}。效应大小和方向需另看各研究估计。")
    if "所选样本量功效" in metrics:
        unit = "配对数" if "配对数" in metrics else "观测数"
        findings.append(f"在计划{unit} {metrics[unit]}、假定效应 {number(metrics['分析效应量'])}、"
                        f"α = {number(metrics['α'])} 时，功效为 {percentage(metrics['所选样本量功效'])}。"
                        "这是指定效应确实存在时，检验能够发现差异的概率。")
    if "后验均值" in metrics and {"区间下限","区间上限"} <= metrics.keys():
        findings.append(f"后验均值为 {number(metrics['后验均值'])}，{1-plan.alpha:.0%} 可信区间为 "
                        f"[{number(metrics['区间下限'])}, {number(metrics['区间上限'])}]。"
                        "结论依赖本例使用的概率模型与先验。")
        if "高于参照的后验概率" in metrics:
            findings.append(f"参数高于参照 {number(metrics.get('参照',0))} 的后验概率为 "
                            f"{percentage(metrics['高于参照的后验概率'])}。")
    if "损失 VaR" in metrics:
        findings.append(f"在 {percentage(metrics['置信水平'])} 水平下，单期损失的 VaR 为 {percentage(metrics['损失 VaR'])}，"
                        f"尾部平均损失 ES 为 {percentage(metrics['损失 ES'])}。前者界定尾部，后者描述尾部的平均严重程度。")
    if "CAR" in metrics:
        findings.append(f"事件窗累计异常收益 CAR 为 {percentage(metrics['CAR'])}，区间为 "
                        f"[{percentage(metrics['区间下限'])}, {percentage(metrics['区间上限'])}]。"
                        "异常收益以事件前估计的市场模型为基准。")
    if "选中类别数" in metrics:
        findings.append(f"BIC 最小的收敛模型有 {metrics['选中类别数']} 类。"
                        f"样本最大的归属概率平均为 {percentage(metrics['平均最大归属概率'])}，可用于判断分类有多明确。")
    if "ICC" in metrics:
        findings.append(f"群组内相关 ICC 为 {number(metrics['ICC'])}。"
                        "在相同固定项取值下，它描述剩余变异中与群组差异关联的比例。")
    if "Cpk" in metrics:
        findings.append(f"Cpk 为 {number(metrics['Cpk'])}，Ppk 为 {number(metrics['Ppk'])}，实测超规格比例为 "
                        f"{percentage(metrics['超出规格比例'])}。Cpk 使用短期组内变异，Ppk 使用整体波动。")
    if "NPS" in metrics:
        findings.append(f"推荐者占 {percentage(metrics['推荐者比例'])}，贬损者占 {percentage(metrics['贬损者比例'])}，"
                        f"两者之差得到净推荐值 {number(metrics['NPS'])} 分。")
    if "首成分解释方差比例" in metrics:
        findings.append(f"首成分解释了题项总体差异的 {percentage(metrics['首成分解释方差比例'])}。"
                        "这是检查共同方法偏差的线索，需与问卷设计和其他证据共同判断。")
    if "间接效应 a×b" in metrics:
        low = next((value for key, value in metrics.items() if key.endswith("CI下限")), None)
        high = next((value for key, value in metrics.items() if key.endswith("CI上限")), None)
        findings.append(f"经过「{plan.covariates[0]}」的间接关联估计为 {number(metrics['间接效应 a×b'])}，"
                        f"区间为 [{number(low)}, {number(high)}]。模型估计的是当前设计下的关联路径。")
    if "Kappa" in metrics:
        findings.append(f"校正随机一致后的 Kappa 为 {number(metrics['Kappa'])}，"
                        f"区间为 [{number(metrics['CI下限'])}, {number(metrics['CI上限'])}]。")
    for key in metrics:
        if key.startswith("ICC("):
            findings.append(f"{metrics['评定者数']} 位评定者评价 {metrics['受试者数']} 人，{key} = {number(metrics[key])}。"
                            "可用它衡量评分间的可靠程度，口径由所选评定者模型决定。")
    if "累计解释方差" in metrics:
        findings.append(f"所保留的主成分合计解释 {percentage(metrics['累计解释方差'])} 的样本变异。")
    if "一致性比率CR" in metrics:
        value = metrics["一致性比率CR"]
        cutoff = plan.options.get("cr_limit", .1)
        message = "建议回看表现矛盾的比较" if value >= cutoff else "在案例的一致性参考范围内"
        findings.append(f"判断矩阵的 CR = {number(value)}，提醒阈值为 {number(cutoff)}，{message}。")
    if "Gini 基尼系数" in metrics or "泰尔指数" in metrics:
        key = "Gini 基尼系数" if "Gini 基尼系数" in metrics else "泰尔指数"
        zero = int(result.plot_data[plan.outcome].eq(0).sum())
        findings.append(f"{key}为 {number(metrics[key])}。纳入的 {result.n_used} 条中有 {zero} 条取值为 0。"
                        "指数越接近零，样本分配越均衡。")
    if "偏度" in metrics:
        value = metrics["偏度"]
        findings.append(f"偏度为 {number(value)}，尾部{'向右延伸' if value > 0 else '向左延伸' if value < 0 else '近似对称'}。"
                        f"超额峰度为 {number(metrics.get('超额峰度'))}，可结合 Q–Q 图核对尾部。")
    diagnostics = {key: value for key, value in result.diagnostics.items() if key != "alpha"}
    if diagnostics and (kind == "normality" or kind in {"factor_analysis", "efa"}):
        details = "，".join(f"{key} 为 {number(value)}" for key, value in diagnostics.items())
        findings.append(f"本次诊断得到 {details}。用这些量判断分布或题项相关结构是否适合所选方法。")
    primary_fit = "样本内R²（非测试表现）"
    if primary_fit in metrics:
        findings.append(f"模型在拟合所用记录上的 R² 为 {number(metrics[primary_fit])}，用于描述样本内拟合。")
    elif "R²" in metrics and kind not in {"iv2sls", "quantile"}:
        findings.append(f"当前模型的样本内 R² 为 {number(metrics['R²'])}。系数表给出各变量在模型中的变化方向。")
    if not findings and metrics:
        values = "，".join(f"{key} 为 {fmt(value)}" for key, value in metrics.items())
        findings.append(f"本次计算得到 {values}。")
    return findings


def prediction_sections(lesson, plan, result):
    metrics, tables = result.metrics, result.tables
    pred = tables["测试集预测"]
    split = tables["样本划分"]
    train_rows = split.loc[split["用途"].eq("训练"), "原行索引"]
    training_targets = result.plot_data.loc[train_rows, plan.outcome]
    unit = lesson.book.get(plan.outcome, {}).get("unit") or ""
    summary = [f"用 {metrics['训练样本数']} 条记录训练，另用 {metrics['测试样本数']} 条记录评估。"]
    sections = []
    if plan.task == "classification":
        baseline_label = training_targets.astype(str).value_counts().index[0]
        baseline = pred["实际"].eq(baseline_label).mean()
        matches = int(pred["实际"].eq(pred["预测"]).sum())
        summary.append(f"测试集中 {matches}/{len(pred)} 条预测正确，准确率 {percentage(metrics['测试准确率'])}。"
                       f"若全部预测为训练集最常见的「{baseline_label}」，同一测试集的准确率为 {percentage(baseline)}。")
        summary.append(f"平衡准确率 {percentage(metrics['测试平衡准确率'])} 是各类别召回率的平均值。"
                       f"宏平均 F1 为 {number(metrics['测试宏平均F1'])}，让各类别的精确率和召回率都有同等地位。")
        encoding = tables["类别编码"]
        labels = dict(zip(encoding["编码"], encoding["类别"]))
        sections.append(("类别编码", ["、".join(f"{key} 对应「{value}」" for key, value in labels.items()) + "。"]))
        matrix = tables["测试混淆矩阵"]
        confusion = []
        for _, row in matrix.iterrows():
            label = labels[row.iloc[0]]
            predicted = row.iloc[1:]
            total = int(predicted.sum())
            if total:
                wrong = [f"误判为「{other}」{int(count)} 条" for other, count in predicted.items()
                         if other != label and count > 0]
                detail = "，".join(wrong) or "该类别全部预测正确"
                confusion.append(f"真实「{label}」有 {total} 条，正确识别 {int(predicted[label])} 条，{detail}。")
        sections.append(("测试混淆矩阵", confusion))
        if "测试ROC AUC（编码1为事件）" in metrics:
            summary.append(f"把「{labels[1]}」作为事件时，ROC AUC 为 {number(metrics['测试ROC AUC（编码1为事件）'])}，"
                           "衡量事件记录是否通常得到更高分数。")
        errors = pred[pred["实际"].ne(pred["预测"])]
        example = (errors if len(errors) else pred).iloc[0]
        comparison = f"实际是「{example['实际']}」，预测为「{example['预测']}」"
    else:
        baseline_mae = (pred["实际"] - training_targets.mean()).abs().mean()
        summary.append(f"平均绝对误差 MAE 为 {number(metrics['测试MAE'])} {unit}，"
                       f"若全部预测为训练集均值，MAE 为 {number(baseline_mae)} {unit}。"
                       f"RMSE 为 {number(metrics['测试RMSE'])} {unit}，对大误差更敏感。")
        r2 = metrics["测试R²"]
        benchmark = "低于零表明平方误差超过以测试集均值为参照的水平" if r2 < 0 else "越接近 1 表示测试集拟合程度越高"
        summary.append(f"测试 R² 为 {number(r2)}，{benchmark}。")
        error = pred["预测"] - pred["实际"]
        example = pred.loc[error.abs().idxmax()]
        comparison = (f"实测 {number(example['实际'])} {unit}，预测 {number(example['预测'])} {unit}，"
                      f"绝对误差 {number(abs(example['预测']-example['实际']))} {unit}，是本次测试集中最大的一条")
    sections.append(("测试集预测", [f"以原行索引 {example['原行索引']} 为例，{comparison}。"]))
    sections.append(("样本划分", [f"种子 {plan.seed} 和测试比例 {percentage(plan.test_fraction)} 决定这次留出的记录。"
                                   "原行索引从 0 开始，可用于回查每条记录的用途。"]))
    if "特征重要性" in tables:
        top = tables["特征重要性"].sort_values("重要性", ascending=False).iloc[0]
        sections.append(("特征重要性", [f"本次拟合中「{top['特征']}」的模型重要性最高，为 {number(top['重要性'])}。"
                                       "重要性用来检查模型依赖哪些输入，输入相关时排名可能变化。"]))
    for key, value in metrics.items():
        if key.startswith("训练集袋外"):
            summary.append(f"{key}为 {number(value)}，评价来自每棵树未抽到的训练记录。")
    return [("预测表现", summary), *sections]


def chart_findings(plan, data):
    kind = plan.kind
    y = data[plan.outcome] if plan.outcome in data else None
    text = [f"图中使用了 {len(data):,} 条有效记录。"]
    if kind in {"viz_pie", "viz_pareto", "viz_wordcloud"}:
        values = y.value_counts()
        text.append(f"出现最多的是「{values.index[0]}」，有 {values.iloc[0]} 条，占 {percentage(values.iloc[0]/len(y))}。")
        if kind == "viz_pareto":
            text.append(f"前两类累计覆盖 {percentage(values.head(2).sum()/len(y))}，可据此衡量优先解决前两类的覆盖面。")
        if kind == "viz_wordcloud":
            text.append("这里按完整文字计数，字号反映出现次数。")
    elif kind == "viz_roc":
        from sklearn.metrics import roc_auc_score
        actual = y.astype(str).eq(plan.positive_class)
        value = roc_auc_score(actual, data[plan.predictors[0]])
        text.append(f"事件「{plan.positive_class}」有 {actual.sum()} 条，AUC 为 {number(value)}。"
                    "每个点对应一个阈值，提高检出率通常也会增加误报。")
    elif kind in {"viz_scatter", "viz_bubble", "viz_quadrant", "viz_line"}:
        name = plan.predictors[0]
        x = data[name]
        if kind == "viz_line":
            groups = data.groupby(plan.group, observed=True) if plan.group else [("全部", data)]
            for label, group in groups:
                series = group.sort_values(name, kind="stable")[plan.outcome]
                text.append(f"「{label}」沿「{name}」排序后，「{plan.outcome}」从 {number(series.iloc[0])} 到 {number(series.iloc[-1])}。")
        elif kind == "viz_quadrant":
            center = pd.Series.median if plan.options.get("quadrant_center") == "median" else pd.Series.mean
            xc, yc = center(x), center(y)
            count = (x.ge(xc) & y.ge(yc)).sum()
            text.append(f"参考线为 {name} {number(xc)} 和 {plan.outcome} {number(yc)}，在两条线以上或等于参考值的有 {count} 条。")
        else:
            sample_r = x.corr(y)
            text.append(f"横轴为「{name}」，纵轴为「{plan.outcome}」。图中点的 Pearson 相关为 {number(sample_r)}，"
                        "分组颜色与点的位置可一起检查这种变化是否由个别群体推动。")
            if kind == "viz_bubble":
                size = data[plan.variables[0]]
                text.append(f"气泡面积由「{plan.variables[0]}」控制，图中取值为 {number(size.min())} 至 {number(size.max())}。")
    elif kind == "viz_heatmap":
        matrix = data[plan.variables].corr(method=plan.options.get("matrix_correlation", "pearson"))
        pairs = [(left, right, matrix.loc[left, right]) for i, left in enumerate(matrix) for right in matrix.columns[i+1:]
                 if np.isfinite(matrix.loc[left, right])]
        if pairs:
            left, right, value = max(pairs, key=lambda pair: abs(pair[2]))
            text.append(f"去掉对角线上变量与自身的相关后，「{left}」与「{right}」的关联绝对值最大，为 {number(value)}。")
    elif kind in {"viz_radar", "viz_forest"}:
        means = data[plan.variables].mean().sort_values()
        text.append(f"按原量纲计算，「{means.index[0]}」均值 {number(means.iloc[0])}，「{means.index[-1]}」均值 {number(means.iloc[-1])}。"
                    "只有量纲可比时才适合直接比较这些大小。")
        if kind == "viz_forest":
            text.append(f"横线是各列均值的 {(1-plan.alpha):.0%} 置信区间，用于显示估计精度。")
    else:
        text.append(f"「{plan.outcome}」的中位数为 {number(y.median())}，中间一半在 "
                    f"{number(y.quantile(.25))} 至 {number(y.quantile(.75))} 之间。")
        if kind == "viz_hist":
            edges = np.histogram_bin_edges(y, bins=plan.options.get("bins") or "auto")
            counts, _ = np.histogram(y, bins=edges)
            peak = int(counts.argmax())
            text.append(f"共 {len(counts)} 个箱，合计各组后，记录最多的区间是 {number(edges[peak])} 至 "
                        f"{number(edges[peak+1])}，有 {counts[peak]} 条。分组共用这些边界。")
        if kind in {"viz_box", "viz_violin", "viz_error"} and plan.group:
            field = "mean" if kind == "viz_error" else "median"
            summary = data.groupby(plan.group, observed=True)[plan.outcome].agg([field, "size"]).sort_values(field)
            metric = "均值" if field == "mean" else "中位数"
            details = "，".join(f"「{label}」{metric} {number(row[field])}（{int(row['size'])} 条）"
                                 for label, row in summary.iterrows())
            text.append(details + "。")
    return text


TABLE_GUIDES = {
    "分组描述": "这里显示各组的中位数和四分位数。组内波动与中位数同样有助于判断组间是否重叠。",
    "配对条件描述": "每个条件都来自同一批完整配对对象。条件中心值展示整体水平，配对检验还保留同一人的差异。",
    "期望频数": "若两个类别独立，各格样本数应接近这些期望值。很小的期望数会影响卡方近似。",
    "独特方差": "独特方差越大，该变量越多的变异留在所提取因子之外。",
    "行坐标": "行类别按列类别的构成映射成坐标，比较同类点的接近程度。",
    "列坐标": "列类别按行类别的构成映射成坐标，解释方向时结合交叉表及维度惯量。",
    "惯量": "惯量越大，该维度解释的类别构成差异越多。",
    "多分类系数": "每列是某一类别相对于参照类别的系数。符号取决于列头所指定的对照。",
    "结果类别样本量": "按分析时的等级顺序列出各类别。很少见的等级通常对应较不稳定的阈值估计。",
    "第一阶段工具检验": "这一表检查工具与受工具影响的解释变量相关程度。工具的排除约束仍由研究设计确定。",
    "一致性绘图数据": "把同一对象的两次测量均值与差值配对，可观察读数越大时偏差是否扩大。",
    "障碍度": "数值表示该指标在当前对象总短板中的占比。应结合原始值和权重判断改进位置。",
    "MDS坐标": "按指标相似性计算各对象的低维位置。可比较点间相对距离。",
    "季节分解": "把原序列拆为趋势、周期及剩余波动。边界位置可能因计算窗口不足而没有估计。",
}


def short_label(row):
    text_values = [str(value) for key, value in row.items()
                   if key in {"分组", "变量", "组别", "条件", "题项", "指标", "比较", "选项"} or isinstance(value, str)]
    return " / ".join(dict.fromkeys(text_values)) if text_values else f"第 {int(row.name)+1} 行"


def summarize_column(frame, column, *, label=None, low=False):
    values = pd.to_numeric(frame[column], errors="coerce")
    values = values[np.isfinite(values)]
    if not len(values):
        return ""
    index = values.idxmin() if low else values.idxmax()
    row = frame.loc[index]
    group = str(row[label]) if label else short_label(row)
    return f"「{group}」的{column}为 {number(values.loc[index])}，是本表{'最小' if low else '最大'}值。"


def table_findings(name, frame, lesson, plan, result):
    if frame.empty:
        return ["当前参数下没有可报告的记录。可回看样本、字段和筛选阈值。"]
    frame = frame.reset_index(drop=True)
    columns = set(frame.columns)
    kind = plan.kind
    if name == "合并效应":
        return [f"{row['模型']}得到的{row['尺度']}为 {number(row['效应'])}，"
                f"区间 [{number(row['区间下限'])}, {number(row['区间上限'])}]。" for _,row in frame.iterrows()]
    if name == "等价判定":
        row=frame.iloc[0]
        state="达到了" if row["达到等价证据"] else "尚未达到"
        return [f"对「{row['方向']}」，以 [{number(row['等价下限'])}, {number(row['等价上限'])}] 为等价边界，"
                f"本次 TOST p = {number(result.metrics['TOST p'])}，{state}等价证据。"]
    if name.startswith("频数_"):
        valid = frame[frame["取值"].ne("（缺失）")]
        if not len(valid):
            return ["这一列没有有效取值。"]
        row = valid.sort_values("频数", ascending=False).iloc[0]
        return [f"「{row['取值']}」是最常见的有效类别，有 {row['频数']} 条，占有效观测的 {row['有效百分比']:.1f}%。"
                "总百分比另以该字段全部记录为分母。"]
    if "绘图数据" == name:
        return chart_findings(plan, frame)
    if name == "分类汇总":
        summaries = []
        for variable in plan.variables:
            group = summarize_column(frame, f"{variable}_mean", label=plan.group).replace(f"{variable}_mean", f"「{variable}」的组内均值")
            summaries.append(group)
        return [*filter(None, summaries), "各字段的 count 是有效数，mean 是均值，std 用来比较组内波动。"]
    if "中位数" in columns and {"分组", "条件", "组别"} & columns:
        group_column = next(column for column in ("分组", "条件", "组别") if column in columns)
        lines = []
        for _, row in frame.head(10).iterrows():
            band = f"，中间一半在 {number(row['Q1'])} 至 {number(row['Q3'])}" if {"Q1","Q3"} <= columns else ""
            count = f"{int(row['n'])} 条" if "n" in columns else "该组"
            variable = f"「{row['变量']}」" if "变量" in columns else ""
            lines.append(f"{variable}「{row[group_column]}」{count}，中位数 {number(row['中位数'])}{band}。")
        return [*lines, TABLE_GUIDES.get(name, "中位数体现典型水平，四分位距体现中间样本的离散程度。")]
    if name in {"交叉计数", "配对交叉表", "行百分比", "期望频数"}:
        values = frame.iloc[:,1:].to_numpy(dtype=float)
        i, j = np.unravel_index((values.argmin() if name == "期望频数" else values.argmax()), values.shape)
        pair = f"行「{frame.iloc[i,0]}」与列「{frame.columns[j+1]}」的组合"
        if name == "行百分比":
            return [f"{pair}占该行样本的 {values[i,j]:.1f}%。比较各行同一列才是比较组内比例。"]
        if name == "期望频数":
            return [f"{pair}的期望数最小，为 {number(values[i,j])}。{TABLE_GUIDES[name]}"]
        if name == "配对交叉表":
            left, right = plan.outcome, plan.group
            data = result.plot_data
            same = data[left].astype(str).eq(data[right].astype(str))
            return [f"{len(same)} 对记录中有 {same.sum()} 对判定相同，{(~same).sum()} 对不同。"
                    f"人数最多的组合是{pair}，有 {values[i,j]:.0f} 对。"]
        return [f"{pair}人数最多，为 {values[i,j]:.0f} 条。两组总体人数可能不同，判断占比时应看行百分比。"]
    if {"校正题总相关","题项"} <= columns:
        return [summarize_column(frame, "校正题总相关", label="题项", low=True),
                "题总相关较低的题项与其他题表现不同，需核对题意和计分。"]
    if name == "rwg":
        return [summarize_column(frame, "rwg", label="题项", low=True),
                "数值越高表明相对于设定的随机评分基准，评分者的结果越集中。"]
    if name == "多选响应":
        row = frame.sort_values("选择次数", ascending=False).iloc[0]
        return [f"「{row['选项']}」被选 {row['选择次数']} 次，占有效个案的 {row['个案百分比']:.1f}%，"
                f"占总选择次数的 {row['响应百分比']:.1f}%。这两种百分比使用不同分母。"]
    if name == "解释方差":
        row = frame.iloc[0]
        return [f"成分 {row['成分']} 单独保留了 {percentage(row['方差比例'])} 的变异。"
                f"最后一个成分加入后累计比例为 {percentage(frame.iloc[-1]['累计比例'])}。"]
    if name == "载荷矩阵":
        lines = []
        for column in frame.columns[1:]:
            ranking = frame[column].abs().sort_values(ascending=False)
            row = frame.loc[ranking.index[0]]
            lines.append(f"「{row.iloc[0]}」在{column}的载荷绝对值最大，载荷为 {number(row[column])}。")
        return [*lines, "载荷大小表示变量与该维度关系的强弱。维度的正负方向应结合该维度上的各变量整体理解。"]
    if name == "聚类分配":
        counts = frame["簇"].value_counts().sort_index()
        labels = "，".join(f"{'噪声点' if group == -1 else f'簇 {group}'} {count} 条" for group, count in counts.items())
        score = result.metrics["轮廓系数（不含噪声）"]
        return [f"本次分配为 {labels}。轮廓系数为 {number(score)}，该值越高通常表示簇内更接近、簇间更分离。"]
    if name == "簇中心（原量纲）":
        first = plan.variables[0]
        groups = frame.sort_values(first)
        lo, hi = groups.iloc[0], groups.iloc[-1]
        return [f"「{first}」的中心从簇 {lo['簇']:.0f} 的 {number(lo[first])} 到簇 {hi['簇']:.0f} 的 {number(hi[first])}。"
                "可以据此给各群命名，再结合其余变量与人数核对。"]
    if "权重" in columns and "指标" in columns:
        top = frame.sort_values("权重", ascending=False).iloc[0]
        tied = frame["权重"].nunique() == 1
        conclusion = (f"所有指标等权，每项 {percentage(top['权重'])}。" if tied
                      else f"「{top['指标']}」的权重最高，占 {percentage(top['权重'])}。")
        costs = frame.loc[frame["方向"].eq("成本"),"指标"].to_list() if "方向" in columns else []
        return [conclusion + (f"成本方向为「{'、'.join(costs)}」，数值较低时对评价更有利。" if costs else "")]
    if name == "评价得分":
        ordered = frame.sort_values("名次")
        top = ordered.iloc[0]
        index = top["原行索引"]
        label = lesson.frame.at[index,"社区编号"] if "社区编号" in lesson.frame else f"原行索引 {index}"
        return [f"「{label}」的得分为 {number(top['得分'])}，名次 {int(top['名次'])}。"
                f"全部得分落在 {number(ordered['得分'].min())} 至 {number(ordered['得分'].max())} 之间。"
                "排名随权重、方向和本次纳入对象而变。"]
    if name == "预测":
        row, tail = frame.iloc[0], frame.iloc[-1]
        return [f"第 {int(row['未来步数'])} 步预测为 {number(row['预测'])}，区间 [{number(row['区间下限'])}, {number(row['区间上限'])}]。"
                f"第 {int(tail['未来步数'])} 步预测为 {number(tail['预测'])}。阴影区域表示模型对未来观测的不确定性。"]
    if name == "KM生存函数":
        tail = frame.iloc[-1]
        below = frame[frame["生存率"].le(.5)]
        median = (f"曲线首次降到 50% 的时间为 {number(below.iloc[0]['时间'])}。"
                  if len(below) else "本例随访期内曲线尚未降到 50%。")
        return [f"共记录 {int(frame['事件数'].sum())} 次事件。最后一个事件时点为 {number(tail['时间'])}，"
                f"风险集 {int(tail['风险集'])} 台，估计生存率 {percentage(tail['生存率'])}。{median}"]
    if name == "关联规则":
        row = frame.sort_values(["提升度", "支持度"], ascending=False).iloc[0]
        return [f"提升度最高的规则是「{row['前件']}」到「{row['后件']}」。有 {percentage(row['支持度'])} 的订单同时含有两者。"
                f"前件出现时后件出现的比例为 {percentage(row['置信度'])}，是后件整体出现率的 {number(row['提升度'])} 倍。"]
    if name == "自相关":
        row = frame[frame["滞后"].gt(0)].iloc[0]
        return [f"滞后 {int(row['滞后'])} 的 ACF 为 {number(row['ACF'])}、PACF 为 {number(row['PACF'])}。"
                "ACF 比较隔多少期仍有关系，PACF 控制中间滞后后的关联。"]
    if name == "季节分解":
        s = frame["季节"].dropna()
        return [f"观测周期设为 {plan.season}。周期分量落在 {number(s.min())} 至 {number(s.max())}。{TABLE_GUIDES[name]}"]
    if "系数" in columns or "OR" in columns or "较高类别 OR" in columns:
        factor = "变量" if "变量" in columns else "变量与对照"
        data = frame.loc[~frame[factor].astype(str).isin({"const","Intercept","截距"})]
        data = data if len(data) else frame
        value_column = "较高类别 OR" if "较高类别 OR" in columns else "OR" if "OR" in columns else "系数"
        lines = []
        for _, row in data.head(6).iterrows():
            value = number(row[value_column])
            message = f"「{row[factor]}」的{value_column}为 {value}。"
            if {"CI下限","CI上限"} <= columns:
                message += f"区间 [{number(row['CI下限'])}, {number(row['CI上限'])}]。"
            if "exp(系数)" in columns:
                meaning = "瞬时事件率之比" if kind == "cox" else "期望计数之比"
                message += f"系数取指数为 {number(row['exp(系数)'])}，可解释为{meaning}。"
            lines.append(message)
        meaning = ("控制其他项时，大于 1 表示相应优势更高。参照或等级顺序影响方向。" if value_column != "系数" else
                   "在模型的单位和参照条件下，系数表示方向及幅度。不同量纲的系数大小需要分别解释。")
        return [*lines, meaning]
    p_column = next((key for key in frame if str(key).endswith("校正p")), None)
    p_column = p_column or next((key for key in ("p-adj", "PR(>F)", "Pr > F", "lb_pvalue", "p") if key in columns), None)
    if p_column:
        p = pd.to_numeric(frame[p_column], errors="coerce").dropna()
        if len(p):
            row = frame.loc[p.idxmin()]
            label = (f"{row['group2']} 与 {row['group1']}" if {"group1","group2"} <= columns else
                     f"滞后 {int(row['滞后'])}" if "滞后" in columns else
                     str(row["index"]) if "index" in columns else short_label(row))
            count = int(p.lt(plan.alpha).sum())
            scope = "校正后" if p_column == "p-adj" or p_column.endswith("校正p") else ""
            return [f"「{label}」的{scope} p 值最低，为 {number(p.min())}。"
                    f"{len(p)} 个可比较的 p 值中有 {count} 个低于 α = {plan.alpha:g}。",
                    ("联合检验多个滞后时需考虑多重比较。领先关系也可能来自共同趋势。"
                     if kind == "granger" else "结合对应的比较对象、效应方向与估计区间解读。")]
    if name == "多分类系数":
        target = frame.iloc[0]
        if plan.predictors:
            rows = frame.loc[frame.iloc[:,0].eq(plan.predictors[0])]
            if len(rows):
                target = rows.iloc[0]
        details = "，".join(f"「{key}」为 {number(value)}" for key,value in target.iloc[1:].items())
        return [f"「{target.iloc[0]}」在各对照中的系数{details}。{TABLE_GUIDES[name]}"]
    for column in frame.select_dtypes(include="number"):
        if column in {"n", "index", "对象序号", "原行索引", "序号"}:
            continue
        signal = summarize_column(frame, column)
        if signal:
            return [signal, TABLE_GUIDES.get(name, f"该表列出 {len(frame)} 行，表中单位与变量或方法的计算口径对应。")]
    return [TABLE_GUIDES.get(name, f"该表列出 {len(frame)} 行，可按表头逐项核对所用字段。")]


def result_sections(lesson, plan, result):
    if "测试集预测" in result.tables:
        sections = prediction_sections(lesson, plan, result)
    else:
        key_findings = metric_findings(plan, result)
        sections = [("主要发现", key_findings)] if key_findings else []
        sections.extend(("图形与绘图数据" if name == "绘图数据" else name,
                         table_findings(name, frame, lesson, plan, result))
                        for name, frame in result.tables.items())
    if result.warnings:
        sections.append(("解读条件", list(dict.fromkeys(result.warnings))))
    return [(name, lines) for name, findings in sections if (lines := [item for item in findings if item])]


def result_html(sections):
    return "".join(f"<h3>{escape(name)}</h3>" + "".join(f"<p>{escape(finding)}</p>" for finding in findings)
                   for name, findings in sections if findings)
